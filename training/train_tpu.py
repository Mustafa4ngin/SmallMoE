"""GwenBitNet TPU training script using PyTorch/XLA + FSDP.

Designed for Google Cloud TPU v4/v5e/v6e pods (multi-host).
Uses xmp.spawn for per-host multi-process + FSDP for cross-host sharding.

Usage (on TPU VM, run on ALL workers simultaneously):
    gcloud compute tpus tpu-vm ssh $TPU_NAME --worker=all --zone=$ZONE \
        --command="cd ~/gwentobitnet && PJRT_DEVICE=TPU python training/train_tpu.py \
        --training-config configs/pretrain_config.json --wandb"

    Or SSH into one worker and run in tmux:
    tmux new -s train
    PJRT_DEVICE=TPU python training/train_tpu.py \
        --training-config configs/pretrain_config.json --wandb
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).parent.parent))


def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps, min_lr_ratio=0.1):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_fn(index, args):
    """Training function spawned per TPU chip."""
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr
    from torch_xla.distributed.fsdp import XlaFullyShardedDataParallel as FSDP
    from torch_xla.distributed.fsdp import checkpoint_module
    from torch_xla.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from torch.utils.data import DataLoader
    from functools import partial

    from model.configuration_gwen_bitnet import GwenBitNetConfig
    from model.modeling_gwen_bitnet import GwenBitNetForCausalLM, GwenBitNetDecoderLayer
    from training.data import PretrainDataset, SFTDataset

    device = xm.xla_device()
    world_size = xr.world_size()
    rank = xr.global_ordinal()
    is_main = (rank == 0)

    def log(msg):
        if is_main:
            print(msg, flush=True)

    log(f"TPU device: {device}")
    log(f"World size: {world_size} chips")
    log(f"Rank: {rank}")

    with open(args.training_config) as f:
        train_cfg = json.load(f)

    stage = train_cfg.get("stage", "pretrain")

    model_config_path = train_cfg.get("model_config", args.config)
    with open(model_config_path) as f:
        config_dict = json.load(f)
    config = GwenBitNetConfig(
        **{k: v for k, v in config_dict.items() if not k.startswith("_")}
    )

    seq_len = train_cfg.get("seq_len", 2048)
    batch_size = train_cfg.get("batch_size", 4)
    grad_accum = train_cfg.get("gradient_accumulation_steps", 8)
    max_steps = train_cfg.get("max_steps", 100_000)
    lr = train_cfg.get("learning_rate", 1e-3)
    min_lr_ratio = train_cfg.get("min_lr_ratio", 0.1)
    beta1 = train_cfg.get("beta1", 0.9)
    beta2 = train_cfg.get("beta2", 0.95)
    weight_decay = train_cfg.get("weight_decay", 0.1)
    max_grad_norm = train_cfg.get("max_grad_norm", 1.0)
    warmup_steps = train_cfg.get("warmup_steps", 2000)
    use_grad_ckpt = train_cfg.get("gradient_checkpointing", True)
    output_dir = train_cfg.get("output_dir", "checkpoints")
    log_interval = train_cfg.get("log_interval", 10)
    save_interval = train_cfg.get("save_interval", 5000)
    num_workers = train_cfg.get("num_workers", 4)
    wandb_project = train_cfg.get("wandb_project", "gwen-bitnet")
    run_name = train_cfg.get("run_name", f"gwenbitnet-{stage}")
    resume_from = train_cfg.get("resume_from", None)
    tokenizer_name = train_cfg.get("tokenizer_name", "Qwen/Qwen3-4B")

    log(f"\n{'='*60}")
    log(f"GwenBitNet TPU Training — Stage: {stage.upper()}")
    log(f"{'='*60}")
    log(f"Model: {model_config_path}")
    log(f"Hidden: {config.hidden_size}, Layers: {config.num_hidden_layers}")
    log(f"Heads: {config.num_attention_heads} (KV: {config.num_key_value_heads})")
    log(f"Seq len: {seq_len}, Batch: {batch_size}, Accum: {grad_accum}")
    log(f"World size: {world_size} TPU chips")
    log(f"{'='*60}\n")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Create model on CPU then convert to bfloat16 to reduce memory (14GB fp32 -> 7GB bf16)
    log("Creating model...")
    model = GwenBitNetForCausalLM(config)
    model = model.to(dtype=torch.bfloat16)
    log("Converted to bfloat16")

    if resume_from:
        resume_path = Path(resume_from)
        model_pt = resume_path / "model.pt"
        ckpt_pt = resume_path / "checkpoint.pt"
        if model_pt.exists():
            log(f"Loading weights from {model_pt}...")
            state_dict = torch.load(model_pt, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict, strict=False)
        elif ckpt_pt.exists():
            log(f"Loading checkpoint from {ckpt_pt}...")
            ckpt = torch.load(ckpt_pt, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"], strict=False)

    params = model.count_parameters()
    log(f"Total parameters: {params['total']:,}")
    log(f"BitLinear: {params['bitlinear_params']:,}")

    # Gradient checkpointing via FSDP checkpoint_module
    if use_grad_ckpt:
        for i, layer in enumerate(model.model.layers):
            model.model.layers[i] = checkpoint_module(layer)
        log("Gradient checkpointing enabled")

    # Move to TPU device THEN wrap with FSDP
    # FSDP shards parameters across all chips in the pod
    log(f"Moving model to {device} and wrapping with FSDP...")
    model = model.to(device)

    auto_wrap_policy = partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={GwenBitNetDecoderLayer},
    )
    model = FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        reshard_after_forward=True,
    )
    log(f"FSDP wrapped across {world_size} chips")

    # Distillation setup (teacher on same device)
    distill_trainer = None
    if stage == "distill":
        from training.distill import DistillationTrainer

        teacher_model_name = train_cfg.get("teacher_model", "Qwen/Qwen3.5-27B")
        distill_trainer = DistillationTrainer(
            student=model,
            teacher_name=teacher_model_name,
            temperature=train_cfg.get("temperature", 5.0),
            lambda_ld=train_cfg.get("lambda_ld", 1.0),
            gamma_ad=train_cfg.get("gamma_ad", 0.0),
            distill_attention=train_cfg.get("distill_attention", False),
            device=str(device),
        )
        distill_trainer.load_teacher()
        log(f"Teacher loaded: {teacher_model_name}")

    # Dataset
    log(f"Loading {stage} datasets...")
    if stage in ("pretrain", "distill"):
        dataset = PretrainDataset(tokenizer=tokenizer, seq_len=seq_len, seed=42 + rank)
    elif stage == "sft":
        dataset = SFTDataset(tokenizer=tokenizer, max_len=seq_len, seed=42 + rank)
    else:
        dataset = PretrainDataset(tokenizer=tokenizer, seq_len=seq_len, seed=42 + rank)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=True,
    )

    # Optimizer & scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(beta1, beta2),
        weight_decay=weight_decay,
        eps=1e-8,
    )

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, warmup_steps=warmup_steps, total_steps=max_steps, min_lr_ratio=min_lr_ratio,
    )

    # Resume optimizer state
    start_step = 0
    tokens_processed = 0
    if args.resume_checkpoint:
        ckpt_path = Path(args.resume_checkpoint) / "checkpoint.pt"
        if ckpt_path.exists():
            log(f"Resuming from {ckpt_path}...")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            start_step = ckpt.get("global_step", 0)
            tokens_processed = ckpt.get("tokens_processed", 0)
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            except Exception as e:
                log(f"WARNING: Could not load optimizer/scheduler state: {e}")
            log(f"Resumed from step {start_step}")

    # WandB (main process only)
    wandb_run = None
    if args.wandb and is_main:
        import wandb
        wandb_run = wandb.init(
            project=wandb_project,
            name=f"{run_name}-tpu-v4x{world_size}",
            config={**config_dict, **train_cfg, "world_size": world_size},
        )

    # Training loop
    effective_batch = batch_size * grad_accum * world_size
    tokens_per_step = effective_batch * seq_len

    log(f"\nStarting {stage} training...")
    log(f"Micro batch per chip: {batch_size}")
    log(f"Grad accum: {grad_accum}")
    log(f"World size: {world_size}")
    log(f"Effective batch: {effective_batch}")
    log(f"Tokens/step: {tokens_per_step:,}")
    log(f"Total tokens: ~{max_steps * tokens_per_step / 1e9:.1f}B")
    log(f"Max steps: {max_steps:,}")
    log("")

    model.train()
    global_step = start_step
    log_interval_loss = 0.0
    start_time = time.time()

    optimizer.zero_grad()

    for batch_idx, batch in enumerate(dataloader):
        if batch_idx < start_step * grad_accum:
            continue

        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        # TPU uses bf16 natively — no autocast needed, but can use for consistency
        output = model(input_ids=input_ids, labels=labels)

        if distill_trainer is not None:
            loss_dict = distill_trainer.compute_loss(
                input_ids=input_ids, labels=labels, student_output=output,
            )
            loss = loss_dict["loss"] / grad_accum
        else:
            loss = output["loss"] / grad_accum

        loss.backward()

        # Accumulate loss for logging
        log_interval_loss += loss.item() * grad_accum
        tokens_processed += input_ids.numel() * world_size

        if (batch_idx + 1) % grad_accum == 0:
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            optimizer.step()
            xm.mark_step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

            # Logging
            if global_step % log_interval == 0:
                avg_loss = log_interval_loss / (log_interval * grad_accum)

                if is_main:
                    elapsed = time.time() - start_time
                    tps = tokens_processed / elapsed
                    current_lr = scheduler.get_last_lr()[0]

                    log_line = (
                        f"[{stage.upper()}] "
                        f"Step {global_step:>7d}/{max_steps} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"LR: {current_lr:.2e} | "
                        f"Tok/s: {tps:,.0f} | "
                        f"Tokens: {tokens_processed/1e9:.2f}B"
                    )
                    print(log_line, flush=True)

                    if wandb_run is not None:
                        wandb_run.log({
                            "loss": avg_loss,
                            "learning_rate": current_lr,
                            "tokens_per_second": tps,
                            "tokens_processed": tokens_processed,
                            "global_step": global_step,
                        })

                log_interval_loss = 0.0

            # Save checkpoint
            if global_step % save_interval == 0:
                save_dir = Path(output_dir) / f"checkpoint-{global_step}"
                if is_main:
                    save_dir.mkdir(parents=True, exist_ok=True)

                # Save checkpoint — sync all chips before save
                xm.rendezvous("pre_save")
                if is_main:
                    full_state = model.state_dict()
                    xm.save(
                        {
                            "model_state_dict": full_state,
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scheduler_state_dict": scheduler.state_dict(),
                            "global_step": global_step,
                            "tokens_processed": tokens_processed,
                            "config": config_dict,
                            "train_config": train_cfg,
                            "stage": stage,
                        },
                        str(save_dir / "checkpoint.pt"),
                    )
                    with open(save_dir / "config.json", "w") as f:
                        json.dump(config_dict, f, indent=2)
                    tokenizer.save_pretrained(save_dir)
                    print(f"  Checkpoint saved: {save_dir}", flush=True)
                xm.rendezvous("post_save")

            if global_step >= max_steps:
                break

    # Final save
    save_dir = Path(output_dir) / "final"
    if is_main:
        save_dir.mkdir(parents=True, exist_ok=True)
    xm.rendezvous("pre_final_save")
    if is_main:
        full_state = model.state_dict()
        xm.save(full_state, str(save_dir / "model.pt"))
        with open(save_dir / "config.json", "w") as f:
            json.dump(config_dict, f, indent=2)
        tokenizer.save_pretrained(save_dir)

    total_time = time.time() - start_time
    log(f"\n{'='*60}")
    log(f"Training complete! Stage: {stage}")
    log(f"  Steps: {global_step:,}")
    log(f"  Tokens: {tokens_processed/1e9:.2f}B")
    log(f"  Time: {total_time/3600:.1f} hours")
    log(f"  Model saved: {save_dir}")
    log(f"{'='*60}")

    if wandb_run is not None:
        wandb_run.finish()


def main():
    parser = argparse.ArgumentParser(description="Train GwenBitNet on TPU")
    parser.add_argument("--training-config", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/gwen_bitnet_4b_config.json")
    parser.add_argument("--resume-checkpoint", type=str, default=None)
    parser.add_argument("--wandb", action="store_true", default=False)
    args = parser.parse_args()

    # xmp.spawn launches one process per TPU chip on this host.
    # For v4-32 (4 hosts x 8 chips), each host spawns 8 processes.
    # PJRT runtime auto-discovers all hosts in the pod.
    import torch_xla.distributed.xla_multiprocessing as xmp
    xmp.spawn(train_fn, args=(args,))


if __name__ == "__main__":
    main()
