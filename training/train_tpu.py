"""GwenBitNet TPU training script using PyTorch/XLA + FSDP.

Designed for Google Cloud TPU v4/v5e/v6e pods.
Supports all stages: pretrain, distill, sft.

Usage (on TPU VM):
    # Single-host (v4-8):
    PJRT_DEVICE=TPU python training/train_tpu.py \
        --training-config configs/pretrain_config.json --wandb

    # Multi-host pod (v4-32):
    gcloud compute tpus tpu-vm ssh $TPU_NAME --worker=all --zone=$ZONE \
        --command="cd ~/gwentobitnet && PJRT_DEVICE=TPU python training/train_tpu.py \
        --training-config configs/pretrain_config.json --wandb"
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

# TPU imports
import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr
import torch_xla.distributed.xla_multiprocessing as xmp
from torch_xla.distributed.fsdp import XlaFullyShardedDataParallel as FSDP
from torch_xla.distributed.fsdp import checkpoint_module
from torch_xla.distributed.fsdp.wrap import transformer_auto_wrap_policy
from functools import partial

from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

from model.configuration_gwen_bitnet import GwenBitNetConfig
from model.modeling_gwen_bitnet import (
    GwenBitNetForCausalLM,
    GwenBitNetDecoderLayer,
)
from training.data import PretrainDataset, SFTDataset


def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps, min_lr_ratio=0.1):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def is_main_process():
    return xr.global_ordinal() == 0


def log_main(msg):
    if is_main_process():
        print(msg, flush=True)


def train_fn(args):
    device = xm.xla_device()
    world_size = xr.world_size()
    rank = xr.global_ordinal()

    log_main(f"TPU device: {device}")
    log_main(f"World size: {world_size}")
    log_main(f"Rank: {rank}")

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

    log_main(f"\n{'='*60}")
    log_main(f"GwenBitNet TPU Training — Stage: {stage.upper()}")
    log_main(f"{'='*60}")
    log_main(f"Model: {model_config_path}")
    log_main(f"Hidden: {config.hidden_size}, Layers: {config.num_hidden_layers}")
    log_main(f"Heads: {config.num_attention_heads} (KV: {config.num_key_value_heads})")
    log_main(f"Seq len: {seq_len}, Batch: {batch_size}, Accum: {grad_accum}")
    log_main(f"World size: {world_size} TPU chips")
    log_main(f"{'='*60}\n")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Create model on CPU first
    model = GwenBitNetForCausalLM(config)

    if resume_from:
        resume_path = Path(resume_from)
        model_pt = resume_path / "model.pt"
        ckpt_pt = resume_path / "checkpoint.pt"
        if model_pt.exists():
            log_main(f"Loading weights from {model_pt}...")
            state_dict = torch.load(model_pt, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict, strict=False)
        elif ckpt_pt.exists():
            log_main(f"Loading checkpoint from {ckpt_pt}...")
            ckpt = torch.load(ckpt_pt, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"], strict=False)

    params = model.count_parameters()
    log_main(f"Total parameters: {params['total']:,}")
    log_main(f"BitLinear: {params['bitlinear_params']:,}")
    log_main(f"Effective size: {params['effective_size_mb']:.1f} MB")

    # Gradient checkpointing (before moving to device)
    # TPU requires special handling — torch.utils.checkpoint doesn't know "xla" device
    if use_grad_ckpt:
        try:
            from torch_xla.utils.checkpoint import checkpoint as _ckpt_fn
            ckpt_method = "torch_xla.utils.checkpoint"
        except ImportError:
            # Fallback: use torch checkpoint with reentrant mode (works on XLA)
            def _ckpt_fn(fn, *args, **kwargs):
                return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=True, **kwargs)
            ckpt_method = "torch.utils.checkpoint (reentrant)"

        def make_ckpt_forward(module, orig_fn):
            def ckpt_forward(*fwd_args, **fwd_kwargs):
                if module.training:
                    return _ckpt_fn(orig_fn, *fwd_args, **fwd_kwargs)
                return orig_fn(*fwd_args, **fwd_kwargs)
            return ckpt_forward

        for layer in model.model.layers:
            layer.forward = make_ckpt_forward(layer, layer.forward)
        log_main(f"Gradient checkpointing enabled ({ckpt_method})")

    # Move to TPU device
    model = model.to(device)

    # FSDP only when multi-chip is properly connected
    use_fsdp = world_size > 1
    if use_fsdp:
        auto_wrap_policy = partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls={GwenBitNetDecoderLayer},
        )
        model = FSDP(
            model,
            auto_wrap_policy=auto_wrap_policy,
            reshard_after_forward=True,
        )
        log_main(f"FSDP wrapped with {world_size} shards")
    else:
        log_main(f"Running without FSDP (world_size={world_size})")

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
        log_main(f"Teacher loaded: {teacher_model_name}")

    # Dataset
    log_main(f"Loading {stage} datasets...")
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
            log_main(f"Resuming from {ckpt_path}...")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            start_step = ckpt.get("global_step", 0)
            tokens_processed = ckpt.get("tokens_processed", 0)
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            except Exception as e:
                log_main(f"WARNING: Could not load optimizer/scheduler state: {e}")
            log_main(f"Resumed from step {start_step}")

    # WandB (main process only)
    wandb_run = None
    if args.wandb and is_main_process():
        import wandb
        wandb_run = wandb.init(
            project=wandb_project,
            name=f"{run_name}-tpu-v4x{world_size}",
            config={**config_dict, **train_cfg, "world_size": world_size},
        )

    # Training loop
    effective_batch = batch_size * grad_accum * world_size
    tokens_per_step = effective_batch * seq_len

    log_main(f"\nStarting {stage} training...")
    log_main(f"Micro batch per chip: {batch_size}")
    log_main(f"Grad accum: {grad_accum}")
    log_main(f"World size: {world_size}")
    log_main(f"Effective batch: {effective_batch}")
    log_main(f"Tokens/step: {tokens_per_step:,}")
    log_main(f"Total tokens: ~{max_steps * tokens_per_step / 1e9:.1f}B")
    log_main(f"Max steps: {max_steps:,}")
    log_main("")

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

        # Accumulate loss for logging (mark_step to materialize)
        xm.mark_step()
        loss_val = loss.item() * grad_accum
        log_interval_loss += loss_val
        tokens_processed += input_ids.numel() * world_size

        if (batch_idx + 1) % grad_accum == 0:
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            if use_fsdp:
                xm.optimizer_step(optimizer)
            else:
                optimizer.step()
                xm.mark_step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

            # Logging
            if global_step % log_interval == 0:
                if use_fsdp:
                    loss_tensor = torch.tensor([log_interval_loss], device=device)
                    reduced_loss = xm.mesh_reduce("loss", loss_tensor, lambda x: sum(x) / len(x))
                    avg_loss = reduced_loss.item() / (log_interval * grad_accum)
                else:
                    avg_loss = log_interval_loss / (log_interval * grad_accum)

                if is_main_process():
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
                if is_main_process():
                    save_dir.mkdir(parents=True, exist_ok=True)

                # Save checkpoint
                if use_fsdp:
                    xm.rendezvous("pre_save")
                if is_main_process():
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
                if use_fsdp:
                    xm.rendezvous("post_save")

            if global_step >= max_steps:
                break

    # Final save
    save_dir = Path(output_dir) / "final"
    if is_main_process():
        save_dir.mkdir(parents=True, exist_ok=True)
    if use_fsdp:
        xm.rendezvous("pre_final_save")
    if is_main_process():
        full_state = model.state_dict()
        xm.save(full_state, str(save_dir / "model.pt"))
        with open(save_dir / "config.json", "w") as f:
            json.dump(config_dict, f, indent=2)
        tokenizer.save_pretrained(save_dir)

    total_time = time.time() - start_time
    log_main(f"\n{'='*60}")
    log_main(f"Training complete! Stage: {stage}")
    log_main(f"  Steps: {global_step:,}")
    log_main(f"  Tokens: {tokens_processed/1e9:.2f}B")
    log_main(f"  Time: {total_time/3600:.1f} hours")
    log_main(f"  Model saved: {save_dir}")
    log_main(f"{'='*60}")

    if wandb_run is not None:
        wandb_run.finish()


def main():
    parser = argparse.ArgumentParser(description="Train GwenBitNet on TPU")
    parser.add_argument("--training-config", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/gwen_bitnet_4b_config.json")
    parser.add_argument("--resume-checkpoint", type=str, default=None)
    parser.add_argument("--wandb", action="store_true", default=False)
    args = parser.parse_args()

    train_fn(args)


if __name__ == "__main__":
    main()
