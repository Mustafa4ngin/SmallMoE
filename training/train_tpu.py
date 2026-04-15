"""GwenBitNet TPU training -- FSDP for multi-host TPU v4 pods.

Uses standard PyTorch/XLA multi-process mode: each worker runs one process
per host, each process sees the local TPU chips. FSDP shards model
parameters, gradients, and optimizer states across all devices.

Architecture (v4-32 = 4 hosts x 4 chips = 16 devices total):
  - Each host runs ONE Python process (launched via --worker=all)
  - Each process sees 4 local TPU chips
  - FSDP shards model across all 16 devices via xla:// backend
  - Data is sharded per-process (each host gets unique data)

Launch (run on ALL workers simultaneously):
    gcloud compute tpus tpu-vm ssh $TPU_NAME --worker=all --zone=$ZONE \\
        --command='cd ~/gwentobitnet && PJRT_DEVICE=TPU python3 training/train_tpu.py --training-config configs/pretrain_8b_config.json'
"""

import os
os.environ.setdefault("PJRT_DEVICE", "TPU")

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))


def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps, min_lr_ratio=0.1):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train(args):
    """Main training function -- one process per TPU host, SPMD across all chips."""
    import numpy as np
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr
    import torch_xla.distributed.spmd as xs
    import torch_xla.distributed.parallel_loader as pl
    from torch.utils.data import DataLoader
    from functools import partial

    # Enable SPMD mode (must be before any XLA tensor creation)
    xr.use_spmd()

    device = xm.xla_device()
    num_devices = xr.global_runtime_device_count()
    rank = xr.global_ordinal()
    is_main = (rank == 0)

    # Create SPMD mesh
    mesh = xs.Mesh(np.arange(num_devices), (num_devices,), ("fsdp",))
    xs.set_global_mesh(mesh)

    def log(msg):
        if is_main:
            print(msg, flush=True)

    log(f"[INIT] SPMD rank={rank}, devices={num_devices}, device={device}")

    # ---- Load config ------------------------------------------------------
    with open(args.training_config) as f:
        train_cfg = json.load(f)

    stage = train_cfg.get("stage", "pretrain")

    model_config_path = train_cfg.get("model_config", args.config)
    with open(model_config_path) as f:
        config_dict = json.load(f)

    from model.configuration_gwen_bitnet import GwenBitNetConfig
    config = GwenBitNetConfig(
        **{k: v for k, v in config_dict.items() if not k.startswith("_")}
    )

    seq_len = train_cfg.get("seq_len", 2048)
    per_device_batch = train_cfg.get("batch_size", 4)
    grad_accum = train_cfg.get("gradient_accumulation_steps", 4)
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
    wandb_project = train_cfg.get("wandb_project", "gwen-bitnet")
    run_name = train_cfg.get("run_name", f"gwenbitnet-{stage}")
    resume_from = train_cfg.get("resume_from", None)
    tokenizer_name = train_cfg.get("tokenizer_name", "Qwen/Qwen3-8B")

    # SPMD: single process feeds all devices; global = per_device * num_devices
    global_batch = per_device_batch * num_devices

    log(f"\n{'='*60}")
    log(f"GwenBitNet TPU Training -- Stage: {stage.upper()}")
    log(f"{'='*60}")
    log(f"Model: {model_config_path}")
    log(f"Hidden: {config.hidden_size}, Layers: {config.num_hidden_layers}")
    log(f"Heads: {config.num_attention_heads} (KV: {config.num_key_value_heads})")
    log(f"Seq len: {seq_len}")
    log(f"Per-device batch: {per_device_batch}")
    log(f"Global batch: {global_batch}")
    log(f"Grad accum: {grad_accum}")
    log(f"Effective batch: {global_batch * grad_accum}")
    log(f"Devices: {num_devices} TPU chips")
    log(f"{'='*60}\n")

    # ---- Tokenizer --------------------------------------------------------
    from transformers import AutoTokenizer
    tokenizer_path = train_cfg.get("tokenizer_path", None)
    if tokenizer_path and Path(tokenizer_path).exists():
        log(f"Loading tokenizer from local: {tokenizer_path}")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    else:
        log(f"Loading tokenizer from hub: {tokenizer_name}")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- LoRA config ------------------------------------------------------
    use_lora = stage == "lora" or train_cfg.get("use_lora", False)
    lora_rank = train_cfg.get("lora_rank", 64)
    lora_alpha = train_cfg.get("lora_alpha", 128.0)
    lora_dropout = train_cfg.get("lora_dropout", 0.0)
    lora_train_norms = train_cfg.get("lora_train_norms", True)
    lora_train_embed = train_cfg.get("lora_train_embed", False)
    lora_train_lm_head = train_cfg.get("lora_train_lm_head", False)
    max_checkpoints = train_cfg.get("max_checkpoints", 3)

    # ---- Create model on CPU in fp32 (XLA FSDP requires fp32 params) ------
    log("Creating model on CPU (fp32)...")
    from model.modeling_gwen_bitnet import GwenBitNetForCausalLM, GwenBitNetDecoderLayer

    model = GwenBitNetForCausalLM(config)

    params = model.count_parameters()
    log(f"Total parameters: {params['total']:,}")
    log(f"Ternary: {params['ternary_params']:,}")
    log(f"Effective size: {params['effective_size_mb']:.0f} MB")

    # ---- Load checkpoint weights (on CPU before FSDP) ---------------------
    if resume_from:
        resume_path = Path(resume_from)
        model_pt = resume_path / "model.pt"
        ckpt_pt = resume_path / "checkpoint.pt"
        if model_pt.exists():
            log(f"Loading weights from {model_pt}...")
            state_dict = torch.load(model_pt, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict, strict=False)
            del state_dict
            log("Weights loaded")
        elif ckpt_pt.exists():
            log(f"Loading checkpoint from {ckpt_pt}...")
            ckpt = torch.load(ckpt_pt, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
            del ckpt
            log("Checkpoint loaded")

    # ---- Apply LoRA (on CPU, before FSDP) ---------------------------------
    lora_trainable = None
    if use_lora:
        from model.lora import apply_lora
        lora_trainable = apply_lora(
            model, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout,
            train_norms=lora_train_norms, train_embed=lora_train_embed,
            train_lm_head=lora_train_lm_head,
        )
        trainable_count = sum(p.numel() for p in lora_trainable)
        log(f"[LoRA] Trainable params: {trainable_count:,}")

        lora_ckpt = train_cfg.get("lora_resume_from", None)
        if lora_ckpt:
            lora_path = Path(lora_ckpt)
            if (lora_path / "lora_adapter.pt").exists():
                from model.lora import load_lora_only
                load_lora_only(model, str(lora_path / "lora_adapter.pt"))
                log(f"[LoRA] Resumed adapter from {lora_path}")

    # ---- Gradient checkpointing -------------------------------------------
    if use_grad_ckpt:
        try:
            from torch_xla.utils.checkpoint import checkpoint as xla_checkpoint
        except ImportError:
            xla_checkpoint = None

        def make_ckpt_forward(module, orig_fn):
            def ckpt_forward(*fwd_args, **fwd_kwargs):
                if module.training:
                    # XLA checkpoint doesn't support kwargs - wrap fn to bake them in
                    def fn_no_kwargs(*a):
                        return orig_fn(*a, **fwd_kwargs)
                    if xla_checkpoint is not None:
                        return xla_checkpoint(fn_no_kwargs, *fwd_args)
                    else:
                        return torch.utils.checkpoint.checkpoint(
                            fn_no_kwargs, *fwd_args, use_reentrant=True
                        )
                return orig_fn(*fwd_args, **fwd_kwargs)
            return ckpt_forward

        for layer in model.model.layers:
            layer.forward = make_ckpt_forward(layer, layer.forward)
        log("Gradient checkpointing enabled")

    # ---- Move model to XLA device -----------------------------------------
    log(f"Moving model to {device}...")
    model = model.to(device)
    log("Model on XLA device")

    # ---- Wrap with FSDPv2 (SPMD-based) ------------------------------------
    log("Wrapping model with FSDPv2 (SPMD)...")
    from torch_xla.experimental.spmd_fully_sharded_data_parallel import (
        SpmdFullyShardedDataParallel as FSDPv2,
    )
    from torch_xla.distributed.fsdp.wrap import transformer_auto_wrap_policy

    auto_wrap_policy = partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={GwenBitNetDecoderLayer},
    )

    def shard_output_fn(output, mesh):
        if isinstance(output, dict):
            for key, val in output.items():
                if isinstance(val, torch.Tensor) and val.dim() >= 2:
                    xs.mark_sharding(val, mesh, ("fsdp",) + (None,) * (val.dim() - 1))

    model = FSDPv2(model, auto_wrap_policy=auto_wrap_policy,
                   shard_output=shard_output_fn)
    log(f"FSDPv2 wrapping complete -- model sharded across {num_devices} devices")

    # ---- Dataset -----------------------------------------------------------
    log(f"Loading {stage} datasets...")
    from training.data import PretrainDataset, SFTDataset

    # SPMD: single process, use rank for seed diversity across hosts
    data_seed = 42 + rank
    if stage in ("pretrain", "distill"):
        dataset = PretrainDataset(tokenizer=tokenizer, seq_len=seq_len, seed=data_seed)
    elif stage == "sft":
        dataset = SFTDataset(tokenizer=tokenizer, max_len=seq_len, seed=data_seed)
    else:
        dataset = PretrainDataset(tokenizer=tokenizer, seq_len=seq_len, seed=data_seed)

    dl_num_workers = train_cfg.get("num_workers", 0)
    dl_kwargs = dict(
        batch_size=global_batch,
        num_workers=dl_num_workers,
        drop_last=True,
    )
    if dl_num_workers > 0:
        dl_kwargs["prefetch_factor"] = 4
        dl_kwargs["persistent_workers"] = True
    dataloader = DataLoader(dataset, **dl_kwargs)

    # Wrap with MpDeviceLoader + input sharding across SPMD mesh
    input_sharding = xs.ShardingSpec(mesh, ("fsdp", None))
    mp_dataloader = pl.MpDeviceLoader(
        dataloader, device, input_sharding=input_sharding,
    )

    # ---- Optimizer & scheduler ---------------------------------------------
    if use_lora:
        opt_params = [p for p in model.parameters() if p.requires_grad]
        log(f"[LoRA] Optimizer: {len(opt_params)} parameter groups")
    else:
        opt_params = model.parameters()

    optimizer = torch.optim.AdamW(
        opt_params,
        lr=lr,
        betas=(beta1, beta2),
        weight_decay=weight_decay,
        eps=1e-8,
    )

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, warmup_steps=warmup_steps, total_steps=max_steps,
        min_lr_ratio=min_lr_ratio,
    )

    # ---- Resume training state --------------------------------------------
    start_step = 0
    tokens_processed = 0
    if args.resume_checkpoint:
        resume_dir = Path(args.resume_checkpoint)
        meta_path = resume_dir / "training_meta.json"
        legacy_path = resume_dir / "training_state.pt"

        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            start_step = meta.get("global_step", 0)
            tokens_processed = meta.get("tokens_processed", 0)
            log(f"Resumed from step {start_step} (meta)")
        elif legacy_path.exists():
            ckpt = torch.load(legacy_path, map_location="cpu", weights_only=True)
            start_step = ckpt.get("global_step", 0)
            tokens_processed = ckpt.get("tokens_processed", 0)
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            except Exception as e:
                log(f"WARNING: Could not load optimizer/scheduler: {e}")
            del ckpt
            log(f"Resumed from step {start_step} (legacy)")
        else:
            log(f"WARNING: No checkpoint state at {resume_dir}")

        if start_step > 0:
            for _ in range(start_step):
                scheduler.step()
            log(f"Scheduler fast-forwarded to step {start_step}")

    # ---- WandB (main process only) ----------------------------------------
    wandb_run = None
    if args.wandb and is_main:
        try:
            import wandb
            wandb_run = wandb.init(
                project=wandb_project,
                name=f"{run_name}-tpu-v4x{num_devices}",
                config={
                    **config_dict, **train_cfg,
                    "num_devices": num_devices,
                    "global_batch": global_batch,
                    "effective_batch": global_batch * grad_accum,
                },
            )
            log("WandB initialized")
        except Exception as e:
            log(f"WARNING: WandB init failed: {e}")

    # ---- Training loop -----------------------------------------------------
    effective_batch = global_batch * grad_accum
    tokens_per_step = effective_batch * seq_len

    log(f"\nStarting {stage} training...")
    log(f"Per-device batch: {per_device_batch}")
    log(f"Global batch: {global_batch}")
    log(f"Grad accum: {grad_accum}")
    log(f"Effective batch: {effective_batch}")
    log(f"Tokens/step: {tokens_per_step:,}")
    log(f"Total tokens: ~{max_steps * tokens_per_step / 1e9:.1f}B")
    log(f"Max steps: {max_steps:,}")
    log("")

    model.train()
    global_step = start_step
    log_loss_accum = 0.0
    log_loss_count = 0
    start_time = time.time()

    optimizer.zero_grad()

    for batch_idx, batch in enumerate(mp_dataloader):
        input_ids = batch["input_ids"]
        labels = batch["labels"]

        output = model(input_ids=input_ids, labels=labels)
        raw_loss = output["loss"]
        loss = raw_loss / grad_accum

        loss.backward()

        if grad_accum > 1 and (batch_idx + 1) % grad_accum != 0:
            xm.mark_step()

        if (batch_idx + 1) % grad_accum == 0:
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            xm.mark_step()

            global_step += 1
            tokens_processed += tokens_per_step

            log_loss_accum = log_loss_accum + raw_loss.detach()
            log_loss_count += 1

            if global_step % log_interval == 0:
                avg_loss = (log_loss_accum / log_loss_count).item()
                log_loss_accum = 0.0
                log_loss_count = 0

                if is_main:
                    elapsed = time.time() - start_time
                    tps = tokens_processed / elapsed if elapsed > 0 else 0
                    current_lr = scheduler.get_last_lr()[0]

                    log_line = (
                        f"[{stage.upper()}] "
                        f"Step {global_step:>7d}/{max_steps} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"LR: {current_lr:.2e} | "
                        f"Tok/s: {tps:,.0f} | "
                        f"Tokens: {tokens_processed/1e9:.3f}B"
                    )
                    print(log_line, flush=True)

                    if wandb_run is not None:
                        wandb_run.log({
                            "loss": avg_loss,
                            "learning_rate": current_lr,
                            "tokens_per_second": tps,
                            "tokens_processed": tokens_processed,
                            "global_step": global_step,
                        }, step=global_step)

            if global_step % save_interval == 0:
                _save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    tokenizer=tokenizer,
                    config_dict=config_dict,
                    train_cfg=train_cfg,
                    stage=stage,
                    global_step=global_step,
                    tokens_processed=tokens_processed,
                    output_dir=output_dir,
                    is_main=is_main,
                    max_checkpoints=max_checkpoints,
                )

            if global_step >= max_steps:
                break

    # ---- LoRA merge -------------------------------------------------------
    if use_lora:
        log("[LoRA] Merging adapters...")
        from model.lora import merge_lora
        merge_lora(model)

    # ---- Final save -------------------------------------------------------
    _save_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        tokenizer=tokenizer,
        config_dict=config_dict,
        train_cfg=train_cfg,
        stage=stage,
        global_step=global_step,
        tokens_processed=tokens_processed,
        output_dir=output_dir,
        is_main=is_main,
        is_final=True,
        max_checkpoints=max_checkpoints,
    )

    total_time = time.time() - start_time
    log(f"\n{'='*60}")
    log(f"Training complete! Stage: {stage}")
    log(f"  Steps: {global_step:,}")
    log(f"  Tokens: {tokens_processed/1e9:.2f}B")
    log(f"  Time: {total_time/3600:.1f} hours")
    log(f"  Avg tok/s: {tokens_processed/total_time:,.0f}")
    log(f"{'='*60}")

    if wandb_run is not None:
        wandb_run.finish()


def _save_checkpoint(
    model, optimizer, scheduler, tokenizer,
    config_dict, train_cfg, stage,
    global_step, tokens_processed,
    output_dir, is_main, is_final=False,
    max_checkpoints=3,
):
    """Save checkpoint via xm.save (only rank 0 writes to disk)."""
    import torch_xla.core.xla_model as xm

    tag = "final" if is_final else f"checkpoint-{global_step}"
    save_dir = Path(output_dir) / tag

    if is_main:
        save_dir.mkdir(parents=True, exist_ok=True)

    use_lora = stage == "lora" or train_cfg.get("use_lora", False)

    try:
        if use_lora and not is_final:
            lora_state = {
                k: v for k, v in model.state_dict().items()
                if "lora_A" in k or "lora_B" in k or "norm" in k
            }
            xm.save(lora_state, str(save_dir / "lora_adapter.pt"))
        else:
            model_state = model.state_dict()
            xm.save(model_state, str(save_dir / "model.pt"))

        if is_main:
            meta = {
                "global_step": global_step,
                "tokens_processed": tokens_processed,
                "config": config_dict,
                "train_config": train_cfg,
                "stage": stage,
                "lora": use_lora,
            }
            with open(save_dir / "training_meta.json", "w") as f:
                json.dump(meta, f, indent=2)
            with open(save_dir / "config.json", "w") as f:
                json.dump(config_dict, f, indent=2)
            tokenizer.save_pretrained(save_dir)
            print(f"  Checkpoint saved: {save_dir}", flush=True)

            gcs_bucket = train_cfg.get("checkpoint_gcs", None)
            if gcs_bucket:
                import subprocess
                gcs_dest = f"{gcs_bucket.rstrip('/')}/{tag}"
                print(f"  Uploading to {gcs_dest}...", flush=True)
                ret = subprocess.run(
                    ["gsutil", "-m", "cp", "-r", str(save_dir), gcs_dest],
                    capture_output=True, text=True,
                )
                if ret.returncode == 0:
                    import shutil
                    shutil.rmtree(save_dir)
                    print(f"  Uploaded & cleaned local: {gcs_dest}", flush=True)
                else:
                    print(f"  GCS upload failed (keeping local): {ret.stderr[:200]}", flush=True)

            if not is_final and max_checkpoints > 0:
                _cleanup_old_checkpoints(output_dir, max_checkpoints)

    except Exception as e:
        if is_main:
            print(f"  Checkpoint save error: {e}", flush=True)


def _cleanup_old_checkpoints(output_dir: str, max_keep: int):
    """Remove old checkpoint directories, keeping only the most recent ones."""
    import shutil

    ckpt_dirs = []
    base = Path(output_dir)
    if not base.exists():
        return
    for d in base.iterdir():
        if d.is_dir() and d.name.startswith("checkpoint-"):
            try:
                step = int(d.name.split("-")[1])
                ckpt_dirs.append((step, d))
            except (ValueError, IndexError):
                pass

    ckpt_dirs.sort(key=lambda x: x[0])

    while len(ckpt_dirs) > max_keep:
        step, old_dir = ckpt_dirs.pop(0)
        try:
            shutil.rmtree(old_dir)
            print(f"  Cleaned up old checkpoint: {old_dir}", flush=True)
        except Exception as e:
            print(f"  Warning: Could not remove {old_dir}: {e}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train GwenBitNet on TPU (FSDP)")
    parser.add_argument("--training-config", type=str, required=True,
                        help="Path to training config JSON")
    parser.add_argument("--config", type=str, default="configs/gwen_bitnet_8b_config.json",
                        help="Path to model config JSON (fallback)")
    parser.add_argument("--resume-checkpoint", type=str, default=None,
                        help="Path to checkpoint directory to resume from")
    parser.add_argument("--wandb", action="store_true", default=False,
                        help="Enable WandB logging")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
