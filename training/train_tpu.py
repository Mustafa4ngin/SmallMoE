"""GwenBitNet TPU training — SPMD + FSDPv2 for multi-host pods.

Uses PyTorch/XLA SPMD mode: ONE process per host, all chips visible
through a global mesh. FSDPv2 (SpmdFullyShardedDataParallel) shards
model parameters, gradients, and optimizer states across the mesh.

Architecture (v4-32 = 4 hosts × 8 chips = 32 chips total):
  - Each host runs a single Python process
  - SPMD runtime exposes all 32 chips as a unified mesh
  - FSDPv2 shards model across 'fsdp' mesh axis
  - Data is sharded across 'fsdp' axis (each chip gets a slice)
  - No xmp.spawn needed — avoids host RAM OOM from multiple model copies

Launch (run on ALL workers simultaneously):
    gcloud compute tpus tpu-vm ssh $TPU_NAME --worker=all --zone=$ZONE \\
        --command="cd ~/gwentobitnet && PJRT_DEVICE=TPU python3 training/train_tpu.py \\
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

sys.path.insert(0, str(Path(__file__).parent.parent))

# ---------------------------------------------------------------------------
# Must set env before importing torch_xla
# ---------------------------------------------------------------------------
os.environ.setdefault("PJRT_DEVICE", "TPU")


def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps, min_lr_ratio=0.1):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _clip_grad_norm_spmd(
    model: torch.nn.Module,
    max_norm: float,
    num_devices: int,
) -> torch.Tensor:
    """Gradient clipping that is correct under FSDPv2 / SPMD sharding.

    In SPMD mode each device holds a *shard* of the gradients, so
    ``torch.nn.utils.clip_grad_norm_`` only sees the local shard and
    computes a norm that is roughly ``global_norm / sqrt(num_devices)``.
    This causes over-aggressive clipping.

    Fix: compute the sum-of-squares over the local shard, multiply by
    ``num_devices`` to recover the (approximate) global sum-of-squares,
    then derive the clip coefficient from that.

    All operations stay on-device (no .item() / host sync) so they fuse
    into the XLA graph.
    """
    parameters = [p for p in model.parameters() if p.grad is not None]
    if not parameters:
        return torch.tensor(0.0)

    device = parameters[0].grad.device

    # Local sum-of-squares (over this device's shard)
    local_norm_sq = torch.zeros(1, device=device, dtype=torch.float32)
    for p in parameters:
        local_norm_sq += p.grad.data.float().pow(2).sum()

    # Approximate global norm² = local × num_devices
    # (FSDPv2 shards each param across all devices on the 'fsdp' axis)
    global_norm_sq = local_norm_sq * num_devices
    global_norm = global_norm_sq.sqrt()

    # Clip coefficient (stays as tensor — no host sync)
    clip_coef = max_norm / (global_norm + 1e-6)
    clip_coef = torch.clamp(clip_coef, max=1.0)

    for p in parameters:
        p.grad.data.mul_(clip_coef)

    return global_norm


def train(args):
    """Main training function — one process per TPU host."""
    import numpy as np
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr
    import torch_xla.distributed.spmd as xs
    import torch_xla.distributed.parallel_loader as pl
    import torch.distributed as dist
    from functools import partial
    from torch.utils.data import DataLoader

    # ---- Enable SPMD mode (must be before any XLA tensor creation) --------
    xr.use_spmd()

    # ---- Import XLA backend for dist.init_process_group -------------------
    import torch_xla.distributed.xla_backend  # noqa: registers 'xla://'

    device = torch_xla.device()
    num_devices = xr.global_runtime_device_count()  # 16 for v4-32
    rank = xr.global_ordinal()                       # 0-3 (one per host)

    # In SPMD mode, global_ordinal() may return 0 on all hosts.
    # Use dist process group rank for reliable main detection.
    print(f"[INIT] Host starting — ordinal={rank}, devices={num_devices}", flush=True)

    # ---- Init process group for distributed checkpoint etc. ---------------
    dist.init_process_group("gloo", init_method="xla://")
    dist_rank = dist.get_rank()
    world_size = dist.get_world_size()
    is_main = (dist_rank == 0)

    def log(msg):
        if is_main:
            print(msg, flush=True)

    log(f"[INIT] SPMD mode enabled")
    log(f"[INIT] Global devices: {num_devices} chips")
    log(f"[INIT] Dist rank: {dist_rank}/{world_size}")
    log(f"[INIT] XLA device: {device}")

    # ---- Create SPMD mesh -------------------------------------------------
    device_ids = np.arange(num_devices)
    mesh_shape = (num_devices, 1)
    mesh = xs.Mesh(device_ids, mesh_shape, ("fsdp", "model"))
    xs.set_global_mesh(mesh)
    log(f"[INIT] SPMD mesh: shape={mesh_shape}, axes=('fsdp', 'model')")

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
    tokenizer_name = train_cfg.get("tokenizer_name", "Qwen/Qwen3-4B")

    # In SPMD mode, the single process feeds ALL devices.
    # Global batch = per_device_batch * num_devices (sharded on 'fsdp' axis).
    global_batch = per_device_batch * num_devices

    log(f"\n{'='*60}")
    log(f"GwenBitNet TPU Training — Stage: {stage.upper()}")
    log(f"{'='*60}")
    log(f"Model: {model_config_path}")
    log(f"Hidden: {config.hidden_size}, Layers: {config.num_hidden_layers}")
    log(f"Heads: {config.num_attention_heads} (KV: {config.num_key_value_heads})")
    log(f"Seq len: {seq_len}")
    log(f"Per-device batch: {per_device_batch}")
    log(f"Global batch (SPMD): {global_batch}")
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

    # ---- Create model on CPU in bfloat16 ----------------------------------
    log("Creating model on CPU (bfloat16)...")
    from model.modeling_gwen_bitnet import GwenBitNetForCausalLM, GwenBitNetDecoderLayer

    model = GwenBitNetForCausalLM(config)
    model = model.to(dtype=torch.bfloat16)

    params = model.count_parameters()
    log(f"Total parameters: {params['total']:,}")
    log(f"BitLinear: {params['bitlinear_params']:,}")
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

    # ---- Gradient checkpointing -------------------------------------------
    if use_grad_ckpt:
        from torch_xla.distributed.fsdp import checkpoint_module
        for i, layer in enumerate(model.model.layers):
            model.model.layers[i] = checkpoint_module(layer)
        log("Gradient checkpointing enabled")

    # ---- Move model to XLA device -----------------------------------------
    log(f"Moving model to {device}...")
    model = model.to(device)
    log("Model on XLA device")

    # ---- Wrap with FSDPv2 (SPMD-based FSDP) -------------------------------
    log("Wrapping model with FSDPv2 (SPMD)...")
    from torch_xla.experimental.spmd_fully_sharded_data_parallel import (
        SpmdFullyShardedDataParallel as FSDPv2,
    )
    from torch_xla.distributed.fsdp.wrap import transformer_auto_wrap_policy

    auto_wrap_policy = partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={GwenBitNetDecoderLayer},
    )

    # FSDPv2 needs a custom shard_output for dict outputs.
    # Our model returns {"logits": Tensor, "loss": Tensor|None, ...}
    # We shard the logits on the batch dim and leave loss (scalar) unsharded.
    def shard_output_fn(output, mesh):
        if isinstance(output, dict):
            for key, val in output.items():
                if isinstance(val, torch.Tensor) and val.dim() >= 2:
                    # Shard batch dim of multi-dim tensors (logits etc.)
                    xs.mark_sharding(val, mesh, ("fsdp",) + (None,) * (val.dim() - 1))
            # Don't shard scalars (loss) or None values
        elif isinstance(output, (tuple, list)):
            for val in output:
                if isinstance(val, torch.Tensor) and val.dim() >= 2:
                    xs.mark_sharding(val, mesh, ("fsdp",) + (None,) * (val.dim() - 1))

    model = FSDPv2(model, auto_wrap_policy=auto_wrap_policy,
                   shard_output=shard_output_fn)
    log("FSDPv2 wrapping complete — model sharded across mesh")

    # ---- Dataset -----------------------------------------------------------
    log(f"Loading {stage} datasets...")
    from training.data import PretrainDataset, SFTDataset

    # Each host gets a different seed for data diversity.
    # NOTE: Use dist_rank (from dist.get_rank()), NOT rank (from xr.global_ordinal()).
    # In SPMD mode, global_ordinal() may return 0 on ALL hosts, causing every
    # host to produce identical data and wasting N-1 hosts' compute.
    data_seed = 42 + dist_rank
    if stage in ("pretrain", "distill"):
        dataset = PretrainDataset(tokenizer=tokenizer, seq_len=seq_len, seed=data_seed)
    elif stage == "sft":
        dataset = SFTDataset(tokenizer=tokenizer, max_len=seq_len, seed=data_seed)
    else:
        dataset = PretrainDataset(tokenizer=tokenizer, seq_len=seq_len, seed=data_seed)

    # DataLoader — num_workers=0 for streaming datasets (avoids deadlock)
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

    # Wrap with MpDeviceLoader for async host-to-device transfer + sharding.
    # input_sharding shards the batch dim across 'fsdp' axis.
    input_sharding = xs.ShardingSpec(mesh, ("fsdp", None))
    mp_dataloader = pl.MpDeviceLoader(
        dataloader,
        device,
        input_sharding=input_sharding,
    )

    # ---- Optimizer & scheduler ---------------------------------------------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(beta1, beta2),
        weight_decay=weight_decay,
        eps=1e-8,
    )

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, warmup_steps=warmup_steps, total_steps=max_steps,
        min_lr_ratio=min_lr_ratio,
    )

    # ---- Resume optimizer/scheduler state ----------------------------------
    start_step = 0
    tokens_processed = 0
    if args.resume_checkpoint:
        resume_dir = Path(args.resume_checkpoint)

        # Detect checkpoint format
        meta_path = resume_dir / "training_meta.json"
        legacy_path = resume_dir / "training_state.pt"

        if meta_path.exists():
            # ---- dist_cp format (recommended) ----
            log(f"Resuming from dist_cp checkpoint: {resume_dir}...")
            with open(meta_path) as f:
                meta = json.load(f)
            start_step = meta.get("global_step", 0)
            tokens_processed = meta.get("tokens_processed", 0)

            try:
                import torch.distributed.checkpoint as dist_cp
                from torch_xla.experimental.distributed_checkpoint import (
                    SPMDLoadPlanner,
                )
                state_dict = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                }
                dist_cp.load(
                    state_dict=state_dict,
                    storage_reader=dist_cp.FileSystemReader(str(resume_dir)),
                    planner=SPMDLoadPlanner(),
                )
                model.load_state_dict(state_dict["model"])
                optimizer.load_state_dict(state_dict["optimizer"])
                scheduler.load_state_dict(state_dict["scheduler"])
                log(f"Resumed (dist_cp) from step {start_step}")
            except Exception as e:
                log(f"WARNING: dist_cp load failed ({e}), skipping optimizer/scheduler resume")

        elif legacy_path.exists():
            # ---- Legacy xm.save format ----
            log(f"Resuming from legacy checkpoint: {legacy_path}...")
            ckpt = torch.load(legacy_path, map_location="cpu", weights_only=True)
            start_step = ckpt.get("global_step", 0)
            tokens_processed = ckpt.get("tokens_processed", 0)
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            except Exception as e:
                log(f"WARNING: Could not load optimizer/scheduler state: {e}")
            del ckpt
            log(f"Resumed (legacy) from step {start_step}")

        else:
            log(f"WARNING: No checkpoint state found at {resume_dir}")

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
    log(f"Global batch (SPMD): {global_batch}")
    log(f"Grad accum: {grad_accum}")
    log(f"Effective batch: {effective_batch}")
    log(f"Tokens/step: {tokens_per_step:,}")
    log(f"Total tokens: ~{max_steps * tokens_per_step / 1e9:.1f}B")
    log(f"Max steps: {max_steps:,}")
    log("")

    model.train()
    global_step = start_step
    running_loss = 0.0
    start_time = time.time()

    optimizer.zero_grad()

    for batch_idx, batch in enumerate(mp_dataloader):
        # Skip batches if resuming
        if batch_idx < start_step * grad_accum:
            if batch_idx % 1000 == 0 and is_main:
                print(f"  Skipping batch {batch_idx}/{start_step * grad_accum}...",
                      flush=True)
            continue

        input_ids = batch["input_ids"]   # Already on XLA device, sharded
        labels = batch["labels"]

        # Forward pass
        output = model(input_ids=input_ids, labels=labels)
        raw_loss = output["loss"]
        loss = raw_loss / grad_accum

        # Backward pass
        loss.backward()

        # Only mark_step between micro-batches when doing gradient accumulation
        if grad_accum > 1 and (batch_idx + 1) % grad_accum != 0:
            xm.mark_step()

        if (batch_idx + 1) % grad_accum == 0:
            # Gradient clipping — SPMD-aware.
            # NOTE: torch.nn.utils.clip_grad_norm_ computes a LOCAL norm
            # over each device's gradient shard, not the true global norm.
            # In FSDPv2/SPMD with N devices, the local norm ≈ global/√N,
            # leading to over-aggressive clipping that can stall training.
            # We scale the local norm² by num_devices to approximate the
            # global norm, then clip uniformly.
            if max_grad_norm > 0:
                _clip_grad_norm_spmd(model, max_grad_norm, num_devices)

            # Optimizer step
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            xm.mark_step()  # Single mark_step per optimizer step

            global_step += 1
            tokens_processed += tokens_per_step

            if global_step % log_interval == 0:
                # .item() triggers XLA sync — only at log intervals
                running_loss = raw_loss.item()

                if is_main:
                    elapsed = time.time() - start_time
                    tps = tokens_processed / elapsed if elapsed > 0 else 0
                    current_lr = scheduler.get_last_lr()[0]

                    log_line = (
                        f"[{stage.upper()}] "
                        f"Step {global_step:>7d}/{max_steps} | "
                        f"Loss: {running_loss:.4f} | "
                        f"LR: {current_lr:.2e} | "
                        f"Tok/s: {tps:,.0f} | "
                        f"Tokens: {tokens_processed/1e9:.3f}B"
                    )
                    print(log_line, flush=True)

                    if wandb_run is not None:
                        wandb_run.log({
                            "loss": running_loss,
                            "learning_rate": current_lr,
                            "tokens_per_second": tps,
                            "tokens_processed": tokens_processed,
                            "global_step": global_step,
                        }, step=global_step)

            # Save checkpoint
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
                )

            if global_step >= max_steps:
                break

    # ---- Final save --------------------------------------------------------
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

    dist.destroy_process_group()


def _save_checkpoint(
    model, optimizer, scheduler, tokenizer,
    config_dict, train_cfg, stage,
    global_step, tokens_processed,
    output_dir, is_main, is_final=False,
):
    """Save checkpoint — full model state from SPMD-sharded model.

    Uses ``torch.distributed.checkpoint`` with ``SPMDSavePlanner`` when
    available (the officially recommended approach for multi-host SPMD).
    Falls back to ``xm.save`` (master-only, sufficient for single-host
    or when dist_cp is not installed).

    NOTE on xm.save: In SPMD mode, ``model.state_dict()`` triggers an
    all-gather that consolidates shards into a full tensor on every host.
    ``xm.save`` then writes only on ordinal-0.  This works but is
    memory-intensive (full model on every host).  ``dist_cp`` avoids
    this by saving shards directly.
    """
    import torch_xla.core.xla_model as xm
    import torch.distributed as dist

    tag = "final" if is_final else f"checkpoint-{global_step}"
    save_dir = Path(output_dir) / tag

    # Ensure directory exists on all hosts (needed for dist_cp)
    if is_main:
        save_dir.mkdir(parents=True, exist_ok=True)
    # Barrier so non-main hosts wait for mkdir
    if dist.is_initialized():
        dist.barrier()

    # ---- Try distributed checkpoint (recommended for multi-host SPMD) ----
    _saved_with_dist_cp = False
    try:
        import torch.distributed.checkpoint as dist_cp
        from torch_xla.experimental.distributed_checkpoint import (
            SPMDSavePlanner,
        )

        state_dict = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        }

        dist_cp.save(
            state_dict=state_dict,
            storage_writer=dist_cp.FileSystemWriter(str(save_dir)),
            planner=SPMDSavePlanner(),
        )
        _saved_with_dist_cp = True

        # Save lightweight metadata (only on main)
        if is_main:
            import json as _json
            meta = {
                "global_step": global_step,
                "tokens_processed": tokens_processed,
                "config": config_dict,
                "train_config": train_cfg,
                "stage": stage,
                "checkpoint_format": "dist_cp",
            }
            with open(save_dir / "training_meta.json", "w") as f:
                _json.dump(meta, f, indent=2)

    except (ImportError, Exception) as e:
        if is_main:
            print(f"  ⚠ dist_cp save failed ({e}), falling back to xm.save",
                  flush=True)

    # ---- Fallback: xm.save (works single-host, best-effort multi-host) ---
    if not _saved_with_dist_cp:
        model_state = model.state_dict()
        xm.save(model_state, str(save_dir / "model.pt"))

        training_state = {
            "global_step": global_step,
            "tokens_processed": tokens_processed,
            "config": config_dict,
            "train_config": train_cfg,
            "stage": stage,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "checkpoint_format": "xm_save",
        }
        xm.save(training_state, str(save_dir / "training_state.pt"))

    if is_main:
        with open(save_dir / "config.json", "w") as f:
            json.dump(config_dict, f, indent=2)
        tokenizer.save_pretrained(save_dir)
        fmt = "dist_cp" if _saved_with_dist_cp else "xm.save"
        print(f"  ✓ Checkpoint saved ({fmt}): {save_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train GwenBitNet on TPU (SPMD + FSDPv2)")
    parser.add_argument("--training-config", type=str, required=True,
                        help="Path to training config JSON")
    parser.add_argument("--config", type=str, default="configs/gwen_bitnet_4b_config.json",
                        help="Path to model config JSON (fallback)")
    parser.add_argument("--resume-checkpoint", type=str, default=None,
                        help="Path to checkpoint directory to resume from")
    parser.add_argument("--wandb", action="store_true", default=False,
                        help="Enable WandB logging")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
