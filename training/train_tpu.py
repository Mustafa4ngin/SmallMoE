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

Launch (run on worker 0 only — SPMD manages all chips from single process):
    gcloud compute tpus tpu-vm ssh $TPU_NAME --worker=0 --zone=$ZONE \\
        --command='cd ~/gwentobitnet && PJRT_DEVICE=TPU python3 training/train_tpu.py --training-config configs/pretrain_config.json'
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
    from functools import partial
    from torch.utils.data import DataLoader

    # ---- Enable SPMD mode (must be before any XLA tensor creation) --------
    import time as _time
    import glob
    _time.sleep(10)  # Wait for TPU runtime to fully initialize
    # NOTE: xr.use_spmd() causes SIGABRT with current torch_xla/libtpu versions
    # Runtime is automatically initialized when first XLA tensor is created

    # Auto-detect accessible TPU chips (some VMs have permission issues on certain /dev/accel*)
    accel_devices = sorted(glob.glob("/dev/accel*"))
    if not accel_devices:
        raise RuntimeError("No /dev/accel* devices found! Is this a TPU VM?")

    accessible = []
    for dev in accel_devices:
        try:
            with open(dev, "rb"):
                accessible.append(int(dev.replace("/dev/accel", "")))
        except PermissionError:
            print(f"[WARN] No permission for {dev}, skipping", flush=True)

    if not accessible:
        raise RuntimeError(
            "No accessible TPU devices (all gave Operation not permitted).\n"
            "This usually means torch_xla/libtpu version mismatch.\n"
            "Run: pip install torch_xla[tpu]~=2.5.0 -f https://storage.googleapis.com/libtpu-releases/index.html"
        )

    os.environ.setdefault("TPU_VISIBLE_DEVICES", ",".join(map(str, accessible)))
    os.environ.setdefault("XLA_FLAGS", f"--xla_force_host_platform_device_count={len(accessible)}")
    print(f"[INIT] Using {len(accessible)} accessible TPU chips: {accessible}", flush=True)

    # ---- Import XLA backend for dist.init_process_group -------------------
    import torch_xla.distributed.xla_backend  # noqa: registers 'xla://'

    try:
        device = torch_xla.device()
    except Exception as e:
        print(f"[ERROR] torch_xla.device() failed: {e}", flush=True)
        print("[INFO] Trying to list available devices...", flush=True)
        try:
            import subprocess
            result = subprocess.run("ls -la /dev/accel*", shell=True, capture_output=True, text=True)
            print(f"[DEBUG] /dev/accel devices: {result.stdout}", flush=True)
        except Exception:
            pass
        raise
    try:
        num_devices = xr.global_runtime_device_count()
    except Exception:
        # Fallback: try world_size or default to 16 for v4-32
        try:
            num_devices = xr.world_size()
        except Exception:
            num_devices = 16
    rank = xr.global_ordinal()  # 0-3 (one per host)

    # In SPMD mode, global_ordinal() may return 0 on all hosts.
    # Use dist process group rank for reliable main detection.
    print(f"[INIT] Host starting — ordinal={rank}, devices={num_devices}", flush=True)

    # ---- SPMD: use host_index for main detection (no dist process group needed) ----
    # In SPMD mode, global_ordinal() often returns 0 on all hosts.
    # Use xr.host_index() or xr.global_ordinal() + mesh for coordination.
    try:
        host_idx = xr.host_index()
    except Exception:
        host_idx = rank
    is_main = (host_idx == 0)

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
    tokenizer_name = train_cfg.get("tokenizer_name", "Qwen/Qwen3-8B")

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

    # ---- LoRA config --------------------------------------------------------
    use_lora = stage == "lora" or train_cfg.get("use_lora", False)
    lora_rank = train_cfg.get("lora_rank", 64)
    lora_alpha = train_cfg.get("lora_alpha", 128.0)
    lora_dropout = train_cfg.get("lora_dropout", 0.0)
    lora_train_norms = train_cfg.get("lora_train_norms", True)
    lora_train_embed = train_cfg.get("lora_train_embed", False)
    lora_train_lm_head = train_cfg.get("lora_train_lm_head", False)
    max_checkpoints = train_cfg.get("max_checkpoints", 3)

    # ---- Create model on CPU in bfloat16 ----------------------------------
    log("Creating model on CPU (bfloat16)...")
    from model.modeling_gwen_bitnet import GwenBitNetForCausalLM, GwenBitNetDecoderLayer

    model = GwenBitNetForCausalLM(config)
    model = model.to(dtype=torch.bfloat16)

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

        # Load LoRA checkpoint if it exists
        lora_ckpt = train_cfg.get("lora_resume_from", None)
        if lora_ckpt:
            lora_path = Path(lora_ckpt)
            if (lora_path / "lora_adapter.pt").exists():
                from model.lora import load_lora_only
                load_lora_only(model, str(lora_path / "lora_adapter.pt"))
                log(f"[LoRA] Resumed adapter from {lora_path}")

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
    if use_lora:
        # Only optimize trainable (LoRA + unfrozen) parameters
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

    # ---- Resume training state -----------------------------------------------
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

        # Fast-forward scheduler to correct step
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
    log(f"Global batch (SPMD): {global_batch}")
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

            # Accumulate loss (no .item() — stays on device, no sync)
            log_loss_accum = log_loss_accum + raw_loss
            log_loss_count += 1

            if global_step % log_interval == 0:
                # .item() triggers XLA sync — only at log intervals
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
                    max_checkpoints=max_checkpoints,
                )

            if global_step >= max_steps:
                break

    # ---- LoRA merge (via consolidated state_dict, not in-place on sharded model)
    if use_lora:
        log("[LoRA] Extracting consolidated state_dict for merge...")
        import torch_xla.core.xla_model as xm
        full_state = model.state_dict()  # FSDPv2 consolidates automatically

        # Merge on CPU: reconstruct model, apply LoRA, load state, merge
        from model.lora import apply_lora as _apply, merge_lora as _merge
        merge_model = GwenBitNetForCausalLM(config).to(dtype=torch.bfloat16)
        _apply(merge_model, rank=lora_rank, alpha=lora_alpha)
        merge_model.load_state_dict(full_state, strict=False)
        _merge(merge_model)

        # Save merged model
        tag_final = Path(output_dir) / "final"
        if is_main:
            tag_final.mkdir(parents=True, exist_ok=True)
        xm.save(merge_model.state_dict(), str(tag_final / "model.pt"))
        if is_main:
            meta = {
                "global_step": global_step,
                "tokens_processed": tokens_processed,
                "config": config_dict,
                "train_config": train_cfg,
                "stage": stage,
                "lora_merged": True,
            }
            with open(tag_final / "training_meta.json", "w") as f:
                json.dump(meta, f, indent=2)
            with open(tag_final / "config.json", "w") as f:
                json.dump(config_dict, f, indent=2)
            tokenizer.save_pretrained(tag_final)
            log(f"[LoRA] Merged model saved: {tag_final}")
        del merge_model, full_state

    # ---- Final save (non-LoRA only; LoRA already saved merged above) --------
    if not use_lora:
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
    """Save checkpoint via xm.save (handles SPMD consolidation).

    In LoRA mode, saves only the adapter weights (small file).
    Automatically cleans up old checkpoints to prevent disk overflow.
    """
    import torch_xla.core.xla_model as xm

    tag = "final" if is_final else f"checkpoint-{global_step}"
    save_dir = Path(output_dir) / tag

    if is_main:
        save_dir.mkdir(parents=True, exist_ok=True)

    use_lora = stage == "lora" or train_cfg.get("use_lora", False)

    try:
        if use_lora and not is_final:
            # LoRA mode: save only trainable parameters via xm.save
            # (model.state_dict() under FSDPv2 returns consolidated params)
            lora_state = {
                k: v for k, v in model.state_dict().items()
                if "lora_A" in k or "lora_B" in k or "norm" in k
            }
            xm.save(lora_state, str(save_dir / "lora_adapter.pt"))
        else:
            # Full save (final checkpoint or non-LoRA mode)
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

            # Upload to GCS if configured, then delete local to save disk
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

            # Clean up old local checkpoints (keep only max_checkpoints + final)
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
    parser = argparse.ArgumentParser(description="Train GwenBitNet on TPU (SPMD + FSDPv2)")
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
