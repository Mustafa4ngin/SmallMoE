"""
GwenBitNet multi-stage training script.

Stage 1 -- Pretraining:
    Multilingual text + code, next-token prediction, high LR.
    python training/train.py --training-config configs/pretrain_config.json

Stage 2 -- Distillation (BitDistill):
    Knowledge distillation from Qwen3-4B (fp16 teacher) to GwenBitNet-4B (ternary student).
    python training/train.py --training-config configs/distill_pretrain_config.json  # warm-up
    python training/train.py --training-config configs/distill_config.json           # KD

Stage 3 -- SFT (Supervised Fine-Tuning):
    Tool-calling + instruction following, Qwen3 ChatML format, low LR.
    python training/train.py --training-config configs/sft_config.json

Features:
    - Multi-dataset weighted mixing (20+ languages, 10+ SFT sources)
    - Knowledge distillation with logit KD + optional attention KD
    - Mixed precision (bf16 activations, fp32 master weights)
    - Gradient checkpointing for memory efficiency
    - Cosine LR schedule with warmup
    - WandB logging
    - Streaming datasets (no full download needed)
    - Resume from checkpoint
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
from torch.utils.data import DataLoader

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.configuration_gwen_bitnet import GwenBitNetConfig
from model.modeling_gwen_bitnet import GwenBitNetForCausalLM
from training.data import PretrainDataset, SFTDataset, StreamingTextDataset


# ---------------------------------------------------------------------------
# Learning rate schedule
# ---------------------------------------------------------------------------

def get_cosine_schedule_with_warmup(
    optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1
):
    """Cosine decay LR schedule with linear warmup."""

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Training loop (unified for both stages)
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ---- Load training config ----
    with open(args.training_config) as f:
        train_cfg = json.load(f)

    stage = train_cfg.get("stage", "pretrain")

    # ---- Load model config ----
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
    use_bf16 = train_cfg.get("bf16", True)
    use_grad_ckpt = train_cfg.get("gradient_checkpointing", False)
    output_dir = train_cfg.get("output_dir", "checkpoints")
    log_interval = train_cfg.get("log_interval", 10)
    save_interval = train_cfg.get("save_interval", 5000)
    num_workers = train_cfg.get("num_workers", 2)
    wandb_project = train_cfg.get("wandb_project", "gwen-bitnet")
    run_name = train_cfg.get("run_name", f"gwenbitnet-{stage}")
    resume_from = train_cfg.get("resume_from", None)

    tokenizer_name = train_cfg.get("tokenizer_name", "Qwen/Qwen3-4B")

    print(f"\n{'='*60}")
    print(f"GwenBitNet Training — Stage: {stage.upper()}")
    print(f"{'='*60}")
    print(f"Model config: {model_config_path}")
    print(f"Hidden size:  {config.hidden_size}")
    print(f"Layers:       {config.num_hidden_layers}")
    print(f"Heads:        {config.num_attention_heads} (KV: {config.num_key_value_heads})")
    print(f"Head dim:     {config.head_dim}")
    print(f"FFN size:     {config.intermediate_size}")
    print(f"Vocab:        {config.vocab_size}")
    print(f"Seq len:      {seq_len}")
    if resume_from:
        print(f"Resume from:  {resume_from}")
    print(f"{'='*60}\n")

    # ---- Tokenizer ----
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- Model ----
    model = GwenBitNetForCausalLM(config)
    params = model.count_parameters()
    print(f"Total parameters:       {params['total']:,}")
    print(f"BitLinear parameters:   {params['bitlinear_params']:,}")
    print(f"Full-precision params:  {params['full_precision_params']:,}")
    print(f"Effective model size:   {params['effective_size_mb']:.1f} MB")
    print()

    # Load pretrained weights for SFT stage
    if resume_from:
        resume_path = Path(resume_from)
        model_pt = resume_path / "model.pt"
        ckpt_pt = resume_path / "checkpoint.pt"

        if model_pt.exists():
            print(f"Loading pretrained weights from {model_pt}...")
            state_dict = torch.load(model_pt, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict, strict=False)
        elif ckpt_pt.exists():
            print(f"Loading checkpoint from {ckpt_pt}...")
            ckpt = torch.load(ckpt_pt, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
        else:
            print(f"WARNING: No weights found at {resume_from}, training from scratch")

    model = model.to(device)

    # ---- Gradient checkpointing ----
    if use_grad_ckpt:
        model.gradient_checkpointing = True

        def make_ckpt_forward(module, orig_fn):
            """Create a gradient-checkpointed forward for a decoder layer.

            Each closure captures its own `module` and `orig_fn` to avoid
            Python late-binding issues with loop variables.
            """
            def ckpt_forward(*fwd_args, **fwd_kwargs):
                if module.training:
                    return torch.utils.checkpoint.checkpoint(
                        orig_fn, *fwd_args, use_reentrant=False, **fwd_kwargs
                    )
                return orig_fn(*fwd_args, **fwd_kwargs)
            return ckpt_forward

        for layer in model.model.layers:
            layer.forward = make_ckpt_forward(layer, layer.forward)

    # ---- Distillation setup (if stage == "distill") ----
    distill_trainer = None
    if stage == "distill":
        from training.distill import DistillationTrainer

        teacher_model_name = train_cfg.get("teacher_model", "Qwen/Qwen3-4B")
        temperature = train_cfg.get("temperature", 5.0)
        lambda_ld = train_cfg.get("lambda_ld", 1.0)
        gamma_ad = train_cfg.get("gamma_ad", 0.0)
        distill_attention = train_cfg.get("distill_attention", False)

        distill_trainer = DistillationTrainer(
            student=model,
            teacher_name=teacher_model_name,
            temperature=temperature,
            lambda_ld=lambda_ld,
            gamma_ad=gamma_ad,
            distill_attention=distill_attention,
            device=str(device),
        )
        distill_trainer.load_teacher()

        mem = distill_trainer.memory_estimate()
        print(f"\nDistillation memory estimate:")
        print(f"  Student:   {mem['student_gb']:.1f} GB (fp32 master weights)")
        print(f"  Teacher:   {mem['teacher_gb']:.1f} GB (bf16 frozen)")
        print(f"  Optimizer: {mem['optimizer_gb']:.1f} GB (AdamW states)")
        print(f"  Total:     {mem['total_estimate_gb']:.1f} GB")

    # ---- Dataset ----
    print(f"\nLoading {stage} datasets...")

    if stage in ("pretrain", "distill"):
        # Both pretrain and distill use the same pretraining data pipeline
        dataset = PretrainDataset(
            tokenizer=tokenizer,
            seq_len=seq_len,
            seed=42,
        )
    elif stage == "sft":
        dataset = SFTDataset(
            tokenizer=tokenizer,
            max_len=seq_len,
            seed=42,
        )
    else:
        # Fallback: single dataset (backward compat)
        dataset = StreamingTextDataset(
            tokenizer=tokenizer,
            seq_len=seq_len,
            dataset_name=train_cfg.get("dataset_name", "HuggingFaceFW/fineweb-edu"),
            dataset_config=train_cfg.get("dataset_config", "sample-10BT"),
        )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
    )

    # ---- Optimizer ----
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(beta1, beta2),
        weight_decay=weight_decay,
        eps=1e-8,
    )

    # ---- LR schedule ----
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=max_steps,
        min_lr_ratio=min_lr_ratio,
    )

    # ---- Resume optimizer state (if continuing same stage) ----
    start_step = 0
    tokens_processed = 0

    if args.resume_checkpoint:
        ckpt_path = Path(args.resume_checkpoint) / "checkpoint.pt"
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_step = ckpt.get("global_step", 0)
            tokens_processed = ckpt.get("tokens_processed", 0)
            print(f"Resumed from step {start_step}")
            model = model.to(device)

    # ---- WandB ----
    if args.wandb:
        import wandb

        wandb.init(
            project=wandb_project,
            name=run_name,
            config={**config_dict, **train_cfg},
        )

    # ---- Training loop ----
    model.train()
    global_step = start_step
    log_interval_loss = 0.0
    start_time = time.time()

    effective_batch = batch_size * grad_accum
    tokens_per_step = effective_batch * seq_len

    print(f"\nStarting {stage} training for {max_steps} steps...")
    print(f"Micro batch: {batch_size}, Grad accum: {grad_accum}")
    print(f"Effective batch: {effective_batch}")
    print(f"Tokens/step: {tokens_per_step:,}")
    print(f"Total tokens: ~{max_steps * tokens_per_step / 1e9:.1f}B")
    print(f"Learning rate: {lr}")
    print()

    optimizer.zero_grad()

    for batch_idx, batch in enumerate(dataloader):
        # Skip batches if resuming
        if batch_idx < start_step * grad_accum:
            continue

        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        # Forward pass with bf16
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16
        ):
            output = model(input_ids=input_ids, labels=labels)

            if distill_trainer is not None:
                # Distillation mode: compute KD loss from teacher
                loss_dict = distill_trainer.compute_loss(
                    input_ids=input_ids,
                    labels=labels,
                    student_output=output,
                )
                loss = loss_dict["loss"] / grad_accum
            else:
                # Standard mode: CE loss only
                loss = output["loss"] / grad_accum

        # Backward
        loss.backward()

        # Track unscaled loss
        if distill_trainer is not None:
            unscaled_loss = loss_dict["loss"].item()
        else:
            unscaled_loss = output["loss"].item()
        log_interval_loss += unscaled_loss
        tokens_processed += input_ids.numel()

        # Gradient accumulation step
        if (batch_idx + 1) % grad_accum == 0:
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_grad_norm
                )

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

            # Logging
            if global_step % log_interval == 0:
                elapsed = time.time() - start_time
                tokens_per_sec = tokens_processed / elapsed
                num_micro_batches = log_interval * grad_accum
                avg_loss = log_interval_loss / num_micro_batches
                current_lr = scheduler.get_last_lr()[0]

                gpu_mem = (
                    torch.cuda.max_memory_allocated() / 1e9
                    if torch.cuda.is_available()
                    else 0
                )

                log_line = (
                    f"[{stage.upper()}] "
                    f"Step {global_step:>6d}/{max_steps} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"LR: {current_lr:.2e} | "
                    f"Tok/s: {tokens_per_sec:,.0f} | "
                    f"GPU: {gpu_mem:.1f}GB | "
                    f"Tokens: {tokens_processed/1e9:.2f}B"
                )
                # Add distillation sub-losses if available
                if distill_trainer is not None:
                    try:
                        log_line += (
                            f" | CE: {loss_dict['ce_loss'].item():.4f}"
                            f" | LD: {loss_dict['ld_loss'].item():.4f}"
                        )
                    except Exception:
                        pass
                print(log_line)

                wandb_metrics = {
                    "loss": avg_loss,
                    "learning_rate": current_lr,
                    "tokens_per_second": tokens_per_sec,
                    "gpu_memory_gb": gpu_mem,
                    "global_step": global_step,
                    "tokens_processed": tokens_processed,
                    "stage": stage,
                }
                if distill_trainer is not None:
                    try:
                        wandb_metrics["ce_loss"] = loss_dict["ce_loss"].item()
                        wandb_metrics["ld_loss"] = loss_dict["ld_loss"].item()
                        wandb_metrics["ad_loss"] = loss_dict["ad_loss"].item()
                    except Exception:
                        pass

                if args.wandb:
                    import wandb

                    wandb.log(wandb_metrics)

                log_interval_loss = 0.0

            # Save checkpoint
            if global_step % save_interval == 0:
                save_dir = Path(output_dir) / f"checkpoint-{global_step}"
                save_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "global_step": global_step,
                        "tokens_processed": tokens_processed,
                        "config": config_dict,
                        "train_config": train_cfg,
                        "stage": stage,
                    },
                    save_dir / "checkpoint.pt",
                )
                with open(save_dir / "config.json", "w") as f:
                    json.dump(config_dict, f, indent=2)
                tokenizer.save_pretrained(save_dir)
                print(f"  Checkpoint saved: {save_dir}")

            if global_step >= max_steps:
                break

    # ---- Final save ----
    save_dir = Path(output_dir) / "final"
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_dir / "model.pt")
    with open(save_dir / "config.json", "w") as f:
        json.dump(config_dict, f, indent=2)
    tokenizer.save_pretrained(save_dir)

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Training complete! Stage: {stage}")
    print(f"  Steps: {global_step:,}")
    print(f"  Tokens: {tokens_processed/1e9:.2f}B")
    print(f"  Time: {total_time/3600:.1f} hours")
    print(f"  Model saved: {save_dir}")
    print(f"{'='*60}")

    if stage == "pretrain":
        print(f"\nNext step: Run distillation or SFT")
        print(f"  python training/train.py --training-config configs/distill_config.json")
        print(f"  python training/train.py --training-config configs/sft_config.json")
    elif stage == "distill":
        print(f"\nNext step: Run SFT")
        print(f"  python training/train.py --training-config configs/sft_config.json")

    if args.wandb:
        import wandb

        wandb.finish()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train GwenBitNet (3-stage: pretrain + distill + SFT)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Stage 1: Pretraining (multilingual text + code)
  python training/train.py --training-config configs/pretrain_config.json

  # Stage 2a: Distillation pre-training (warm up ternary weights)
  python training/train.py --training-config configs/distill_pretrain_config.json

  # Stage 2b: Knowledge distillation (Qwen3-4B teacher -> GwenBitNet student)
  python training/train.py --training-config configs/distill_config.json --wandb

  # Stage 3: SFT (tool-calling + instruction following)
  python training/train.py --training-config configs/sft_config.json

  # Resume from checkpoint
  python training/train.py --training-config configs/distill_config.json \\
      --resume-checkpoint checkpoints/distill/checkpoint-10000
        """,
    )

    # New: training config (replaces individual args)
    parser.add_argument(
        "--training-config",
        type=str,
        default=None,
        help="Path to training config JSON (pretrain_config.json or sft_config.json)",
    )

    # Legacy: direct model config (backward compat)
    parser.add_argument(
        "--config",
        type=str,
        default="configs/gwen_bitnet_4b_config.json",
        help="Path to model config JSON (legacy mode)",
    )

    # Resume
    parser.add_argument(
        "--resume-checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint directory to resume training from",
    )

    # WandB
    parser.add_argument(
        "--wandb",
        action="store_true",
        default=False,
        help="Enable WandB logging",
    )

    args = parser.parse_args()

    # If no training config, create a default one from legacy args
    if args.training_config is None:
        # Legacy mode: create a minimal training config
        args.training_config = _create_legacy_config(args.config)

    train(args)


def _create_legacy_config(model_config: str) -> str:
    """Create a temporary training config for legacy CLI usage."""
    import tempfile

    legacy_cfg = {
        "model_config": model_config,
        "tokenizer_name": "Qwen/Qwen3-4B",
        "stage": "pretrain",
        "seq_len": 2048,
        "batch_size": 4,
        "gradient_accumulation_steps": 8,
        "max_steps": 100000,
        "learning_rate": 1e-3,
        "warmup_steps": 2000,
        "bf16": True,
        "output_dir": "checkpoints",
        "log_interval": 10,
        "save_interval": 5000,
    }

    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, prefix="gwenbitnet_train_"
    )
    json.dump(legacy_cfg, tmp, indent=2)
    tmp.close()
    return tmp.name


if __name__ == "__main__":
    main()
