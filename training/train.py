"""
GwenBitNet training script — designed for Colab Pro+ (A100 80GB).

Usage:
    python training/train.py --config configs/gwen_bitnet_config.json

Features:
    - Mixed precision (bf16 activations, fp32 master weights)
    - Gradient checkpointing for memory efficiency
    - Cosine LR schedule with warmup
    - WandB logging
    - Streaming dataset (no full download needed)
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
from torch.utils.data import DataLoader, IterableDataset
from torch.cuda.amp import GradScaler

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.configuration_gwen_bitnet import GwenBitNetConfig
from model.modeling_gwen_bitnet import GwenBitNetForCausalLM


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class StreamingTextDataset(IterableDataset):
    """Streaming dataset from HuggingFace datasets (no full download).

    Uses FineWeb-Edu or similar high-quality web text.
    """

    def __init__(self, tokenizer, seq_len: int = 2048, dataset_name: str = "HuggingFaceFW/fineweb-edu",
                 dataset_config: str = "sample-10BT", split: str = "train"):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.split = split

    def __iter__(self):
        from datasets import load_dataset

        dataset = load_dataset(
            self.dataset_name,
            self.dataset_config,
            split=self.split,
            streaming=True,
            trust_remote_code=True,
        )

        buffer = []
        for example in dataset:
            text = example.get("text", "")
            if not text:
                continue
            tokens = self.tokenizer.encode(text, add_special_tokens=False)
            buffer.extend(tokens)

            while len(buffer) >= self.seq_len + 1:
                chunk = buffer[: self.seq_len + 1]
                buffer = buffer[self.seq_len:]
                input_ids = torch.tensor(chunk[:-1], dtype=torch.long)
                labels = torch.tensor(chunk[1:], dtype=torch.long)
                yield {"input_ids": input_ids, "labels": labels}


# ---------------------------------------------------------------------------
# Learning rate schedule
# ---------------------------------------------------------------------------

def get_cosine_schedule_with_warmup(optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1):
    """Cosine decay LR schedule with linear warmup."""

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Load config
    with open(args.config) as f:
        config_dict = json.load(f)
    config = GwenBitNetConfig(**{k: v for k, v in config_dict.items() if not k.startswith("_")})

    # Override with CLI args
    if args.max_seq_len:
        config.max_position_embeddings = args.max_seq_len

    print(f"\n{'='*60}")
    print(f"GwenBitNet Training")
    print(f"{'='*60}")
    print(f"Hidden size: {config.hidden_size}")
    print(f"Layers: {config.num_hidden_layers}")
    print(f"Heads: {config.num_attention_heads} (KV: {config.num_key_value_heads})")
    print(f"FFN size: {config.intermediate_size}")
    print(f"Vocab: {config.vocab_size}")
    print(f"Max seq len: {config.max_position_embeddings}")
    print(f"{'='*60}\n")

    # Tokenizer (Qwen3)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_name,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Model
    model = GwenBitNetForCausalLM(config)
    params = model.count_parameters()
    print(f"Total parameters: {params['total']:,}")
    print(f"BitLinear parameters: {params['bitlinear_params']:,}")
    print(f"Full-precision parameters: {params['full_precision_params']:,}")
    print(f"Effective model size: {params['effective_size_mb']:.1f} MB")
    print()

    model = model.to(device)

    # Enable gradient checkpointing for memory efficiency
    if args.gradient_checkpointing:
        for layer in model.model.layers:
            layer.self_attn = torch.utils.checkpoint.checkpoint_wrapper(
                layer.self_attn, preserve_rng_state=True
            ) if hasattr(torch.utils.checkpoint, 'checkpoint_wrapper') else layer.self_attn

    # Dataset
    dataset = StreamingTextDataset(
        tokenizer=tokenizer,
        seq_len=args.max_seq_len or config.max_position_embeddings,
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Optimizer — AdamW with BitNet-recommended settings
    # BitNet paper uses larger LR since ternary weights converge faster
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
        eps=1e-8,
    )

    # LR schedule
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        warmup_steps=args.warmup_steps,
        total_steps=args.max_steps,
        min_lr_ratio=0.1,
    )

    # WandB
    if args.wandb:
        import wandb
        wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            config={**config_dict, **vars(args)},
        )

    # Training
    model.train()
    global_step = 0
    total_loss = 0.0
    log_interval_loss = 0.0
    start_time = time.time()
    tokens_processed = 0

    print(f"Starting training for {args.max_steps} steps...")
    print(f"Batch size: {args.batch_size}, Grad accum: {args.gradient_accumulation_steps}")
    print(f"Effective batch size: {args.batch_size * args.gradient_accumulation_steps}")
    print(f"Learning rate: {args.learning_rate}")
    print()

    optimizer.zero_grad()

    for batch_idx, batch in enumerate(dataloader):
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        # Forward pass with bf16
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.bf16):
            output = model(input_ids=input_ids, labels=labels)
            loss = output["loss"] / args.gradient_accumulation_steps

        # Backward
        loss.backward()

        total_loss += loss.item()
        log_interval_loss += loss.item()
        tokens_processed += input_ids.numel()

        # Gradient accumulation step
        if (batch_idx + 1) % args.gradient_accumulation_steps == 0:
            # Gradient clipping
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

            # Logging
            if global_step % args.log_interval == 0:
                elapsed = time.time() - start_time
                tokens_per_sec = tokens_processed / elapsed
                avg_loss = log_interval_loss / args.log_interval
                lr = scheduler.get_last_lr()[0]

                print(
                    f"Step {global_step:>6d}/{args.max_steps} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"LR: {lr:.2e} | "
                    f"Tokens/s: {tokens_per_sec:.0f} | "
                    f"GPU mem: {torch.cuda.max_memory_allocated()/1e9:.1f}GB"
                )

                if args.wandb:
                    wandb.log({
                        "loss": avg_loss,
                        "learning_rate": lr,
                        "tokens_per_second": tokens_per_sec,
                        "gpu_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
                        "global_step": global_step,
                    })

                log_interval_loss = 0.0

            # Save checkpoint
            if global_step % args.save_interval == 0:
                save_dir = Path(args.output_dir) / f"checkpoint-{global_step}"
                save_dir.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "global_step": global_step,
                    "config": config_dict,
                }, save_dir / "checkpoint.pt")
                # Also save config for HF compatibility
                with open(save_dir / "config.json", "w") as f:
                    json.dump(config_dict, f, indent=2)
                print(f"  → Checkpoint saved: {save_dir}")

            if global_step >= args.max_steps:
                break

    # Final save
    save_dir = Path(args.output_dir) / "final"
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_dir / "model.pt")
    with open(save_dir / "config.json", "w") as f:
        json.dump(config_dict, f, indent=2)
    tokenizer.save_pretrained(save_dir)
    print(f"\nTraining complete! Final model saved to {save_dir}")

    if args.wandb:
        wandb.finish()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train GwenBitNet from scratch")

    # Model
    parser.add_argument("--config", type=str, required=True, help="Path to model config JSON")
    parser.add_argument("--tokenizer-name", type=str, default="Qwen/Qwen3-0.6B",
                        help="HuggingFace tokenizer to use")

    # Data
    parser.add_argument("--dataset-name", type=str, default="HuggingFaceFW/fineweb-edu",
                        help="HuggingFace dataset name")
    parser.add_argument("--dataset-config", type=str, default="sample-10BT",
                        help="Dataset config/subset")
    parser.add_argument("--max-seq-len", type=int, default=2048,
                        help="Maximum sequence length")

    # Training
    parser.add_argument("--batch-size", type=int, default=4, help="Micro batch size")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8,
                        help="Gradient accumulation steps")
    parser.add_argument("--max-steps", type=int, default=100_000, help="Total training steps")
    parser.add_argument("--learning-rate", type=float, default=1e-3,
                        help="Peak learning rate (BitNet uses higher LR)")
    parser.add_argument("--beta1", type=float, default=0.9, help="Adam beta1")
    parser.add_argument("--beta2", type=float, default=0.95, help="Adam beta2")
    parser.add_argument("--weight-decay", type=float, default=0.1, help="Weight decay")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping")
    parser.add_argument("--warmup-steps", type=int, default=2000, help="LR warmup steps")
    parser.add_argument("--bf16", action="store_true", default=True, help="Use bf16 mixed precision")
    parser.add_argument("--gradient-checkpointing", action="store_true", default=False,
                        help="Enable gradient checkpointing")

    # Logging & saving
    parser.add_argument("--output-dir", type=str, default="checkpoints", help="Output directory")
    parser.add_argument("--log-interval", type=int, default=10, help="Log every N steps")
    parser.add_argument("--save-interval", type=int, default=5000, help="Save every N steps")
    parser.add_argument("--wandb", action="store_true", default=False, help="Enable WandB logging")
    parser.add_argument("--wandb-project", type=str, default="gwen-bitnet", help="WandB project")
    parser.add_argument("--run-name", type=str, default=None, help="WandB run name")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
