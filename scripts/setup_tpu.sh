#!/bin/bash
# GwenBitNet TPU Setup & Launch Script
#
# Supports two modes:
#   1. setup  — Install dependencies on all TPU VM workers
#   2. train  — Launch SPMD training on all workers simultaneously
#
# TPU VM Info:
#   Project:  qwen2bitnet
#   TPU name: gwenbitnet
#   Zone:     us-central2-b
#   Type:     v4-32 (4 hosts × 8 chips = 32 chips)
#   User:     m_engin2172
#
# Usage:
#   # From your local machine (not the TPU VM):
#
#   # Step 1: Setup all workers
#   gcloud compute tpus tpu-vm ssh gwenbitnet --worker=all \
#       --zone=us-central2-b --project=qwen2bitnet \
#       --command="cd ~/gwentobitnet && bash scripts/setup_tpu.sh setup"
#
#   # Step 2: Launch training on all workers
#   gcloud compute tpus tpu-vm ssh gwenbitnet --worker=all \
#       --zone=us-central2-b --project=qwen2bitnet \
#       --command="cd ~/gwentobitnet && bash scripts/setup_tpu.sh train"
#
#   # Or directly run the train command:
#   gcloud compute tpus tpu-vm ssh gwenbitnet --worker=all \
#       --zone=us-central2-b --project=qwen2bitnet \
#       --command="cd ~/gwentobitnet && PJRT_DEVICE=TPU python training/train_tpu.py \
#       --training-config configs/pretrain_config.json --wandb"

set -e

PROJECT="qwen2bitnet"
TPU_NAME="gwenbitnet"
ZONE="us-central2-b"
REPO_DIR="$HOME/gwentobitnet"
TOKENIZER_LOCAL="$HOME/tokenizer_local"
TRAIN_CONFIG="configs/pretrain_config.json"

MODE="${1:-help}"

case "$MODE" in

# ============================================================
# SETUP — Install everything on the current worker
# ============================================================
setup)
    echo "=========================================="
    echo "GwenBitNet TPU Setup — $(hostname)"
    echo "=========================================="

    # 1. Install PyTorch + XLA for TPU
    echo "[1/5] Installing PyTorch/XLA..."
    pip install --upgrade pip
    pip install torch~=2.5.0 torch_xla[tpu]~=2.5.0 \
        -f https://storage.googleapis.com/libtpu-releases/index.html

    # 2. Install project dependencies
    echo "[2/5] Installing project dependencies..."
    pip install transformers>=4.51.0 datasets>=2.14.0 tokenizers>=0.15.0 \
        accelerate>=0.25.0 safetensors>=0.4.0 sentencepiece>=0.1.99 \
        wandb>=0.16.0 huggingface-hub>=0.20.0 numpy>=1.24.0 tqdm>=4.65.0

    # 3. Clone/update repo
    echo "[3/5] Setting up repository..."
    if [ ! -d "$REPO_DIR" ]; then
        git clone -b tpu-training https://github.com/Mustafa4ngin/Qwen2Bitnet.git "$REPO_DIR"
    else
        cd "$REPO_DIR"
        git pull origin tpu-training 2>/dev/null || true
    fi

    # 4. Cache tokenizer locally (avoids HF download during training)
    echo "[4/5] Caching tokenizer locally..."
    if [ ! -d "$TOKENIZER_LOCAL" ]; then
        python -c "
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B', trust_remote_code=True)
tok.save_pretrained('$TOKENIZER_LOCAL')
print('Tokenizer saved to $TOKENIZER_LOCAL')
"
    else
        echo "  Tokenizer already cached at $TOKENIZER_LOCAL"
    fi

    # 5. Verify TPU
    echo "[5/5] Verifying TPU..."
    python -c "
import torch_xla.runtime as xr
import torch_xla.core.xla_model as xm
print(f'  TPU device: {xm.xla_device()}')
print(f'  Global devices: {xr.global_runtime_device_count()}')
print(f'  Local devices: {xr.local_device_count()}')
print('  ✓ TPU verified')
"

    echo ""
    echo "=========================================="
    echo "Setup complete on $(hostname)!"
    echo "=========================================="
    echo ""
    echo "Next steps:"
    echo "  1. Login to HuggingFace: huggingface-cli login"
    echo "  2. Login to WandB:       wandb login"
    echo "  3. Launch training:      bash scripts/setup_tpu.sh train"
    ;;

# ============================================================
# TRAIN — Launch SPMD training (run on all workers via --worker=all)
# ============================================================
train)
    echo "=========================================="
    echo "GwenBitNet Training — $(hostname)"
    echo "=========================================="

    cd "$REPO_DIR"

    # Set environment for SPMD multi-host
    export PJRT_DEVICE=TPU

    # Launch training
    python training/train_tpu.py \
        --training-config "$TRAIN_CONFIG" \
        --wandb \
        2>&1 | tee "/tmp/gwenbitnet_train_$(hostname).log"
    ;;

# ============================================================
# TRAIN-TMUX — Launch in tmux session (for SSH into single worker)
# ============================================================
train-tmux)
    echo "Launching training in tmux session 'train'..."
    cd "$REPO_DIR"

    tmux new-session -d -s train \
        "PJRT_DEVICE=TPU python training/train_tpu.py \
         --training-config $TRAIN_CONFIG --wandb \
         2>&1 | tee /tmp/gwenbitnet_train.log"

    echo "Training started in tmux session 'train'"
    echo "  Attach: tmux attach -t train"
    echo "  Detach: Ctrl+B, then D"
    echo "  Logs:   tail -f /tmp/gwenbitnet_train.log"
    ;;

# ============================================================
# RESUME — Resume from checkpoint
# ============================================================
resume)
    CKPT_DIR="${2:-checkpoints/pretrain/checkpoint-latest}"
    echo "Resuming from: $CKPT_DIR"
    cd "$REPO_DIR"

    export PJRT_DEVICE=TPU

    python training/train_tpu.py \
        --training-config "$TRAIN_CONFIG" \
        --resume-checkpoint "$CKPT_DIR" \
        --wandb \
        2>&1 | tee "/tmp/gwenbitnet_resume_$(hostname).log"
    ;;

# ============================================================
# STATUS — Check training status
# ============================================================
status)
    echo "=== TPU Status ==="
    python -c "
import torch_xla.runtime as xr
import torch_xla.core.xla_model as xm
print(f'Device: {xm.xla_device()}')
print(f'Global devices: {xr.global_runtime_device_count()}')
print(f'Ordinal: {xr.global_ordinal()}')
" 2>/dev/null || echo "  TPU not available"

    echo ""
    echo "=== Training Processes ==="
    ps aux | grep "train_tpu.py" | grep -v grep || echo "  No training processes"

    echo ""
    echo "=== Latest Checkpoints ==="
    ls -lt "$REPO_DIR/checkpoints/pretrain/" 2>/dev/null | head -5 || echo "  No checkpoints"

    echo ""
    echo "=== Disk Usage ==="
    df -h /home 2>/dev/null | tail -1

    echo ""
    echo "=== Last 5 Log Lines ==="
    tail -5 /tmp/gwenbitnet_train*.log 2>/dev/null || echo "  No log files"
    ;;

# ============================================================
# HELP
# ============================================================
*)
    echo "GwenBitNet TPU Script"
    echo ""
    echo "Usage: bash scripts/setup_tpu.sh <command>"
    echo ""
    echo "Commands:"
    echo "  setup       Install dependencies on current worker"
    echo "  train       Start SPMD training (run via --worker=all)"
    echo "  train-tmux  Start training in a tmux session"
    echo "  resume      Resume from checkpoint"
    echo "  status      Check training status"
    echo ""
    echo "Multi-host launch (from local machine):"
    echo "  gcloud compute tpus tpu-vm ssh $TPU_NAME --worker=all \\"
    echo "      --zone=$ZONE --project=$PROJECT \\"
    echo "      --command='cd ~/gwentobitnet && bash scripts/setup_tpu.sh train'"
    ;;

esac
