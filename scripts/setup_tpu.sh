#!/bin/bash
# GwenBitNet TPU Setup Script
# Run this on your TPU VM after creation.
#
# Usage:
#   1. Create TPU VM:
#      gcloud compute tpus tpu-vm create gwenbitnet \
#        --zone=us-central2-b --accelerator-type=v4-32 \
#        --version=tpu-ubuntu2204-base --project=qwen2bitnet
#
#   2. SSH into TPU VM:
#      gcloud compute tpus tpu-vm ssh gwenbitnet --zone=us-central2-b
#
#   3. Run this script:
#      bash scripts/setup_tpu.sh

set -e

echo "=========================================="
echo "GwenBitNet TPU Setup"
echo "=========================================="

# 1. Install PyTorch + XLA for TPU
echo "[1/5] Installing PyTorch/XLA..."
pip install torch torch_xla[tpu] \
    -f https://storage.googleapis.com/libtpu-releases/index.html

# 2. Install project dependencies
echo "[2/5] Installing project dependencies..."
pip install transformers datasets tokenizers accelerate \
    safetensors sentencepiece wandb huggingface-hub numpy tqdm

# 3. Clone repo
echo "[3/5] Cloning repository..."
if [ ! -d "$HOME/gwentobitnet" ]; then
    git clone https://github.com/Mustafa4ngin/Qwen2Bitnet.git ~/gwentobitnet
fi
cd ~/gwentobitnet

# 4. Login to HuggingFace (for gated datasets)
echo "[4/5] HuggingFace login..."
echo "Run: huggingface-cli login"

# 5. Login to WandB (for monitoring)
echo "[5/5] WandB login..."
echo "Run: wandb login"

echo ""
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
echo ""
echo "To start training:"
echo "  cd ~/gwentobitnet"
echo ""
echo "  # Stage 1: Pretrain (in tmux)"
echo "  tmux new -s train"
echo "  PJRT_DEVICE=TPU python training/train_tpu.py \\"
echo "      --training-config configs/pretrain_config.json --wandb"
echo ""
echo "  # For multi-host pod (v4-32):"
echo "  gcloud compute tpus tpu-vm ssh gwenbitnet --worker=all --zone=us-central2-b \\"
echo "      --command='cd ~/gwentobitnet && PJRT_DEVICE=TPU python training/train_tpu.py \\"
echo "      --training-config configs/pretrain_config.json --wandb'"
echo ""
echo "  # Detach tmux: Ctrl+B, then D"
echo "  # Reattach: tmux attach -t train"
echo "=========================================="
