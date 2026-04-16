"""
Convert microsoft/bitnet-b1.58-2B-4T weights to GwenBitNet format.

Usage (after downloading model.safetensors from HF):
    python conversion/convert_microsoft_bitnet_2b_to_gwen.py \
        --input /path/to/microsoft_bitnet/model.safetensors \
        --output checkpoints/bitnet2b/model.pt \
        --config configs/bitnet_2b_config.json

Note: Microsoft model uses custom BitNetForCausalLM; this script maps
common keys. For full fidelity, use their modeling + extract .weight from BitLinear.
Ternary weights are expected to be in .weight (fp32 {-1,0,1}*scale or raw).
"""

import argparse
import json
import torch
from safetensors import safe_open
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="configs/bitnet_2b_config.json")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    print(f"Target config: {cfg['num_hidden_layers']} layers, hidden={cfg['hidden_size']}")

    # Load source (may be large, use mmap if possible)
    print(f"Loading {args.input} ...")
    state = {}
    with safe_open(args.input, framework="pt", device="cpu") as f:
        for key in f.keys():
            state[key] = f.get_tensor(key)

    print(f"Source keys: {len(state)}")

    # Simple key mapping (common HF transformer -> Gwen)
    # Microsoft uses e.g. "model.layers.0.self_attn.q_proj.weight"
    # Our Gwen uses same for most.
    # If their BitLinear stores "weight" as ternary, copy directly.
    new_state = {}
    for k, v in state.items():
        # Map common prefixes
        new_k = k
        if "model." in k and not k.startswith("model."):
            pass
        # TODO: handle if packed or has scale separate
        # For now, assume .weight is ready for BitLinear.weight
        new_state[new_k] = v

    # Add missing norms if needed, or let strict=False
    print(f"Mapped {len(new_state)} tensors")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(new_state, args.output)
    print(f"Saved to {args.output}")
    print("Load with: model.load_state_dict(torch.load(...), strict=False)")

if __name__ == "__main__":
    main()
