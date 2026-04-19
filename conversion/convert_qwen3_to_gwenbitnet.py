"""
Convert Qwen3 (fp16) to GwenBitNet (STE-ready fp32 weights).

Takes a standard Qwen3 model (e.g. Qwen/Qwen3-1.7B) and maps its weights
to GwenBitNet format. Per-linear RMSNorm weights are initialized to ones
(since Qwen3 doesn't have them). After loading, the model can be fine-tuned
with STE to learn ternary weights.

Usage:
    python conversion/convert_qwen3_to_gwenbitnet.py \
        --input Qwen3-1.7B \
        --output checkpoints/1.7b_init/model.pt \
        --config configs/gwen_bitnet_1.7b_config.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).parent.parent))


# Qwen3 layer name -> GwenBitNet layer name
QWEN3_TO_GWENBITNET = {
    # Embeddings
    "model.embed_tokens.weight": "model.embed_tokens.weight",
    "model.norm.weight": "model.norm.weight",
    "lm_head.weight": "lm_head.weight",
}

# Per-layer mappings (applied for each layer index)
LAYER_MAP = {
    "input_layernorm.weight": "input_layernorm.weight",
    "post_attention_layernorm.weight": "post_attention_layernorm.weight",
    # Attention projections
    "self_attn.q_proj.weight": "self_attn.q_proj.weight",
    "self_attn.k_proj.weight": "self_attn.k_proj.weight",
    "self_attn.v_proj.weight": "self_attn.v_proj.weight",
    "self_attn.o_proj.weight": "self_attn.o_proj.weight",
    # Q/K norms (Qwen3 has these)
    "self_attn.q_norm.weight": "self_attn.q_norm.weight",
    "self_attn.k_norm.weight": "self_attn.k_norm.weight",
    # MLP
    "mlp.gate_proj.weight": "mlp.gate_proj.weight",
    "mlp.up_proj.weight": "mlp.up_proj.weight",
    "mlp.down_proj.weight": "mlp.down_proj.weight",
}

# BitLinear projections that need per-linear RMSNorm (not in Qwen3)
PROJECTIONS_NEEDING_RMS = [
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
]


def load_safetensors(input_path: Path) -> dict[str, torch.Tensor]:
    """Load all tensors from safetensors file(s)."""
    state = {}
    # Support both *.safetensors and model.safetensors-*-of-*.safetensors patterns
    safetensor_files = sorted(list(input_path.glob("*.safetensors")) + list(input_path.glob("model.safetensors-*-of-*.safetensors")))
    # Deduplicate
    safetensor_files = sorted(set(safetensor_files), key=lambda p: p.name)
    if not safetensor_files:
        raise FileNotFoundError(f"No .safetensors files in {input_path}")

    for sf_path in safetensor_files:
        print(f"  Loading {sf_path.name}...")
        with safe_open(str(sf_path), framework="pt") as sf:
            for key in sf.keys():
                state[key] = sf.get_tensor(key)
    return state


def convert(args):
    input_path = Path(args.input)
    print(f"Loading Qwen3 model from {input_path}...")
    qwen_state = load_safetensors(input_path)
    print(f"  {len(qwen_state)} tensors loaded")

    # Load config to get model dimensions
    config_path = Path(args.config)
    with open(config_path) as f:
        config = json.load(f)

    use_per_linear_rms = config.get("use_per_linear_rms_norm", False)
    use_qk_norm = config.get("use_qk_norm", False)
    num_layers = config["num_hidden_layers"]
    rms_norm_eps = config.get("rms_norm_eps", 1e-6)

    gwenbitnet_state = {}
    mapped = 0
    initialized = 0

    # Map global tensors (handle both 'model.*' and 'model.language_model.*' prefixes)
    for qwen_key, gwen_key in QWEN3_TO_GWENBITNET.items():
        # Try exact match first
        if qwen_key in qwen_state:
            gwenbitnet_state[gwen_key] = qwen_state[qwen_key].float()
            mapped += 1
            print(f"  MAP {qwen_key} -> {gwen_key}")
        # Try with 'model.language_model.' prefix (Qwen3.5 multimodal)
        elif qwen_key.startswith("model."):
            alt_key = qwen_key.replace("model.", "model.language_model.", 1)
            if alt_key in qwen_state:
                gwenbitnet_state[gwen_key] = qwen_state[alt_key].float()
                mapped += 1
                print(f"  MAP {alt_key} -> {gwen_key}")

    # Map per-layer tensors (handle both 'model.layers.*' and 'model.language_model.layers.*' prefixes)
    for layer_idx in range(num_layers):
        qwen_prefix = f"model.layers.{layer_idx}."
        gwen_prefix = f"model.layers.{layer_idx}."

        for qwen_suffix, gwen_suffix in LAYER_MAP.items():
            qwen_key = qwen_prefix + qwen_suffix
            gwen_key = gwen_prefix + gwen_suffix

            # Try exact match first
            if qwen_key in qwen_state:
                gwenbitnet_state[gwen_key] = qwen_state[qwen_key].float()
                mapped += 1
            # Try with 'model.language_model.' prefix (Qwen3.5 multimodal)
            else:
                alt_key = qwen_key.replace("model.layers.", "model.language_model.layers.", 1)
                if alt_key in qwen_state:
                    gwenbitnet_state[gwen_key] = qwen_state[alt_key].float()
                    mapped += 1

        # Initialize per-linear RMSNorm weights (ones) for BitLinear projections
        if use_per_linear_rms:
            for proj in PROJECTIONS_NEEDING_RMS:
                rms_key = gwen_prefix + proj + ".rms_norm.weight"
                # Get input dimension from the projection weight (try both prefixes)
                proj_weight_key = qwen_prefix + proj + ".weight"
                alt_proj_weight_key = qwen_prefix.replace("model.layers.", "model.language_model.layers.", 1) + proj + ".weight"
                if proj_weight_key in qwen_state:
                    in_features = qwen_state[proj_weight_key].shape[1]
                    gwenbitnet_state[rms_key] = torch.ones(in_features)
                    initialized += 1
                elif alt_proj_weight_key in qwen_state:
                    in_features = qwen_state[alt_proj_weight_key].shape[1]
                    gwenbitnet_state[rms_key] = torch.ones(in_features)
                    initialized += 1

    # Handle lm_head for tied embeddings
    if config.get("tie_word_embeddings", False) and "lm_head.weight" not in gwenbitnet_state:
        print("  Tied embeddings: lm_head shares embed_tokens weight")
    elif "lm_head.weight" not in gwenbitnet_state and "model.embed_tokens.weight" in gwenbitnet_state:
        gwenbitnet_state["lm_head.weight"] = gwenbitnet_state["model.embed_tokens.weight"].clone()
        print("  Copied embed_tokens -> lm_head (not in source)")

    # Handle lm_head per-linear RMSNorm if needed
    if use_per_linear_rms and not config.get("tie_word_embeddings", False):
        lm_rms_key = "lm_head.rms_norm.weight"
        if lm_rms_key not in gwenbitnet_state:
            hidden_size = config["hidden_size"]
            gwenbitnet_state[lm_rms_key] = torch.ones(hidden_size)
            initialized += 1

    print(f"\nMapped: {mapped}, Initialized (RMSNorm): {initialized}")
    print(f"Total tensors: {len(gwenbitnet_state)}")

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving to {output_path}...")
    torch.save(gwenbitnet_state, output_path)

    # Copy config
    import shutil
    config_dest = output_path.parent / "config.json"
    shutil.copy(args.config, config_dest)
    print(f"Config copied to {config_dest}")

    size_gb = output_path.stat().st_size / 1e9
    print(f"Done! {output_path} ({size_gb:.1f} GB)")


def main():
    parser = argparse.ArgumentParser(description="Convert Qwen3 to GwenBitNet")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to Qwen3 model directory (with .safetensors)")
    parser.add_argument("--output", type=str, required=True,
                        help="Output model.pt path")
    parser.add_argument("--config", type=str, required=True,
                        help="GwenBitNet config JSON")
    args = parser.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
