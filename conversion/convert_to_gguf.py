"""
Convert trained GwenBitNet model to GGUF format for BitNet.cpp inference.

This script converts the PyTorch model weights (ternary) into the GGUF
format that BitNet.cpp understands, using the BitNet architecture type.

Usage:
    python conversion/convert_to_gguf.py \
        --model-dir checkpoints/final \
        --outtype tl1 \
        --output output/gwen-bitnet-0.6b.gguf

Prerequisites:
    pip install ~/BitNet/3rdparty/llama.cpp/gguf-py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# Add BitNet's gguf-py to path
BITNET_ROOT = Path.home() / "BitNet"
sys.path.insert(0, str(BITNET_ROOT / "3rdparty" / "llama.cpp" / "gguf-py"))
import gguf

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))
from model.configuration_gwen_bitnet import GwenBitNetConfig
from model.modeling_gwen_bitnet import GwenBitNetForCausalLM


# Tensor name mapping: PyTorch → GGUF (BitNet architecture)
TENSOR_MAP = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.norm.weight": "output_norm.weight",
    # Per-layer mappings (use .format(i=layer_idx))
    "model.layers.{i}.input_layernorm.weight": "blk.{i}.attn_norm.weight",
    "model.layers.{i}.post_attention_layernorm.weight": "blk.{i}.ffn_norm.weight",
    "model.layers.{i}.self_attn.q_proj.weight": "blk.{i}.attn_q.weight",
    "model.layers.{i}.self_attn.k_proj.weight": "blk.{i}.attn_k.weight",
    "model.layers.{i}.self_attn.v_proj.weight": "blk.{i}.attn_v.weight",
    "model.layers.{i}.self_attn.o_proj.weight": "blk.{i}.attn_output.weight",
    "model.layers.{i}.self_attn.attn_sub_norm.weight": "blk.{i}.attn_sub_norm.weight",
    "model.layers.{i}.mlp.gate_proj.weight": "blk.{i}.ffn_gate.weight",
    "model.layers.{i}.mlp.up_proj.weight": "blk.{i}.ffn_up.weight",
    "model.layers.{i}.mlp.down_proj.weight": "blk.{i}.ffn_down.weight",
    "model.layers.{i}.mlp.ffn_sub_norm.weight": "blk.{i}.ffn_sub_norm.weight",
}


def map_tensor_name(pytorch_name: str, num_layers: int) -> str | None:
    """Map PyTorch tensor name to GGUF tensor name."""
    # Direct mappings (non-layer)
    if pytorch_name in TENSOR_MAP:
        return TENSOR_MAP[pytorch_name]

    # Layer-specific mappings
    for i in range(num_layers):
        for pt_pattern, gguf_pattern in TENSOR_MAP.items():
            if "{i}" in pt_pattern:
                pt_name = pt_pattern.format(i=i)
                if pytorch_name == pt_name:
                    return gguf_pattern.format(i=i)

    return None


def weight_quant_to_ternary(weight: torch.Tensor) -> tuple[np.ndarray, float]:
    """Quantize weight to ternary {-1, 0, +1} and return with scale."""
    scale = weight.abs().mean().clamp(min=1e-5).item()
    w_q = (weight / scale).round().clamp(-1, 1)
    return w_q.numpy().astype(np.float16), scale


def convert(args):
    model_dir = Path(args.model_dir)

    # Load config
    config_path = model_dir / "config.json"
    if not config_path.exists():
        print(f"Error: config.json not found in {model_dir}")
        sys.exit(1)

    with open(config_path) as f:
        config_dict = json.load(f)

    config = GwenBitNetConfig(**{k: v for k, v in config_dict.items() if not k.startswith("_")})

    print(f"Model: GwenBitNet")
    print(f"  Hidden: {config.hidden_size}, Layers: {config.num_hidden_layers}")
    print(f"  Heads: {config.num_attention_heads}, KV Heads: {config.num_key_value_heads}")
    print()

    # Load model weights
    model_path = model_dir / "model.pt"
    checkpoint_path = model_dir / "checkpoint.pt"

    if model_path.exists():
        state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    elif checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state_dict = checkpoint["model_state_dict"]
    else:
        print(f"Error: No model weights found in {model_dir}")
        sys.exit(1)

    # Output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = model_dir / f"ggml-model-{args.outtype}.gguf"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Create GGUF writer
    writer = gguf.GGUFWriter(str(output_path), "bitnet")

    # Write model parameters
    writer.add_name("GwenBitNet")
    writer.add_context_length(config.max_position_embeddings)
    writer.add_embedding_length(config.hidden_size)
    writer.add_feed_forward_length(config.intermediate_size)
    writer.add_block_count(config.num_hidden_layers)
    writer.add_head_count(config.num_attention_heads)
    writer.add_head_count_kv(config.num_key_value_heads)
    writer.add_layer_norm_rms_eps(config.rms_norm_eps)
    writer.add_rope_freq_base(config.rope_theta)
    writer.add_vocab_size(config.vocab_size)
    writer.add_file_type(gguf.GGMLQuantizationType.F16)

    # Write tokenizer info (load from saved tokenizer)
    tokenizer_path = model_dir / "tokenizer.json"
    if tokenizer_path.exists():
        print("Loading tokenizer...")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        # Basic vocab writing
        tokens = []
        scores = []
        token_types = []
        for i in range(config.vocab_size):
            token = tokenizer.convert_ids_to_tokens(i)
            if token is None:
                token = f"[UNK_{i}]"
            tokens.append(token.encode("utf-8", errors="replace"))
            scores.append(0.0)
            token_types.append(1)  # NORMAL

        writer.add_token_list(tokens)
        writer.add_token_scores(scores)
        writer.add_token_types(token_types)

    # Write tensors
    print(f"\nConverting {len(state_dict)} tensors...")
    converted = 0
    skipped = 0

    for name, tensor in state_dict.items():
        gguf_name = map_tensor_name(name, config.num_hidden_layers)

        if gguf_name is None:
            # Handle LM head / tied embeddings
            if name == "lm_head.weight":
                gguf_name = "output.weight"
            else:
                print(f"  SKIP: {name}")
                skipped += 1
                continue

        tensor = tensor.float()
        data = tensor.numpy()

        # Determine quantization type
        is_weight_2d = len(data.shape) >= 2 and not gguf_name.endswith("_norm.weight")
        is_embedding = "embd" in gguf_name

        if is_weight_2d and not is_embedding:
            # Quantize to ternary, store as f16
            scale = np.abs(data).mean()
            if scale > 1e-5:
                data = np.round(np.clip(data / scale, -1, 1)) * scale
            data = data.astype(np.float16)
            dtype = gguf.GGMLQuantizationType.F16
        elif is_embedding:
            # Embeddings stay f32
            data = data.astype(np.float32)
            dtype = gguf.GGMLQuantizationType.F32
        else:
            # Norms and 1D tensors stay f32
            data = data.astype(np.float32)
            dtype = gguf.GGMLQuantizationType.F32

        shape_str = "x".join(str(s) for s in reversed(data.shape))
        print(f"  {gguf_name:50s} {shape_str:>20s} {dtype.name}")

        writer.add_tensor(gguf_name, data, raw_dtype=dtype)
        converted += 1

    print(f"\nConverted: {converted}, Skipped: {skipped}")
    print(f"Writing GGUF to {output_path}...")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    file_size = output_path.stat().st_size / 1e6
    print(f"Done! Output: {output_path} ({file_size:.1f} MB)")
    print(f"\nTo run inference with BitNet.cpp:")
    print(f"  python ~/BitNet/run_inference.py -m {output_path} -p 'Hello' -cnv")


def main():
    parser = argparse.ArgumentParser(description="Convert GwenBitNet to GGUF")
    parser.add_argument("--model-dir", type=str, required=True, help="Directory with model.pt and config.json")
    parser.add_argument("--output", type=str, default=None, help="Output GGUF path")
    parser.add_argument("--outtype", type=str, default="f16", choices=["f16", "f32", "tl1", "tl2"],
                        help="Output quantization type")
    args = parser.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
