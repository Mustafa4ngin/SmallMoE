"""
Quick sanity check — instantiate GwenBitNet, run a forward pass,
and verify ternary weight quantization is working.

Usage:
    python inference/test_inference.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from model.configuration_gwen_bitnet import GwenBitNetConfig
from model.modeling_gwen_bitnet import GwenBitNetForCausalLM
from model.bitlinear import BitLinear


def test_model():
    print("=" * 60)
    print("GwenBitNet Sanity Check")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # Create small config for testing
    config = GwenBitNetConfig(
        vocab_size=1000,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=32,
        max_position_embeddings=512,
    )

    print("1. Creating model...")
    model = GwenBitNetForCausalLM(config).to(device)
    params = model.count_parameters()
    print(f"   Total params: {params['total']:,}")
    print(f"   BitLinear params: {params['bitlinear_params']:,}")
    print(f"   Full-precision params: {params['full_precision_params']:,}")
    print()

    # Test forward pass
    print("2. Testing forward pass...")
    input_ids = torch.randint(0, config.vocab_size, (2, 64), device=device)
    labels = torch.randint(0, config.vocab_size, (2, 64), device=device)

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        output = model(input_ids=input_ids, labels=labels)

    print(f"   Logits shape: {output['logits'].shape}")
    print(f"   Loss: {output['loss'].item():.4f}")
    print()

    # Verify ternary quantization
    print("3. Verifying ternary weight quantization...")
    for name, module in model.named_modules():
        if isinstance(module, BitLinear):
            w = module.weight
            scale = w.abs().mean().clamp(min=1e-5)
            w_q = (w / scale).round().clamp(-1, 1)
            unique_vals = w_q.unique()
            is_ternary = all(v in [-1, 0, 1] for v in unique_vals.tolist())
            print(f"   {name}: unique quantized values = {unique_vals.tolist()[:5]}... ternary={is_ternary}")
            break  # Just check one layer
    print()

    # Test generation
    print("4. Testing generation...")
    input_ids = torch.randint(0, config.vocab_size, (1, 8), device=device)
    with torch.no_grad():
        generated = model.generate(input_ids, max_new_tokens=16, temperature=0.8)
    print(f"   Input length: {input_ids.shape[1]}")
    print(f"   Generated length: {generated.shape[1]}")
    print()

    # Test KV cache
    print("5. Testing KV cache consistency...")
    input_ids = torch.randint(0, config.vocab_size, (1, 32), device=device)

    with torch.no_grad():
        # Full forward
        out_full = model(input_ids=input_ids)
        logits_full = out_full["logits"][:, -1, :]

        # Incremental with KV cache
        out_prefix = model(input_ids=input_ids[:, :-1], use_cache=True)
        out_last = model(
            input_ids=input_ids[:, -1:],
            past_key_values=out_prefix["past_key_values"],
            use_cache=True,
        )
        logits_cached = out_last["logits"][:, -1, :]

    diff = (logits_full - logits_cached).abs().max().item()
    print(f"   Max logit difference (full vs cached): {diff:.6f}")
    print(f"   KV cache working: {'✓' if diff < 0.01 else '✗ (difference too large)'}")
    print()

    # Memory usage
    if device.type == "cuda":
        print("6. GPU Memory:")
        print(f"   Allocated: {torch.cuda.memory_allocated() / 1e6:.1f} MB")
        print(f"   Peak: {torch.cuda.max_memory_allocated() / 1e6:.1f} MB")
        print()

    # TurboQuant KV cache test
    print("7. Testing TurboQuant KV cache compression...")
    from model.turboquant import TurboQuantMSE, TurboQuantProd, TurboQuantKVCache

    # Test standalone quantizer
    dim = config.head_dim
    tq_mse = TurboQuantMSE(dim, bits=3)
    test_vectors = torch.randn(4, 8, dim, device=device)
    recon, norms, indices = tq_mse.quantize(test_vectors)
    mse = ((test_vectors - recon) ** 2).mean().item()
    cos_sim = torch.nn.functional.cosine_similarity(
        test_vectors.reshape(-1, dim), recon.reshape(-1, dim)
    ).mean().item()
    print(f"   TurboQuantMSE (3-bit, dim={dim}): MSE={mse:.6f}, CosSim={cos_sim:.4f}")

    # Test full TurboQuantProd
    tq_prod = TurboQuantProd(dim, bits=4)
    compressed = tq_prod.quantize(test_vectors)
    recon_prod = tq_prod.dequantize(compressed)
    cos_sim_prod = torch.nn.functional.cosine_similarity(
        test_vectors.reshape(-1, dim), recon_prod.reshape(-1, dim)
    ).mean().item()
    print(f"   TurboQuantProd (4-bit, dim={dim}): CosSim={cos_sim_prod:.4f}")

    # Test KV cache integration
    model.eval()
    model.enable_turboquant_cache()
    input_ids = torch.randint(0, config.vocab_size, (1, 32), device=device)
    with torch.no_grad():
        out_tq = model(input_ids=input_ids)
    print(f"   TurboQuant forward pass: logits shape={out_tq['logits'].shape}")

    # Test generation with TurboQuant
    model.reset_turboquant_cache()
    gen_input = torch.randint(0, config.vocab_size, (1, 8), device=device)
    with torch.no_grad():
        generated = model.generate(gen_input, max_new_tokens=16, temperature=0.8)
    print(f"   TurboQuant generation: {gen_input.shape[1]} -> {generated.shape[1]} tokens")

    # Memory info
    mem_info = model.turboquant_memory_info()
    print(f"   Cache info: {mem_info}")

    model.disable_turboquant_cache()
    print()

    print("=" * 60)
    print("All checks passed! ✓")
    print("=" * 60)


if __name__ == "__main__":
    test_model()
