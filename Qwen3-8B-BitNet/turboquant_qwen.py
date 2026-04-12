"""
TurboQuant KV Cache for Qwen3-8B-BitNet.

Implements a HuggingFace DynamicCache-compatible layer that compresses KV states
using the TurboQuant algorithm (Lloyd-Max quantization + optional QJL
residual correction). Works with model.generate() via past_key_values.

Usage:
    from turboquant_qwen import load_qwen_with_turboquant

    # Returns model, tokenizer, AND pre-configured cache
    model, tokenizer, cache = load_qwen_with_turboquant("./Qwen3-8B-BitNet")

    # Use the cache directly with generate()
    output = model.generate(input_ids, past_key_values=cache, max_new_tokens=100)

    # Or create cache manually with config-driven defaults
    from turboquant_qwen import TurboQuantDynamicCache
    cache = TurboQuantDynamicCache(config=model.config)  # auto-detects num_layers, head_dim
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

# Ensure project root is on path so `model.turboquant` is importable
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from model.turboquant import TurboQuantKVCache


class TurboQuantCacheLayer:
    """A single-layer KV cache that compresses old tokens via TurboQuant.

    Drop-in replacement for DynamicLayer. Keeps recent tokens in full
    precision and compresses older tokens using TurboQuantKVCache.
    """

    is_sliding = False
    is_compileable = False

    def __init__(self, head_dim: int, bits: int = 4, use_qjl: bool = False,
                 keep_recent: int = 64, seed: int = 42):
        self.is_initialized = False
        self.tq_cache = TurboQuantKVCache(
            head_dim=head_dim,
            bits=bits,
            use_qjl=use_qjl,
            keep_recent=keep_recent,
            seed=seed,
        )
        self._seq_len = 0
        self.dtype = None
        self.device = None

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: Optional[int] = None,
        cache_kwargs: Optional[dict] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update cache with new KV states.

        Signature matches transformers DynamicCache.update for compatibility.
        layer_idx and cache_kwargs are accepted but ignored (each layer has its own cache).
        """
        if not self.is_initialized:
            self.dtype = key_states.dtype
            self.device = key_states.device
            self.is_initialized = True

        self._seq_len += key_states.shape[-2]
        return self.tq_cache.update(key_states, value_states)

    def get_seq_length(self) -> int:
        return self._seq_len

    def get_max_cache_shape(self) -> int:
        return -1

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        kv_length = self.get_seq_length() + query_length
        return kv_length, 0

    def crop(self, max_length: int) -> None:
        pass

    def batch_repeat_interleave(self, repeats: int) -> None:
        pass

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        pass

    def reset(self) -> None:
        self.tq_cache.reset()
        self._seq_len = 0
        self.is_initialized = False

    def get_usable_length(self, layer_idx: int = 0) -> int:
        """Return usable length for attention (same as seq_len)."""
        return self.get_seq_length()

    def reorder_cache(self, beam_idx: torch.LongTensor, layer_idx: int = 0) -> None:
        """Reorder cache for beam search. Not implemented for TurboQuant."""
        pass

    def to_legacy_cache(self):
        """Convert to legacy tuple format. Not supported."""
        raise NotImplementedError("TurboQuant cache does not support legacy format")

    def from_legacy_cache(self, past_key_values=None):
        """Load from legacy tuple format. Not supported."""
        raise NotImplementedError("TurboQuant cache does not support legacy format")

    def __getitem__(self, layer_idx: int):
        """Allow cache[layer_idx] access."""
        if layer_idx < len(self.tq_cache._compressed_k):
            return (self.tq_cache._recent_k, self.tq_cache._recent_v)
        return (None, None)

    def __setitem__(self, layer_idx: int, value) -> None:
        """Allow cache[layer_idx] = value (no-op for TurboQuant)."""
        pass


class TurboQuantDynamicCache(DynamicCache):
    """DynamicCache that uses TurboQuant compression for KV states.

    Compatible with model.generate() — masks and position IDs are
    computed correctly because get_seq_length() reports the true
    total sequence length (compressed + recent).
    """

    def __init__(
        self,
        config=None,
        num_layers: Optional[int] = None,
        head_dim: Optional[int] = None,
        bits: int = 4,
        use_qjl: bool = False,
        keep_recent: int = 64,
    ):
        super().__init__(config=config)

        # Extract num_layers and head_dim from config if not provided
        if num_layers is None:
            if config is not None and hasattr(config, "num_hidden_layers"):
                num_layers = config.num_hidden_layers
            else:
                num_layers = 36
        if head_dim is None:
            if config is not None and hasattr(config, "head_dim"):
                head_dim = config.head_dim
            else:
                head_dim = 128

        self._tq_head_dim = head_dim
        self._tq_bits = bits
        self._tq_use_qjl = use_qjl
        self._tq_keep_recent = keep_recent

        # Replace the default layers with TurboQuant layers
        self.layers = []
        for i in range(num_layers):
            self.layers.append(TurboQuantCacheLayer(
                head_dim=head_dim,
                bits=bits,
                use_qjl=use_qjl,
                keep_recent=keep_recent,
                seed=42 + i,
            ))
        # Prevent DynamicCache from auto-creating DynamicLayer instances
        self.layer_class_to_replicate = None

    def memory_info(self) -> list[dict]:
        """Return per-layer memory compression info."""
        info = []
        for i, layer in enumerate(self.layers):
            if isinstance(layer, TurboQuantCacheLayer):
                info.append({"layer": i, **layer.tq_cache.memory_info()})
        return info


def load_qwen_with_turboquant(
    model_path: str,
    bits: int = 4,
    use_qjl: bool = False,
    keep_recent: int = 64,
):
    """Load Qwen3-8B-BitNet model, tokenizer, and TurboQuant cache.

    Returns (model, tokenizer, cache). The cache is pre-configured and ready
    to use with model.generate():

        model, tokenizer, cache = load_qwen_with_turboquant("./Qwen3-8B-BitNet")
        output = model.generate(input_ids, past_key_values=cache, max_new_tokens=100)
    """
    print(f"Loading {model_path}...")
    model = Qwen3ForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map="cpu",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    num_layers = len(model.model.layers)
    head_dim = model.config.head_dim
    print(f"Model loaded: {num_layers} layers, head_dim={head_dim}")

    # Auto-create TurboQuant cache configured for this model
    cache = TurboQuantDynamicCache(
        config=model.config,
        num_layers=num_layers,
        head_dim=head_dim,
        bits=bits,
        use_qjl=use_qjl,
        keep_recent=keep_recent,
    )
    print(f"TurboQuant cache initialized: {bits}-bit, use_qjl={use_qjl}, keep_recent={keep_recent}")
    return model, tokenizer, cache
