"""
GwenBitNet — Qwen3 architecture with BitNet b1.58 ternary weights.

Key differences from vanilla Qwen3:
  1. All nn.Linear → BitLinear (ternary weights via STE, 8-bit activations)
  2. Sub-layer RMSNorm after attention output & FFN first stage (BitNet style)
  3. Embedding and LM head remain full-precision (standard practice)

Designed for training from scratch on Colab Pro+ (A100).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .bitlinear import BitLinear, RMSNorm
from .configuration_gwen_bitnet import GwenBitNetConfig
from .turboquant import TurboQuantKVCache


# ---------------------------------------------------------------------------
# Rotary Position Embedding (RoPE)
# ---------------------------------------------------------------------------

class RotaryEmbedding(nn.Module):
    """Rotary positional embedding (RoPE) with configurable theta."""

    def __init__(self, dim: int, max_position_embeddings: int = 4096, theta: float = 1_000_000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: Tensor, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        # x: [batch, seq_len, ...]  position_ids: [batch, seq_len]
        freqs = torch.einsum("bi,j->bij", position_ids.float(), self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(x.dtype)
        sin = emb.sin().to(x.dtype)
        return cos, sin


def rotate_half(x: Tensor) -> Tensor:
    """Rotate half the hidden dims of the input."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: Tensor, k: Tensor, cos: Tensor, sin: Tensor
) -> tuple[Tensor, Tensor]:
    """Apply rotary positional embedding to Q and K tensors.

    q/k shape: [batch, num_heads, seq_len, head_dim]
    cos/sin shape: [batch, seq_len, head_dim]
    """
    # [batch, seq_len, head_dim] → [batch, 1, seq_len, head_dim]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# ---------------------------------------------------------------------------
# Attention (Grouped Query Attention with BitLinear)
# ---------------------------------------------------------------------------

class GwenBitNetAttention(nn.Module):
    """Multi-head attention with GQA and BitLinear projections.

    Includes BitNet-style sub-layer norm (attn_sub_norm) after the
    attention output, before the output projection.
    """

    def __init__(self, config: GwenBitNetConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.attention_dropout = config.attention_dropout

        # BitLinear projections (ternary weights)
        self.q_proj = BitLinear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = BitLinear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = BitLinear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = BitLinear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)

        # BitNet sub-layer norm: applied after attention, before o_proj
        self.attn_sub_norm = RMSNorm(self.num_heads * self.head_dim, eps=config.rms_norm_eps)

        # RoPE
        self.rotary_emb = RotaryEmbedding(
            self.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            theta=config.rope_theta,
        )

        # TurboQuant KV cache (inference-only, created lazily)
        self._turboquant_cache: Optional[TurboQuantKVCache] = None
        self._kv_cache_bits = config.kv_cache_bits
        self._kv_cache_use_qjl = config.kv_cache_use_qjl
        self._kv_cache_keep_recent = config.kv_cache_keep_recent

    def enable_turboquant_cache(self):
        """Enable TurboQuant KV cache compression for inference."""
        self._turboquant_cache = TurboQuantKVCache(
            head_dim=self.head_dim,
            bits=self._kv_cache_bits,
            use_qjl=self._kv_cache_use_qjl,
            keep_recent=self._kv_cache_keep_recent,
            seed=42 + self.layer_idx,  # Different seed per layer
        )

    def disable_turboquant_cache(self):
        """Disable TurboQuant and revert to standard KV cache."""
        self._turboquant_cache = None

    def forward(
        self,
        hidden_states: Tensor,
        position_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        past_key_value: Optional[tuple[Tensor, Tensor]] = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, Optional[tuple[Tensor, Tensor]]]:
        bsz, seq_len, _ = hidden_states.shape

        # Project Q, K, V through BitLinear
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # Reshape: [batch, seq, num_heads, head_dim]
        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE
        cos, sin = self.rotary_emb(q, position_ids)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # KV cache — TurboQuant compressed or standard
        if self._turboquant_cache is not None and not self.training and use_cache:
            # TurboQuant: compress KV on-the-fly during inference
            k, v = self._turboquant_cache.update(k, v)
            new_kv = None  # TurboQuant manages its own state
        else:
            # Standard KV cache (training or when TurboQuant is disabled)
            if past_key_value is not None:
                k = torch.cat([past_key_value[0], k], dim=2)
                v = torch.cat([past_key_value[1], v], dim=2)
            new_kv = (k, v) if use_cache else None

        # Expand KV for GQA
        if self.num_kv_groups > 1:
            k = k.unsqueeze(2).expand(-1, -1, self.num_kv_groups, -1, -1)
            k = k.reshape(bsz, self.num_heads, -1, self.head_dim)
            v = v.unsqueeze(2).expand(-1, -1, self.num_kv_groups, -1, -1)
            v = v.reshape(bsz, self.num_heads, -1, self.head_dim)

        # Scaled dot-product attention (uses Flash Attention when available)
        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=attention_mask is None and seq_len > 1,
        )

        # Reshape back: [batch, seq, num_heads * head_dim]
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, seq_len, -1)

        # BitNet sub-layer norm before output projection
        attn_output = self.attn_sub_norm(attn_output)

        # Output projection (BitLinear)
        attn_output = self.o_proj(attn_output)

        return attn_output, new_kv


# ---------------------------------------------------------------------------
# Feed-Forward Network (SwiGLU with BitLinear)
# ---------------------------------------------------------------------------

class GwenBitNetMLP(nn.Module):
    """SwiGLU feed-forward network with BitLinear and sub-layer norm.

    Architecture:
        x → silu(gate_proj(x)) * up_proj(x)  →  ffn_sub_norm  →  down_proj
    """

    def __init__(self, config: GwenBitNetConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size

        # BitLinear projections
        self.gate_proj = BitLinear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = BitLinear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = BitLinear(self.intermediate_size, self.hidden_size, bias=False)

        # BitNet sub-layer norm: applied after gate*up, before down_proj
        self.ffn_sub_norm = RMSNorm(self.intermediate_size, eps=config.rms_norm_eps)

        self.act_fn = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        gate = self.act_fn(self.gate_proj(x))
        up = self.up_proj(x)
        intermediate = gate * up

        # BitNet sub-layer norm
        intermediate = self.ffn_sub_norm(intermediate)

        output = self.down_proj(intermediate)
        return output


# ---------------------------------------------------------------------------
# Transformer Decoder Layer
# ---------------------------------------------------------------------------

class GwenBitNetDecoderLayer(nn.Module):
    """Single transformer decoder layer: Attention + FFN with pre-norm."""

    def __init__(self, config: GwenBitNetConfig, layer_idx: int):
        super().__init__()
        self.self_attn = GwenBitNetAttention(config, layer_idx)
        self.mlp = GwenBitNetMLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: Tensor,
        position_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        past_key_value: Optional[tuple[Tensor, Tensor]] = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, Optional[tuple[Tensor, Tensor]]]:
        # Self-attention with pre-norm
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, new_kv = self.self_attn(
            hidden_states, position_ids, attention_mask, past_key_value, use_cache
        )
        hidden_states = residual + hidden_states

        # FFN with pre-norm
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, new_kv


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class GwenBitNetModel(nn.Module):
    """GwenBitNet transformer decoder (without LM head)."""

    def __init__(self, config: GwenBitNetConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [GwenBitNetDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: Tensor,
        position_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        past_key_values: Optional[list[tuple[Tensor, Tensor]]] = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, Optional[list[tuple[Tensor, Tensor]]]]:
        bsz, seq_len = input_ids.shape

        # Embeddings (full-precision)
        hidden_states = self.embed_tokens(input_ids)

        # Position IDs
        if position_ids is None:
            # Compute past sequence length from KV cache.
            # TurboQuant mode returns None per-layer (it manages its own state),
            # so we must guard against past_key_values = [None, None, ...].
            past_len = 0
            if past_key_values is not None:
                first_kv = past_key_values[0]
                if first_kv is not None:
                    past_len = first_kv[0].shape[2]
            position_ids = torch.arange(past_len, past_len + seq_len, device=input_ids.device)
            position_ids = position_ids.unsqueeze(0).expand(bsz, -1)

        # Causal mask for SDPA (None = let SDPA handle it with is_causal)
        # Only needed for padded batches or when past_key_values exist
        causal_mask = attention_mask

        # Decoder layers
        new_key_values = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            past_kv = past_key_values[i] if past_key_values else None
            hidden_states, new_kv = layer(
                hidden_states, position_ids, causal_mask, past_kv, use_cache
            )
            if use_cache:
                new_key_values.append(new_kv)

        hidden_states = self.norm(hidden_states)

        return hidden_states, new_key_values


class GwenBitNetForCausalLM(nn.Module):
    """GwenBitNet for causal language modeling (with LM head)."""

    def __init__(self, config: GwenBitNetConfig):
        super().__init__()
        self.config = config
        self.model = GwenBitNetModel(config)

        # LM head — full-precision (not quantized)
        if config.tie_word_embeddings:
            self.lm_head = None  # will use embed_tokens.weight
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        std = self.config.initializer_range
        if isinstance(module, BitLinear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def get_output_embeddings(self):
        return self.lm_head if self.lm_head is not None else self.model.embed_tokens

    def enable_turboquant_cache(self):
        """Enable TurboQuant KV cache compression on all attention layers."""
        for layer in self.model.layers:
            layer.self_attn.enable_turboquant_cache()

    def disable_turboquant_cache(self):
        """Disable TurboQuant and revert to standard KV cache."""
        for layer in self.model.layers:
            layer.self_attn.disable_turboquant_cache()

    def reset_turboquant_cache(self):
        """Reset TurboQuant cache state (call between generations)."""
        for layer in self.model.layers:
            if layer.self_attn._turboquant_cache is not None:
                layer.self_attn._turboquant_cache.reset()

    def turboquant_memory_info(self) -> dict:
        """Get memory usage info from TurboQuant caches across all layers."""
        infos = []
        for i, layer in enumerate(self.model.layers):
            cache = layer.self_attn._turboquant_cache
            if cache is not None:
                info = cache.memory_info()
                info["layer"] = i
                infos.append(info)
        if not infos:
            return {"enabled": False}
        total_full = sum(i["full_size_bits"] for i in infos)
        total_compressed = sum(i["compressed_size_bits"] for i in infos)
        return {
            "enabled": True,
            "num_layers": len(infos),
            "total_tokens": infos[0]["total_tokens"] if infos else 0,
            "full_size_mb": total_full / 8 / 1024 / 1024,
            "compressed_size_mb": total_compressed / 8 / 1024 / 1024,
            "compression_ratio": total_full / max(total_compressed, 1),
        }

    def forward(
        self,
        input_ids: Tensor,
        position_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
        past_key_values: Optional[list[tuple[Tensor, Tensor]]] = None,
        use_cache: bool = False,
    ) -> dict[str, Tensor]:
        hidden_states, new_key_values = self.model(
            input_ids, position_ids, attention_mask, past_key_values, use_cache
        )

        # LM head
        if self.lm_head is not None:
            logits = self.lm_head(hidden_states)
        else:
            logits = F.linear(hidden_states, self.model.embed_tokens.weight)

        logits = logits.float()  # always compute loss in float32

        loss = None
        if labels is not None:
            # Shift for next-token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        output = {"logits": logits, "loss": loss}
        if use_cache:
            output["past_key_values"] = new_key_values
        return output

    def count_parameters(self) -> dict[str, int]:
        """Count total, trainable, and BitLinear parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        bitlinear = sum(
            p.numel()
            for m in self.modules()
            if isinstance(m, BitLinear)
            for p in m.parameters()
        )
        return {
            "total": total,
            "trainable": trainable,
            "bitlinear_params": bitlinear,
            "full_precision_params": total - bitlinear,
            "effective_bits": 1.58 * bitlinear + 16 * (total - bitlinear),
            "effective_size_mb": (1.58 * bitlinear + 16 * (total - bitlinear)) / 8 / 1024 / 1024,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        eos_token_id: int = 151645,
    ) -> Tensor:
        """Simple autoregressive generation (greedy / sampling).

        Handles both standard KV cache and TurboQuant cache modes.
        In TurboQuant mode, past_key_values entries are None (each layer
        manages its own compressed cache), so position_ids are tracked
        explicitly via generated sequence length.
        """
        past_key_values = None
        generated = input_ids
        bsz = input_ids.shape[0]

        for _ in range(max_new_tokens):
            if past_key_values is not None:
                # Only feed the last token for cached generation
                curr_input = generated[:, -1:]
            else:
                curr_input = generated

            # Compute position_ids explicitly from generated length.
            # This is essential for TurboQuant mode where past_key_values
            # entries are None (cache is managed internally per-layer).
            seq_so_far = generated.shape[1]
            curr_seq = curr_input.shape[1]
            pos_start = seq_so_far - curr_seq
            position_ids = torch.arange(
                pos_start, seq_so_far, device=input_ids.device
            ).unsqueeze(0).expand(bsz, -1)

            output = self.forward(
                curr_input,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=True,
            )
            logits = output["logits"][:, -1, :]
            past_key_values = output["past_key_values"]

            if temperature > 0:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                # Top-p sampling
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                mask = cumulative_probs - sorted_probs > top_p
                sorted_probs[mask] = 0.0
                sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
                next_token = sorted_indices.gather(-1, torch.multinomial(sorted_probs, 1))
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)

            generated = torch.cat([generated, next_token], dim=-1)

            if (next_token == eos_token_id).all():
                break

        return generated
