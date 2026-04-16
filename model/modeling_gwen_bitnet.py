"""GwenBitNet — Qwen3 architecture with BitNet b1.58 ternary weights."""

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


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_position_embeddings: int = 4096, theta: float = 1_000_000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: Tensor, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        freqs = torch.einsum("bi,j->bij", position_ids.float(), self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


def rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class GwenBitNetAttention(nn.Module):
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
        self.use_qk_norm = config.use_qk_norm

        use_rms = config.use_per_linear_rms_norm
        eps = config.rms_norm_eps
        self.q_proj = BitLinear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias, use_rms_norm=use_rms, rms_norm_eps=eps)
        self.k_proj = BitLinear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias, use_rms_norm=use_rms, rms_norm_eps=eps)
        self.v_proj = BitLinear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias, use_rms_norm=use_rms, rms_norm_eps=eps)
        self.o_proj = BitLinear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias, use_rms_norm=use_rms, rms_norm_eps=eps)

        # Q/K per-head norms (Qwen3 style)
        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=eps)
            self.k_norm = RMSNorm(self.head_dim, eps=eps)

        # attn_sub_norm only when NOT using per-linear RMSNorm (original GwenBitNet style)
        if not use_rms:
            self.attn_sub_norm = RMSNorm(self.num_heads * self.head_dim, eps=eps)
        else:
            self.attn_sub_norm = None

        self.rotary_emb = RotaryEmbedding(
            self.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            theta=config.rope_theta,
        )

        self._turboquant_cache: Optional[TurboQuantKVCache] = None
        self._kv_cache_bits = config.kv_cache_bits
        self._kv_cache_use_qjl = config.kv_cache_use_qjl
        self._kv_cache_keep_recent = config.kv_cache_keep_recent

    def enable_turboquant_cache(self):
        self._turboquant_cache = TurboQuantKVCache(
            head_dim=self.head_dim,
            bits=self._kv_cache_bits,
            use_qjl=self._kv_cache_use_qjl,
            keep_recent=self._kv_cache_keep_recent,
            seed=42 + self.layer_idx,
        )

    def disable_turboquant_cache(self):
        self._turboquant_cache = None

    def forward(
        self,
        hidden_states: Tensor,
        position_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        past_key_value: Optional[tuple[Tensor, Tensor]] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
    ) -> tuple[Tensor, Optional[tuple[Tensor, Tensor]], Optional[Tensor]]:
        bsz, seq_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Q/K per-head norms (applied before RoPE)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        cos, sin = self.rotary_emb(q, position_ids)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if self._turboquant_cache is not None and not self.training and use_cache:
            k, v = self._turboquant_cache.update(k, v)
            new_kv = None
        else:
            if past_key_value is not None:
                k = torch.cat([past_key_value[0], k], dim=2)
                v = torch.cat([past_key_value[1], v], dim=2)
            new_kv = (k, v) if use_cache else None

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        attn_weights = None
        if output_attentions:
            # Manual attention to capture weights for distillation
            scale = 1.0 / math.sqrt(self.head_dim)
            attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
            if attention_mask is not None:
                attn_weights = attn_weights + attention_mask
            elif seq_len > 1:
                causal_mask = torch.triu(
                    torch.full((seq_len, k.shape[-2]), float("-inf"), device=q.device, dtype=q.dtype),
                    diagonal=k.shape[-2] - seq_len + 1,
                )
                attn_weights = attn_weights + causal_mask
            attn_weights = F.softmax(attn_weights, dim=-1)
            dp = self.attention_dropout if self.training else 0.0
            if dp > 0:
                attn_weights = F.dropout(attn_weights, p=dp, training=self.training)
            attn_output = torch.matmul(attn_weights, v)
        else:
            attn_output = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attention_mask,
                dropout_p=self.attention_dropout if self.training else 0.0,
                is_causal=attention_mask is None and seq_len > 1,
            )

        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        if self.attn_sub_norm is not None:
            attn_output = self.attn_sub_norm(attn_output)
        attn_output = self.o_proj(attn_output)

        return attn_output, new_kv, attn_weights


class GwenBitNetMLP(nn.Module):
    def __init__(self, config: GwenBitNetConfig):
        super().__init__()
        use_rms = config.use_per_linear_rms_norm
        eps = config.rms_norm_eps
        self.gate_proj = BitLinear(config.hidden_size, config.intermediate_size, bias=False, use_rms_norm=use_rms, rms_norm_eps=eps)
        self.up_proj = BitLinear(config.hidden_size, config.intermediate_size, bias=False, use_rms_norm=use_rms, rms_norm_eps=eps)
        self.down_proj = BitLinear(config.intermediate_size, config.hidden_size, bias=False, use_rms_norm=use_rms, rms_norm_eps=eps)
        if config.hidden_act == "relu2":
            self.act_fn = lambda x: torch.relu(x) ** 2
        elif config.hidden_act == "silu":
            self.act_fn = nn.SiLU()
        else:
            self.act_fn = nn.SiLU()

        # ffn_sub_norm only when NOT using per-linear RMSNorm
        if not use_rms:
            self.ffn_sub_norm = RMSNorm(config.intermediate_size, eps=eps)
        else:
            self.ffn_sub_norm = None

    def forward(self, x: Tensor) -> Tensor:
        intermediate = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        if self.ffn_sub_norm is not None:
            intermediate = self.ffn_sub_norm(intermediate)
        return self.down_proj(intermediate)


class GwenBitNetDecoderLayer(nn.Module):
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
        output_attentions: bool = False,
    ) -> tuple[Tensor, Optional[tuple[Tensor, Tensor]], Optional[Tensor]]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, new_kv, attn_weights = self.self_attn(
            hidden_states, position_ids, attention_mask, past_key_value, use_cache,
            output_attentions=output_attentions,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, new_kv, attn_weights


class GwenBitNetModel(nn.Module):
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
        output_attentions: bool = False,
    ) -> tuple[Tensor, Optional[list[tuple[Tensor, Tensor]]], Optional[list[Tensor]]]:
        bsz, seq_len = input_ids.shape
        hidden_states = self.embed_tokens(input_ids)

        if position_ids is None:
            past_len = 0
            if past_key_values is not None:
                first_kv = past_key_values[0]
                if first_kv is not None:
                    past_len = first_kv[0].shape[2]
            position_ids = torch.arange(past_len, past_len + seq_len, device=input_ids.device)
            position_ids = position_ids.unsqueeze(0).expand(bsz, -1)

        new_key_values = [] if use_cache else None
        all_attentions = [] if output_attentions else None
        for i, layer in enumerate(self.layers):
            past_kv = past_key_values[i] if past_key_values else None
            hidden_states, new_kv, attn_weights = layer(
                hidden_states, position_ids, attention_mask, past_kv, use_cache,
                output_attentions=output_attentions,
            )
            if use_cache:
                new_key_values.append(new_kv)
            if output_attentions:
                all_attentions.append(attn_weights)

        hidden_states = self.norm(hidden_states)
        return hidden_states, new_key_values, all_attentions


class GwenBitNetForCausalLM(nn.Module):
    def __init__(self, config: GwenBitNetConfig):
        super().__init__()
        self.config = config
        self.model = GwenBitNetModel(config)

        if config.tie_word_embeddings:
            self.lm_head = None
        elif config.use_per_linear_rms_norm:
            self.lm_head = BitLinear(config.hidden_size, config.vocab_size, bias=False,
                                     use_rms_norm=True, rms_norm_eps=config.rms_norm_eps)
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        std = self.config.initializer_range
        if isinstance(module, BitLinear):
            # BitLinear uses its own Kaiming init — don't override
            pass
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def get_output_embeddings(self):
        return self.lm_head if self.lm_head is not None else self.model.embed_tokens

    def enable_turboquant_cache(self):
        for layer in self.model.layers:
            layer.self_attn.enable_turboquant_cache()

    def disable_turboquant_cache(self):
        for layer in self.model.layers:
            layer.self_attn.disable_turboquant_cache()

    def reset_turboquant_cache(self):
        for layer in self.model.layers:
            if layer.self_attn._turboquant_cache is not None:
                layer.self_attn._turboquant_cache.reset()

    def turboquant_memory_info(self) -> dict:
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
        output_attentions: bool = False,
    ) -> dict[str, Tensor]:
        hidden_states, new_key_values, all_attentions = self.model(
            input_ids, position_ids, attention_mask, past_key_values, use_cache,
            output_attentions=output_attentions,
        )

        if self.lm_head is not None:
            logits = self.lm_head(hidden_states)
        else:
            logits = F.linear(hidden_states, self.model.embed_tokens.weight)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous().float()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        output = {"logits": logits, "loss": loss}
        if use_cache:
            output["past_key_values"] = new_key_values
        if output_attentions:
            output["attentions"] = all_attentions
        return output

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        # Only count the ternary weight parameter, not rms_norm or bias inside BitLinear
        ternary = sum(
            m.weight.numel()
            for m in self.modules()
            if isinstance(m, BitLinear)
        )
        return {
            "total": total,
            "trainable": trainable,
            "ternary_params": ternary,
            "full_precision_params": total - ternary,
            "effective_bits": 1.58 * ternary + 16 * (total - ternary),
            "effective_size_mb": (1.58 * ternary + 16 * (total - ternary)) / 8 / 1024 / 1024,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        eos_token_id: Optional[int] = None,
    ) -> Tensor:
        if eos_token_id is None:
            eos_token_id = getattr(self.config, "eos_token_id", 151645)
        # Auto-reset TurboQuant cache at generation start
        self.reset_turboquant_cache()

        past_key_values = None
        bsz, prefix_len = input_ids.shape

        output_ids = torch.empty(
            bsz, prefix_len + max_new_tokens,
            dtype=input_ids.dtype, device=input_ids.device,
        )
        output_ids[:, :prefix_len] = input_ids
        generated_len = prefix_len

        for _ in range(max_new_tokens):
            if past_key_values is not None:
                curr_input = output_ids[:, generated_len - 1 : generated_len]
            else:
                curr_input = output_ids[:, :generated_len]

            curr_seq = curr_input.shape[1]
            pos_start = generated_len - curr_seq
            position_ids = torch.arange(
                pos_start, generated_len, device=input_ids.device,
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
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                mask = cumulative_probs - sorted_probs > top_p
                sorted_probs[mask] = 0.0
                sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
                next_token = sorted_indices.gather(-1, torch.multinomial(sorted_probs, 1))
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)

            output_ids[:, generated_len] = next_token.squeeze(-1)
            generated_len += 1

            if (next_token == eos_token_id).all():
                break

        return output_ids[:, :generated_len]
