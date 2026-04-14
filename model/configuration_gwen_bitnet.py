"""GwenBitNet model configuration — Qwen3 layout with BitNet b1.58 quantization."""

try:
    from transformers.configuration_utils import PretrainedConfig
    _BASE_CLASS = PretrainedConfig
except ImportError:
    _BASE_CLASS = object


class GwenBitNetConfig(_BASE_CLASS):
    """
    Configuration for GwenBitNet: Qwen3 architecture + BitNet b1.58 ternary weights.

    Combines Qwen3's structure (GQA, SwiGLU, RoPE, thinking tokens) with
    BitNet b1.58's training methodology (ternary weights via STE, 8-bit
    activation quantization, sub-layer normalization).
    """

    model_type = "gwen_bitnet"

    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 1024,
        intermediate_size: int = 3072,
        num_hidden_layers: int = 28,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 8,
        head_dim: int = 64,
        hidden_act: str = "silu",
        max_position_embeddings: int = 4096,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 1_000_000.0,
        rope_scaling: dict | None = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        tie_word_embeddings: bool = True,
        use_cache: bool = True,
        initializer_range: float = 0.02,
        # BitNet-specific
        weight_quant_method: str = "absmean",
        weight_bits: float = 1.58,
        input_bits: int = 8,
        use_per_linear_rms_norm: bool = False,
        use_qk_norm: bool = False,
        # TurboQuant KV cache compression (inference-time)
        kv_cache_bits: int = 4,
        kv_cache_use_qjl: bool = False,
        kv_cache_keep_recent: int = 64,
        # Token IDs (Qwen3 defaults)
        bos_token_id: int = 151643,
        eos_token_id: int = 151645,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        # BitNet-specific
        self.weight_quant_method = weight_quant_method
        self.weight_bits = weight_bits
        self.input_bits = input_bits
        self.use_per_linear_rms_norm = use_per_linear_rms_norm
        self.use_qk_norm = use_qk_norm
        # TurboQuant KV cache
        self.kv_cache_bits = kv_cache_bits
        self.kv_cache_use_qjl = kv_cache_use_qjl
        self.kv_cache_keep_recent = kv_cache_keep_recent

        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.tie_word_embeddings = tie_word_embeddings
        self.use_cache = use_cache

        if _BASE_CLASS is not object:
            super().__init__(
                tie_word_embeddings=tie_word_embeddings,
                use_cache=use_cache,
                **kwargs,
            )
