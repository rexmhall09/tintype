"""Tintype model configuration (Hugging Face PretrainedConfig compatible)."""

from __future__ import annotations

from transformers import PretrainedConfig


BOS_TOKEN_ID = 50281
EOS_TOKEN_ID = 50282
PAD_TOKEN_ID = 50283
MASK_TOKEN_ID = 50284


class TintypeConfig(PretrainedConfig):
    """Configuration for Tintype: a 149M-parameter native bidirectional masked diffusion Transformer
    with alternating global/local RoPE attention, bias-free LayerNorm, and GeGLU MLPs.
    """

    model_type = "tintype"

    def __init__(
        self,
        vocab_size: int = 50368,
        d_model: int = 768,
        n_layers: int = 22,
        n_heads: int = 12,
        d_ff: int = 1152,
        max_seq_len: int = 256,
        global_rope_theta: float = 160000.0,
        local_rope_theta: float = 10000.0,
        local_attention: int = 128,
        global_attn_every_n_layers: int = 3,
        norm_eps: float = 1e-5,
        pad_token_id: int = PAD_TOKEN_ID,
        bos_token_id: int = BOS_TOKEN_ID,
        eos_token_id: int = EOS_TOKEN_ID,
        mask_token_id: int = MASK_TOKEN_ID,
        valid_vocab_start: int = 2,
        valid_vocab_end: int = 50254,
        tie_word_embeddings: bool = True,
        **kwargs,
    ) -> None:
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.global_rope_theta = global_rope_theta
        self.local_rope_theta = local_rope_theta
        self.local_attention = local_attention
        self.global_attn_every_n_layers = global_attn_every_n_layers
        self.norm_eps = norm_eps
        self.mask_token_id = mask_token_id
        self.valid_vocab_start = valid_vocab_start
        self.valid_vocab_end = valid_vocab_end
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.auto_map = {
            "AutoConfig": "configuration_tintype.TintypeConfig",
            "AutoModel": "modeling_tintype.TintypeModel",
            "AutoModelForMaskedLM": "modeling_tintype.TintypeModel",
        }

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads
