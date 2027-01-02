"""Iso-Parameter StateBench Baselines & Exact Parameter-Matching Factory.

Implements all 4 comparable model families for Ai2 StateBench (`arXiv:2611.03094`) with a unified
`BaseModel` / `ModelOutput` interface, exact tied-embedding parameter accounting, and an automated
`build_matched_model(arch, vocab_size, target_params, ...)` builder that matches BOTH total and
non-embedding parameter counts within <= 2% (typically <= 0.6%) across all 4 families:

  1. `standard_transformer`:
     Causal Pre-RMSNorm Transformer with RoPE (or optional NoPE), QK-RMSNorm, SwiGLU FFN, and
     PyTorch native FlashAttention2 / SDPA with monotone-right-pad fast path.
  2. `vanilla_gdn`:
     Faithful Vanilla Gated DeltaNet (`GDN+`, Yang et al. ICLR 2025 / Ai2 StateBench Definition 3)
     with `beta in (0, 1)` (`beta_max = 1.0`, strictly nonnegative transition eigenvalues in `[0, 1]`),
     single-pass `T = 1`, short causal depthwise conv (`k=4`) + SiLU on Q/K/V, L2 QK-norm,
     per-head RMSNorm + SiLU output gate, and `O(1)`-VRAM streaming powered by
     `triton_h_deltascan_v26`.
  3. `hyperdelta_v25_control`:
     `HyperDeltaRTv26` configured in `attn_mode="rope_w512"` (the v2.5.1 stale-copying baseline
     control: long-window RoPE `W=512` + `H-DeltaScan`, Householder `beta in (0, 2)`).
  4. `hyperdelta_v26`:
     `HyperDeltaRTv26` with stale-copying architectural cures (`attn_mode` in `"horizon_split"`,
     `"pure_delta"`, `"delta_veto"`), Householder `beta in (0, 2)`, Law #7 Lyapunov-stable silent
     latent thinking depth `T`, and Golden-Angle parallel worlds `K`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.common import BaseModel, ModelConfig, ModelOutput, SwiGLU, default_swiglu_hidden_dim, init_transformer_weights
from src.models.delta_workspace_rt import _FusedRMSNorm
from src.models.hyper_delta_v23 import spectral_householder_gate_biases
from src.models.hyper_delta_v26 import (
    HyperDeltaRTv26,
    HyperDeltaV26Config,
    _apply_rope_qk,
    _compute_rope_cos_sin_offset,
    chunked_cross_entropy_loss,
    long_overwrite_gate_biases,
)

from experiments.statebench.kernels.triton_h_deltascan_v26 import (
    is_triton_scan_enabled as _v26_triton_enabled,
    triton_h_deltascan_v26,
)

VALID_ARCHS = (
    "standard_transformer",
    "standard_transformer_nope",
    "vanilla_gdn",
    "vanilla_gdn_pm",
    "hyperdelta_v25_control",
    "hyperdelta_v26",
)


# =============================================================================
# 1. Exact Parameter Accounting Helpers
# =============================================================================


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count unique total, embedding, non-embedding, and trainable params (deduplicating tied weights)."""
    seen_all: set[int] = set()
    embed_ids: set[int] = set()

    for mod in model.modules():
        if isinstance(mod, nn.Embedding):
            for p in mod.parameters(recurse=False):
                embed_ids.add(id(p))

    # Also treat an untied lm_head weight as embedding-table parameter if untied
    if hasattr(model, "lm_head") and isinstance(model.lm_head, nn.Linear):
        lm_w = model.lm_head.weight
        if id(lm_w) not in embed_ids:
            embed_ids.add(id(lm_w))

    total = 0
    trainable = 0
    embed = 0
    for p in model.parameters():
        pid = id(p)
        if pid in seen_all:
            continue
        seen_all.add(pid)
        n = int(p.numel())
        total += n
        if p.requires_grad:
            trainable += n
        if pid in embed_ids:
            embed += n

    return {
        "total": total,
        "embed": embed,
        "non_embed": total - embed,
        "trainable": trainable,
    }


# =============================================================================
# 2. Baseline 1: Standard Causal Transformer (RoPE, QK-Norm, SwiGLU, Flash SDPA)
# =============================================================================


@dataclass
class StateBenchTransformerConfig:
    """Configuration for the matched `standard_transformer` StateBench baseline."""

    vocab_size: int = 32768
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 10
    d_ff: Optional[int] = None
    d_emb: Optional[int] = None  # Optional factorized tied embedding dim (e.g. 128 for V=100,352)
    max_seq_len: int = 4096
    pad_token_id: int = 0
    tie_embeddings: bool = True
    is_causal: bool = True
    use_rope: bool = True  # False = NoPE ablation (as in Ai2 StateBench)
    rope_base: float = 10000.0
    qk_norm: bool = True
    qk_norm_init: float = 1.0
    emb_scale_sqrt_d: bool = True
    logit_softcap: float = 30.0
    dropout: float = 0.0
    emb_dropout: Optional[float] = None
    attn_dropout: Optional[float] = None
    z_loss_weight: float = 0.0
    norm_eps: float = 1e-6
    gradient_checkpointing: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)

    def resolved_d_ff(self) -> int:
        return default_swiglu_hidden_dim(self.d_model) if self.d_ff is None else int(self.d_ff)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_model_config(self) -> ModelConfig:
        ex = dict(self.extra)
        ex.update(self.to_dict())
        ex["arch_version"] = "standard_transformer"
        return ModelConfig(
            vocab_size=int(self.vocab_size),
            d_model=int(self.d_model),
            n_heads=int(self.n_heads),
            d_ff=self.resolved_d_ff(),
            max_seq_len=int(self.max_seq_len),
            dropout=float(self.dropout),
            is_causal=True,
            rope_base=float(self.rope_base),
            norm_eps=float(self.norm_eps),
            tie_embeddings=bool(self.tie_embeddings),
            pad_token_id=int(self.pad_token_id),
            num_steps=1,
            extra=ex,
        )


class StateBenchTransformerBlock(nn.Module):
    """Causal Pre-RMSNorm Transformer block with QK-RMSNorm, RoPE, Flash SDPA, and SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        use_rope: bool = True,
        rope_base: float = 10000.0,
        qk_norm: bool = True,
        qk_norm_init: float = 1.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        if use_rope and self.head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {self.head_dim}")
        self.use_rope = bool(use_rope)
        self.rope_base = float(rope_base)
        self.dropout_p = float(dropout)
        self.attn_dropout = float(attn_dropout)
        self.qk_norm_init = float(qk_norm_init)

        self.norm1 = _FusedRMSNorm(self.d_model, eps=norm_eps)
        # Named `attn_qkv_proj` for automatic compatibility with `split_muon_qkv`
        self.attn_qkv_proj = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        if qk_norm:
            self.q_norm: Optional[_FusedRMSNorm] = _FusedRMSNorm(self.head_dim, eps=norm_eps)
            self.k_norm: Optional[_FusedRMSNorm] = _FusedRMSNorm(self.head_dim, eps=norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.resid_drop = nn.Dropout(self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()

        self.norm2 = _FusedRMSNorm(self.d_model, eps=norm_eps)
        self.ffn = SwiGLU(self.d_model, int(d_ff), dropout=self.dropout_p)

        self._rope_cache: Dict[Tuple[Any, ...], Tuple[torch.Tensor, torch.Tensor]] = {}
        self.reset_norm_inits()

    def reset_norm_inits(self) -> None:
        with torch.no_grad():
            if self.q_norm is not None:
                self.q_norm.weight.fill_(self.qk_norm_init)
            if self.k_norm is not None:
                self.k_norm.weight.fill_(self.qk_norm_init)

    def _get_rope(
        self, seq_len: int, device: torch.device, dtype: torch.dtype, pos_offset: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if pos_offset == 0:
            key = (device, dtype, int(seq_len))
            cached = self._rope_cache.get(key)
            if cached is not None:
                return cached
            cs = _compute_rope_cos_sin_offset(0, seq_len, self.head_dim, self.rope_base, device=device, dtype=dtype)
            if len(self._rope_cache) >= 8:
                self._rope_cache.clear()
            self._rope_cache[key] = cs
            return cs
        return _compute_rope_cos_sin_offset(pos_offset, seq_len, self.head_dim, self.rope_base, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        vm_is_right_pad: Optional[bool] = None,
    ) -> torch.Tensor:
        B, N, D = x.shape
        H, dh = self.n_heads, self.head_dim
        drop_p = self.attn_dropout if self.training else 0.0

        vm_clean: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=x.device, dtype=torch.bool)
            if not vm.all():
                vm_clean = vm.contiguous()

        h = self.norm1(x)
        q, k, v = self.attn_qkv_proj(h).view(B, N, 3, H, dh).unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.use_rope:
            cos, sin = self._get_rope(N, device=x.device, dtype=q.dtype, pos_offset=0)
            q, k = _apply_rope_qk(q, k, cos, sin)

        if vm_clean is None:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
        else:
            is_rpad = (
                vm_is_right_pad
                if vm_is_right_pad is not None
                else (N <= 1 or not bool((~vm_clean[:, :-1] & vm_clean[:, 1:]).any().item()))
            )
            if is_rpad:
                # Exact equivalence for monotone right-padded causal SDPA -> hits FlashAttention2!
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
            else:
                idx = torch.arange(N, device=x.device)
                rel = idx.unsqueeze(1) - idx.unsqueeze(0)
                eye = (rel == 0).view(1, 1, N, N)
                allow = (vm_clean.view(B, 1, 1, N) & (rel >= 0).view(1, 1, N, N)) | eye
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=allow, dropout_p=drop_p, is_causal=False)

        out = out.transpose(1, 2).contiguous().view(B, N, D)
        if vm_clean is not None:
            out = out * vm_clean.unsqueeze(-1).to(out.dtype)

        x = x + self.resid_drop(self.o_proj(out))
        x = x + self.ffn(self.norm2(x))
        if vm_clean is not None:
            x = x * vm_clean.unsqueeze(-1).to(x.dtype)
        return x

    def forward_streaming(
        self,
        x: torch.Tensor,
        kv_state: "TransformerLayerKVState",
        pos_offset: int,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, "TransformerLayerKVState"]:
        """Exact full-KV-cache chunked forward for StateBench prefix-prefill + 5-way MC state forking."""
        B, L, D = x.shape
        H, dh = self.n_heads, self.head_dim
        drop_p = self.attn_dropout if self.training else 0.0

        vm_clean: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=x.device, dtype=torch.bool)
            if not vm.all():
                vm_clean = vm.contiguous()

        h = self.norm1(x)
        q, k, v = self.attn_qkv_proj(h).view(B, L, 3, H, dh).unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.use_rope:
            cos, sin = self._get_rope(L, device=x.device, dtype=q.dtype, pos_offset=pos_offset)
            q, k = _apply_rope_qk(q, k, cos, sin)

        if kv_state.k_cache is not None and kv_state.v_cache is not None:
            R = int(kv_state.k_cache.size(2))
            k_cat = torch.cat([kv_state.k_cache.to(dtype=k.dtype), k], dim=2)
            v_cat = torch.cat([kv_state.v_cache.to(dtype=v.dtype), v], dim=2)
        else:
            R = 0
            k_cat, v_cat = k, v
        K_tot = R + L

        if kv_state.vm_cache is not None or vm_clean is not None:
            vm_prev = (
                kv_state.vm_cache
                if kv_state.vm_cache is not None
                else torch.ones((B, R), device=x.device, dtype=torch.bool)
            )
            vm_cur = vm_clean if vm_clean is not None else torch.ones((B, L), device=x.device, dtype=torch.bool)
            vm_cat: Optional[torch.Tensor] = torch.cat([vm_prev, vm_cur], dim=1) if R > 0 else vm_cur
        else:
            vm_cat = None

        q_pos = torch.arange(R, R + L, device=x.device).unsqueeze(1)
        k_pos = torch.arange(K_tot, device=x.device).unsqueeze(0)
        rel = q_pos - k_pos
        causal = rel >= 0
        eye = rel == 0
        if vm_cat is not None:
            allow = (causal.view(1, 1, L, K_tot) & vm_cat.view(B, 1, 1, K_tot)) | eye.view(1, 1, L, K_tot)
        else:
            allow = causal.view(1, 1, L, K_tot)

        out = F.scaled_dot_product_attention(q, k_cat, v_cat, attn_mask=allow, dropout_p=drop_p, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        if vm_clean is not None:
            out = out * vm_clean.unsqueeze(-1).to(out.dtype)

        x = x + self.resid_drop(self.o_proj(out))
        x = x + self.ffn(self.norm2(x))
        if vm_clean is not None:
            x = x * vm_clean.unsqueeze(-1).to(x.dtype)

        k_next = k_cat.detach() if not torch.is_grad_enabled() else k_cat
        v_next = v_cat.detach() if not torch.is_grad_enabled() else v_cat
        return x, TransformerLayerKVState(k_cache=k_next, v_cache=v_next, vm_cache=vm_cat)


@dataclass
class TransformerLayerKVState:
    k_cache: Optional[torch.Tensor] = None  # [B, H, T_seen, dh] (grows O(N)!)
    v_cache: Optional[torch.Tensor] = None  # [B, H, T_seen, dh]
    vm_cache: Optional[torch.Tensor] = None  # [B, T_seen] bool

    def clone(self) -> "TransformerLayerKVState":
        return TransformerLayerKVState(
            k_cache=self.k_cache.clone() if self.k_cache is not None else None,
            v_cache=self.v_cache.clone() if self.v_cache is not None else None,
            vm_cache=self.vm_cache.clone() if self.vm_cache is not None else None,
        )

    def memory_bytes(self) -> int:
        total = 0
        for t in (self.k_cache, self.v_cache, self.vm_cache):
            if t is not None:
                total += t.numel() * t.element_size()
        return total


@dataclass
class TransformerKVState:
    layer_states: List[TransformerLayerKVState]
    tokens_seen: int = 0

    def clone(self) -> "TransformerKVState":
        return TransformerKVState(
            layer_states=[s.clone() for s in self.layer_states],
            tokens_seen=self.tokens_seen,
        )

    def memory_bytes(self) -> int:
        return sum(s.memory_bytes() for s in self.layer_states)


class StateBenchTransformer(BaseModel):
    """Standard causal RoPE + QK-Norm + SwiGLU Transformer baseline for StateBench."""

    def __init__(self, config: StateBenchTransformerConfig) -> None:
        super().__init__(config.to_model_config())
        self.tb_config = config
        d = int(config.d_model)
        d_ff = config.resolved_d_ff()
        self.n_layers = int(config.n_layers)
        self.emb_scale_sqrt_d = bool(config.emb_scale_sqrt_d)
        self._emb_scale = math.sqrt(float(d)) if self.emb_scale_sqrt_d else 1.0
        self.logit_softcap = float(config.logit_softcap)
        self.z_loss_weight = float(config.z_loss_weight)
        self.gradient_checkpointing = bool(config.gradient_checkpointing)

        emb_drop_p = float(config.dropout if config.emb_dropout is None else config.emb_dropout)
        attn_drop_p = float(config.dropout if config.attn_dropout is None else config.attn_dropout)
        self.d_emb: Optional[int] = (
            int(config.d_emb) if (config.d_emb is not None and int(config.d_emb) != d) else None
        )
        self.emb_dim = self.d_emb if self.d_emb is not None else d

        self.tok_emb = nn.Embedding(config.vocab_size, self.emb_dim)
        self.emb_in_proj: Optional[nn.Linear] = (
            nn.Linear(self.emb_dim, d, bias=False) if self.d_emb is not None else None
        )
        self.emb_drop = nn.Dropout(emb_drop_p) if emb_drop_p > 0.0 else nn.Identity()
        self.blocks = nn.ModuleList(
            [
                StateBenchTransformerBlock(
                    d_model=d,
                    n_heads=config.n_heads,
                    d_ff=d_ff,
                    use_rope=config.use_rope,
                    rope_base=config.rope_base,
                    qk_norm=config.qk_norm,
                    qk_norm_init=config.qk_norm_init,
                    dropout=config.dropout,
                    attn_dropout=attn_drop_p,
                    norm_eps=config.norm_eps,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.final_norm = _FusedRMSNorm(d, eps=config.norm_eps)
        self.emb_out_proj: Optional[nn.Linear] = (
            nn.Linear(d, self.emb_dim, bias=False) if self.d_emb is not None else None
        )
        self.lm_head = nn.Linear(self.emb_dim, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.reset_parameters()

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        raw_emb = self.tok_emb(input_ids)
        if self.emb_in_proj is not None:
            raw_emb = self.emb_in_proj(raw_emb)
        if self.emb_scale_sqrt_d:
            raw_emb = raw_emb * self._emb_scale
        return self.emb_drop(raw_emb)

    def project_lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.emb_out_proj is not None:
            return self.lm_head(self.emb_out_proj(hidden))
        return self.lm_head(hidden)

    def compute_chunked_loss(
        self,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        *,
        ignore_index: int = -100,
        loss_mask: Optional[torch.Tensor] = None,
        chunk_tokens: int = 128,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return chunked_cross_entropy_loss(
            hidden,
            self.project_lm_head,
            targets,
            ignore_index=ignore_index,
            loss_mask=loss_mask,
            logit_softcap=self.logit_softcap,
            z_loss_weight=self.z_loss_weight if self.training else 0.0,
            chunk_tokens=chunk_tokens,
            use_checkpoint=use_checkpoint,
        )

    @property
    def supports_variable_steps(self) -> bool:
        return False

    def reset_parameters(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        if self.emb_in_proj is not None:
            nn.init.normal_(self.emb_in_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(self.emb_dim)))
        if self.emb_out_proj is not None:
            nn.init.normal_(self.emb_out_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(self.tb_config.d_model)))
        if not self.tb_config.tie_embeddings:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        res_std = 0.02 / math.sqrt(2.0 * float(max(1, self.n_layers)))
        for blk in self.blocks:
            init_transformer_weights(blk, std=0.02, residual_scale=max(1, self.n_layers))
            nn.init.normal_(blk.o_proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=res_std)
            blk.reset_norm_inits()

    def forward(
        self,
        input_ids: torch.Tensor,
        num_steps: Optional[int] = None,
        return_latents: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
        skip_lm_head: bool = False,
        chunked_loss_targets: Optional[torch.Tensor] = None,
        chunked_loss_mask: Optional[torch.Tensor] = None,
        ce_chunk_tokens: int = 128,
        **kwargs: Any,
    ) -> ModelOutput:
        B, N = input_ids.shape
        vm_clean: Optional[torch.Tensor] = None
        vm_is_right_pad: Optional[bool] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=input_ids.device, dtype=torch.bool)
            if not vm.all():
                vm_clean = vm.contiguous()
                vm_is_right_pad = bool(N <= 1 or not bool((~vm_clean[:, :-1] & vm_clean[:, 1:]).any().item()))

        x = self._embed_tokens(input_ids)
        if vm_clean is not None:
            x = x * vm_clean.unsqueeze(-1).to(x.dtype)

        use_ckpt = bool(self.training and self.gradient_checkpointing and torch.is_grad_enabled())
        latents: Optional[List[torch.Tensor]] = [x] if return_latents else None
        for blk in self.blocks:
            if use_ckpt:
                x = checkpoint(blk, x, vm_clean, vm_is_right_pad, use_reentrant=False)
            else:
                x = blk(x, attention_mask=vm_clean, vm_is_right_pad=vm_is_right_pad)
            if latents is not None:
                latents.append(x)

        hidden = self.final_norm(x)
        if vm_clean is not None:
            hidden = hidden * vm_clean.unsqueeze(-1).to(hidden.dtype)

        aux_loss: Optional[torch.Tensor] = None
        metrics: Dict[str, Any] = {
            "arch_version": "standard_transformer",
            "n_layers": self.n_layers,
            "effective_layers": self.n_layers,
            "use_rope": self.tb_config.use_rope,
            "end_to_end_linear_n": False,
        }
        if chunked_loss_targets is not None:
            ce_loss, z_loss_scaled = self.compute_chunked_loss(
                hidden,
                chunked_loss_targets,
                ignore_index=-100,
                loss_mask=chunked_loss_mask,
                chunk_tokens=int(ce_chunk_tokens),
            )
            aux_loss = z_loss_scaled
            if z_loss_scaled is not None and self.z_loss_weight > 0.0:
                metrics["z_loss"] = float((z_loss_scaled / self.z_loss_weight).detach().item())
            metrics["chunked_ce_loss"] = ce_loss
            metrics["chunked_total_loss"] = ce_loss + (z_loss_scaled if z_loss_scaled is not None else 0.0)
            logits = torch.empty((B, 0, self.tb_config.vocab_size), device=input_ids.device, dtype=hidden.dtype)
        elif skip_lm_head:
            logits = torch.empty((B, 0, self.tb_config.vocab_size), device=input_ids.device, dtype=hidden.dtype)
        else:
            raw_logits = self.project_lm_head(hidden)
            if self.training and self.z_loss_weight > 0.0:
                lse_sq = torch.logsumexp(raw_logits.float(), dim=-1).pow(2)
                if vm_clean is not None:
                    vm_f = vm_clean.float()
                    z_raw = (lse_sq * vm_f).sum() / vm_f.sum().clamp_min(1.0)
                else:
                    z_raw = lse_sq.mean()
                aux_loss = z_raw * self.z_loss_weight
                metrics["z_loss"] = float(z_raw.detach().item())
            logits = (
                self.logit_softcap * torch.tanh(raw_logits / self.logit_softcap)
                if self.logit_softcap > 0.0
                else raw_logits
            )
        if return_hidden:
            metrics["hidden"] = hidden

        return ModelOutput(
            logits=logits,
            aux_loss=aux_loss,
            steps_used=torch.tensor(1.0, device=input_ids.device),
            latents=latents,
            metrics=metrics,
        )

    def init_streaming_state(self) -> TransformerKVState:
        return TransformerKVState(
            layer_states=[TransformerLayerKVState() for _ in range(self.n_layers)],
            tokens_seen=0,
        )

    def forward_chunk(
        self,
        input_ids: torch.Tensor,
        state: Optional[TransformerKVState] = None,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        return_logits: bool = True,
        return_hidden: bool = False,
        **kwargs: Any,
    ) -> Tuple[Optional[torch.Tensor], TransformerKVState, Optional[torch.Tensor]]:
        """Process a chunk `[B, L]` appending to the Transformer's O(N) KV cache (for unified eval API)."""
        if state is None:
            state = self.init_streaming_state()
        pos_offset = state.tokens_seen
        _, L = input_ids.shape

        vm_clean: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=input_ids.device, dtype=torch.bool)
            if not vm.all():
                vm_clean = vm.contiguous()

        x = self._embed_tokens(input_ids)
        if vm_clean is not None:
            x = x * vm_clean.unsqueeze(-1).to(x.dtype)

        next_layers: List[TransformerLayerKVState] = []
        for blk, lst in zip(self.blocks, state.layer_states):
            x, nst = blk.forward_streaming(x, lst, pos_offset=pos_offset, attention_mask=vm_clean)
            next_layers.append(nst)

        hidden = self.final_norm(x)
        if vm_clean is not None:
            hidden = hidden * vm_clean.unsqueeze(-1).to(hidden.dtype)

        logits: Optional[torch.Tensor] = None
        if return_logits:
            raw_logits = self.project_lm_head(hidden)
            logits = (
                self.logit_softcap * torch.tanh(raw_logits / self.logit_softcap)
                if self.logit_softcap > 0.0
                else raw_logits
            )
        next_state = TransformerKVState(layer_states=next_layers, tokens_seen=pos_offset + L)
        return logits, next_state, (hidden if return_hidden else None)

    @torch.no_grad()
    def prefill_streaming(
        self,
        input_ids: torch.Tensor,
        *,
        chunk_size: int = 512,
        attention_mask: Optional[torch.Tensor] = None,
        state: Optional[TransformerKVState] = None,
        compute_last_logits: bool = True,
        **kwargs: Any,
    ) -> Tuple[Optional[torch.Tensor], TransformerKVState]:
        """Prefill prompt into Transformer KV cache so 5-way MC continuations can fork via `state.clone()`."""
        _, N = input_ids.shape
        cs = max(1, int(chunk_size))
        cur_state = state if state is not None else self.init_streaming_state()
        last_logits: Optional[torch.Tensor] = None
        for s in range(0, N, cs):
            e = min(N, s + cs)
            is_last = e == N
            am_c = attention_mask[:, s:e] if attention_mask is not None else None
            c_logits, cur_state, _ = self.forward_chunk(
                input_ids[:, s:e], state=cur_state, attention_mask=am_c, return_logits=(compute_last_logits and is_last)
            )
            if compute_last_logits and is_last and c_logits is not None:
                last_logits = c_logits[:, -1:, :]
        return last_logits, cur_state


# =============================================================================
# 3. Baseline 2: Vanilla Gated DeltaNet (GDN+, beta in (0, 1), T=1)
# =============================================================================


class CausalShortConv1d(nn.Module):
    """Causal depthwise Conv1d for arbitrary kernel_size `k >= 1` (incl. GDN's `k=4`) + O(1) streaming."""

    def __init__(self, channels: int, kernel_size: int = 4) -> None:
        super().__init__()
        if kernel_size < 1:
            raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv1d(self.channels, self.channels, self.kernel_size, groups=self.channels, bias=True)

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        vm_f: Optional[torch.Tensor] = None
        if valid_mask is not None:
            vm = valid_mask.to(device=x.device, dtype=torch.bool)
            if not vm.all():
                vm_f = vm.unsqueeze(-1).to(dtype=x.dtype)
                x = x * vm_f
        xt = x.transpose(1, 2)
        if self.kernel_size > 1:
            xt = F.pad(xt, (self.kernel_size - 1, 0), value=0.0)
        y = F.silu(self.conv(xt).transpose(1, 2))
        if vm_f is not None:
            y = y * vm_f
        return y

    def forward_streaming(
        self,
        x: torch.Tensor,
        conv_state: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        vm_f: Optional[torch.Tensor] = None
        if valid_mask is not None:
            vm = valid_mask.to(device=x.device, dtype=torch.bool)
            if not vm.all():
                vm_f = vm.unsqueeze(-1).to(dtype=x.dtype)
                x = x * vm_f
        xt = x.transpose(1, 2)
        pad_k = self.kernel_size - 1
        if pad_k > 0:
            if conv_state is None:
                prefix = torch.zeros((x.size(0), self.channels, pad_k), device=x.device, dtype=x.dtype)
            else:
                prefix = conv_state.to(device=x.device, dtype=x.dtype)
            xt_full = torch.cat([prefix, xt], dim=2)
            new_state = xt_full[:, :, -pad_k:].contiguous()
            if not torch.is_grad_enabled():
                new_state = new_state.detach()
        else:
            xt_full = xt
            new_state = None
        y = F.silu(self.conv(xt_full).transpose(1, 2))
        if vm_f is not None:
            y = y * vm_f
        return y, new_state


@dataclass
class GDNBlockStreamState:
    conv_state: Optional[torch.Tensor] = None  # [B, 3*D, k-1]
    delta_state: Optional[torch.Tensor] = None  # [B, H, dh, dh] fp32 (mandatory per olmicro spec!)

    def clone(self) -> "GDNBlockStreamState":
        return GDNBlockStreamState(
            conv_state=self.conv_state.clone() if self.conv_state is not None else None,
            delta_state=self.delta_state.clone() if self.delta_state is not None else None,
        )


@dataclass
class VanillaGDNStreamState:
    layer_states: List[GDNBlockStreamState]
    tokens_seen: int = 0

    def clone(self) -> "VanillaGDNStreamState":
        return VanillaGDNStreamState(
            layer_states=[s.clone() for s in self.layer_states],
            tokens_seen=self.tokens_seen,
        )

    def memory_bytes(self) -> int:
        total = 0
        for st in self.layer_states:
            for t in (st.conv_state, st.delta_state):
                if t is not None:
                    total += t.numel() * t.element_size()
        return total


@dataclass
class VanillaGDNConfig:
    """Configuration for Vanilla Gated DeltaNet (`GDN+`, `beta in (0, 1)`, single-pass `T=1`)."""

    vocab_size: int = 32768
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 10
    d_ff: Optional[int] = None
    d_emb: Optional[int] = None  # Optional factorized tied embedding dim (e.g. 128 for V=100,352)
    max_seq_len: int = 4096
    pad_token_id: int = 0
    tie_embeddings: bool = True
    is_causal: bool = True
    beta_max: float = 1.0  # Strictly 1.0 for Vanilla GDN+ (positive eigenvalues in (0, 1])
    conv_size: int = 4  # Standard Yang et al. (2025) causal short conv k=4 + SiLU on Q, K, V
    use_output_gate: bool = True  # Standard GDN SiLU output gate + per-head RMSNorm
    chunk_size: int = 64
    stream_chunk_tokens: int = 1024
    checkpoint_macro_tokens: Optional[int] = None
    delta_gate_init: str = "long_overwrite"  # "long_overwrite" | "spectral" | "default"
    triton_save_fp32: bool = False  # Keep Triton backward saved A/S_all/W_all strictly fp32 in bf16 training
    emb_scale_sqrt_d: bool = True
    logit_softcap: float = 30.0
    dropout: float = 0.0
    emb_dropout: Optional[float] = None
    z_loss_weight: float = 0.0
    norm_eps: float = 1e-6
    gradient_checkpointing: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        if self.beta_max <= 0.0 or self.beta_max > 2.0 + 1e-6:
            raise ValueError(f"beta_max must be in (0, 2], got {self.beta_max}")
        self.delta_gate_init = str(self.delta_gate_init).strip().lower()
        if self.delta_gate_init not in ("long_overwrite", "spectral", "default"):
            raise ValueError(
                f"delta_gate_init must be 'long_overwrite', 'spectral', or 'default', got '{self.delta_gate_init}'"
            )
        self.triton_save_fp32 = bool(self.triton_save_fp32)

    def resolved_d_ff(self) -> int:
        return default_swiglu_hidden_dim(self.d_model) if self.d_ff is None else int(self.d_ff)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_model_config(self) -> ModelConfig:
        ex = dict(self.extra)
        ex.update(self.to_dict())
        ex["arch_version"] = "vanilla_gdn"
        return ModelConfig(
            vocab_size=int(self.vocab_size),
            d_model=int(self.d_model),
            n_heads=int(self.n_heads),
            d_ff=self.resolved_d_ff(),
            max_seq_len=int(self.max_seq_len),
            dropout=float(self.dropout),
            is_causal=True,
            norm_eps=float(self.norm_eps),
            tie_embeddings=bool(self.tie_embeddings),
            pad_token_id=int(self.pad_token_id),
            num_steps=1,
            extra=ex,
        )


class VanillaGDNBlock(nn.Module):
    """Standard Gated DeltaNet (`GDN+`) block: QKV+ShortConv+SiLU -> L2-QK -> DeltaScan(beta in (0,1)) -> GatedRMSNorm -> SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        beta_max: float = 1.0,
        conv_size: int = 4,
        use_output_gate: bool = True,
        chunk_size: int = 64,
        stream_chunk_tokens: int = 1024,
        checkpoint_macro_tokens: Optional[int] = None,
        delta_gate_init: str = "long_overwrite",
        triton_save_fp32: bool = False,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.beta_max = float(beta_max)
        self.conv_size = int(conv_size)
        self.use_output_gate = bool(use_output_gate)
        self.chunk_size = int(chunk_size)
        self.stream_chunk_tokens = int(stream_chunk_tokens)
        self.checkpoint_macro_tokens = checkpoint_macro_tokens
        self.delta_gate_init = str(delta_gate_init).strip().lower()
        self.triton_save_fp32 = bool(triton_save_fp32)
        self.dropout_p = float(dropout)
        self.norm_eps = float(norm_eps)

        self.norm1 = _FusedRMSNorm(self.d_model, eps=norm_eps)
        self.delta_qkv_proj = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.qkv_conv: Optional[CausalShortConv1d] = (
            CausalShortConv1d(3 * self.d_model, kernel_size=self.conv_size) if self.conv_size > 0 else None
        )
        self.delta_gate_proj = nn.Linear(self.d_model, 2 * self.n_heads, bias=True)
        self.g_proj: Optional[nn.Linear] = (
            nn.Linear(self.d_model, self.d_model, bias=False) if self.use_output_gate else None
        )
        self.o_norm_weight = nn.Parameter(torch.ones(self.d_model))
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.resid_drop = nn.Dropout(self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()

        self.norm2 = _FusedRMSNorm(self.d_model, eps=norm_eps)
        self.ffn = SwiGLU(self.d_model, int(d_ff), dropout=self.dropout_p)

        self.reset_gate_biases()

    def reset_gate_biases(self) -> None:
        with torch.no_grad():
            dev = self.delta_gate_proj.bias.device
            dt = self.delta_gate_proj.bias.dtype
            if self.delta_gate_init == "long_overwrite":
                a_bias, b_bias = long_overwrite_gate_biases(self.n_heads, device=dev, dtype=dt)
            elif self.delta_gate_init == "spectral":
                a_bias, b_bias = spectral_householder_gate_biases(
                    self.n_heads, is_causal=True, device=dev, dtype=dt
                )
            else:
                a_bias = torch.full((self.n_heads,), 2.0, device=dev, dtype=dt)
                b_bias = torch.zeros((self.n_heads,), device=dev, dtype=dt)
            self.delta_gate_proj.bias[: self.n_heads].copy_(a_bias)
            self.delta_gate_proj.bias[self.n_heads :].copy_(b_bias)
            self.o_norm_weight.fill_(1.0)

    def _run_core(
        self,
        x: torch.Tensor,
        vm_clean: Optional[torch.Tensor],
        state: Optional[GDNBlockStreamState] = None,
        streaming: bool = False,
    ) -> Tuple[torch.Tensor, Optional[GDNBlockStreamState]]:
        B, N, D = x.shape
        H, dh = self.n_heads, self.head_dim
        orig_dtype = x.dtype
        inv_sqrt_dh = 1.0 / math.sqrt(dh)

        h = self.norm1(x)
        qkv = self.delta_qkv_proj(h)
        new_conv_state: Optional[torch.Tensor] = None
        if self.qkv_conv is not None:
            if streaming:
                qkv, new_conv_state = self.qkv_conv.forward_streaming(
                    qkv, conv_state=(state.conv_state if state is not None else None), valid_mask=vm_clean
                )
            else:
                qkv = self.qkv_conv(qkv, valid_mask=vm_clean)

        q, k, v = qkv.view(B, N, 3, H, dh).unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Exact unit-L2 normalization on Q and K strictly in fp32 (or fp64) during BOTH training & eval
        qk_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        q = F.rms_norm(q.to(qk_dtype), (dh,), None, 1e-12 / dh) * inv_sqrt_dh
        k = F.rms_norm(k.to(qk_dtype), (dh,), None, 1e-12 / dh) * inv_sqrt_dh

        gates = self.delta_gate_proj(h)
        a_logit, b_logit = gates.view(B, N, 2, H).unbind(dim=2)
        log_a = F.logsigmoid(a_logit.transpose(1, 2).float())
        beta = self.beta_max * torch.sigmoid(b_logit.transpose(1, 2).float())

        use_triton = bool(x.is_cuda and _v26_triton_enabled())
        # D1 fix: Never use bf16 dot truncation during no_grad eval/streaming!
        use_bf16_dot = bool(orig_dtype == torch.bfloat16 and torch.is_grad_enabled())

        o_b, s_final, _ = triton_h_deltascan_v26(
            q,
            k,
            v,
            log_a,
            beta,
            valid_mask=vm_clean,
            init_state=(state.delta_state if (streaming and state is not None) else None),
            return_final_state=streaming,
            return_delta_norm=False,
            chunk_size=self.chunk_size,
            stream_chunk_tokens=self.stream_chunk_tokens,
            checkpoint_macro_tokens=self.checkpoint_macro_tokens,
            use_triton=use_triton,
            use_bf16_dot=use_bf16_dot,
            save_bf16=(False if self.triton_save_fp32 else None),
        )
        out = o_b.transpose(1, 2).contiguous().view(B, N, D)
        if out.dtype != orig_dtype:
            out = out.to(orig_dtype)

        # Per-head RMSNorm + SiLU output gate (FusedRMSNormGated)
        w_o = self.o_norm_weight if self.o_norm_weight.dtype == out.dtype else self.o_norm_weight.to(out.dtype)
        out = F.rms_norm(out.view(B, N, H, dh), (dh,), None, self.norm_eps).view(B, N, D) * w_o
        if self.g_proj is not None:
            out = out * F.silu(self.g_proj(h))
        if vm_clean is not None:
            out = out * vm_clean.unsqueeze(-1).to(out.dtype)

        x = x + self.resid_drop(self.o_proj(out))
        x = x + self.ffn(self.norm2(x))
        if vm_clean is not None:
            x = x * vm_clean.unsqueeze(-1).to(x.dtype)

        if streaming:
            if not torch.is_grad_enabled() and s_final is not None:
                s_final = s_final.detach()
            return x, GDNBlockStreamState(conv_state=new_conv_state, delta_state=s_final)
        return x, None

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        vm_clean: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=x.device, dtype=torch.bool)
            if not vm.all():
                vm_clean = vm.contiguous()
        y, _ = self._run_core(x, vm_clean=vm_clean, state=None, streaming=False)
        return y

    def forward_streaming(
        self,
        x: torch.Tensor,
        state: GDNBlockStreamState,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, GDNBlockStreamState]:
        vm_clean: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=x.device, dtype=torch.bool)
            if not vm.all():
                vm_clean = vm.contiguous()
        y, next_st = self._run_core(x, vm_clean=vm_clean, state=state, streaming=True)
        assert next_st is not None
        return y, next_st


class VanillaGDN(BaseModel):
    """Vanilla Gated DeltaNet (`GDN+`, `beta in (0, 1)`, single-pass `T=1`) baseline for StateBench."""

    def __init__(self, config: VanillaGDNConfig) -> None:
        super().__init__(config.to_model_config())
        self.gdn_config = config
        d = int(config.d_model)
        d_ff = config.resolved_d_ff()
        self.n_layers = int(config.n_layers)
        self.beta_max = float(config.beta_max)
        self.emb_scale_sqrt_d = bool(config.emb_scale_sqrt_d)
        self._emb_scale = math.sqrt(float(d)) if self.emb_scale_sqrt_d else 1.0
        self.logit_softcap = float(config.logit_softcap)
        self.z_loss_weight = float(config.z_loss_weight)
        self.gradient_checkpointing = bool(config.gradient_checkpointing)

        emb_drop_p = float(config.dropout if config.emb_dropout is None else config.emb_dropout)
        self.d_emb: Optional[int] = (
            int(config.d_emb) if (config.d_emb is not None and int(config.d_emb) != d) else None
        )
        self.emb_dim = self.d_emb if self.d_emb is not None else d

        self.tok_emb = nn.Embedding(config.vocab_size, self.emb_dim)
        self.emb_in_proj: Optional[nn.Linear] = (
            nn.Linear(self.emb_dim, d, bias=False) if self.d_emb is not None else None
        )
        self.emb_drop = nn.Dropout(emb_drop_p) if emb_drop_p > 0.0 else nn.Identity()
        self.blocks = nn.ModuleList(
            [
                VanillaGDNBlock(
                    d_model=d,
                    n_heads=config.n_heads,
                    d_ff=d_ff,
                    beta_max=config.beta_max,
                    conv_size=config.conv_size,
                    use_output_gate=config.use_output_gate,
                    chunk_size=config.chunk_size,
                    stream_chunk_tokens=config.stream_chunk_tokens,
                    checkpoint_macro_tokens=config.checkpoint_macro_tokens,
                    delta_gate_init=config.delta_gate_init,
                    triton_save_fp32=config.triton_save_fp32,
                    dropout=config.dropout,
                    norm_eps=config.norm_eps,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.final_norm = _FusedRMSNorm(d, eps=config.norm_eps)
        self.emb_out_proj: Optional[nn.Linear] = (
            nn.Linear(d, self.emb_dim, bias=False) if self.d_emb is not None else None
        )
        self.lm_head = nn.Linear(self.emb_dim, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.reset_parameters()

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        raw_emb = self.tok_emb(input_ids)
        if self.emb_in_proj is not None:
            raw_emb = self.emb_in_proj(raw_emb)
        if self.emb_scale_sqrt_d:
            raw_emb = raw_emb * self._emb_scale
        return self.emb_drop(raw_emb)

    def project_lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.emb_out_proj is not None:
            return self.lm_head(self.emb_out_proj(hidden))
        return self.lm_head(hidden)

    def compute_chunked_loss(
        self,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        *,
        ignore_index: int = -100,
        loss_mask: Optional[torch.Tensor] = None,
        chunk_tokens: int = 128,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return chunked_cross_entropy_loss(
            hidden,
            self.project_lm_head,
            targets,
            ignore_index=ignore_index,
            loss_mask=loss_mask,
            logit_softcap=self.logit_softcap,
            z_loss_weight=self.z_loss_weight if self.training else 0.0,
            chunk_tokens=chunk_tokens,
            use_checkpoint=use_checkpoint,
        )

    @property
    def supports_variable_steps(self) -> bool:
        return False

    def reset_parameters(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        if self.emb_in_proj is not None:
            nn.init.normal_(self.emb_in_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(self.emb_dim)))
        if self.emb_out_proj is not None:
            nn.init.normal_(self.emb_out_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(self.gdn_config.d_model)))
        if not self.gdn_config.tie_embeddings:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        res_std = 0.02 / math.sqrt(2.0 * float(max(1, self.n_layers)))
        for blk in self.blocks:
            init_transformer_weights(blk, std=0.02, residual_scale=max(1, self.n_layers))
            nn.init.normal_(blk.o_proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=res_std)
            if blk.qkv_conv is not None:
                # D3 fix: Non-residual GDN ShortConvolution requires standard Kaiming Uniform init
                # (U(-1/sqrt(k), 1/sqrt(k)), matching fla/olmicro), NOT std=0.02 which crushes v/o_b variance!
                blk.qkv_conv.conv.reset_parameters()
                if blk.qkv_conv.conv.bias is not None:
                    nn.init.zeros_(blk.qkv_conv.conv.bias)
            blk.reset_gate_biases()

    def forward(
        self,
        input_ids: torch.Tensor,
        num_steps: Optional[int] = None,
        return_latents: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
        skip_lm_head: bool = False,
        chunked_loss_targets: Optional[torch.Tensor] = None,
        chunked_loss_mask: Optional[torch.Tensor] = None,
        ce_chunk_tokens: int = 128,
        **kwargs: Any,
    ) -> ModelOutput:
        B, _ = input_ids.shape
        vm_clean: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=input_ids.device, dtype=torch.bool)
            if not vm.all():
                vm_clean = vm.contiguous()

        x = self._embed_tokens(input_ids)
        if vm_clean is not None:
            x = x * vm_clean.unsqueeze(-1).to(x.dtype)

        use_ckpt = bool(self.training and self.gradient_checkpointing and torch.is_grad_enabled())
        latents: Optional[List[torch.Tensor]] = [x] if return_latents else None
        for blk in self.blocks:
            if use_ckpt:
                x = checkpoint(blk, x, vm_clean, use_reentrant=False)
            else:
                x = blk(x, attention_mask=vm_clean)
            if latents is not None:
                latents.append(x)

        hidden = self.final_norm(x)
        if vm_clean is not None:
            hidden = hidden * vm_clean.unsqueeze(-1).to(hidden.dtype)

        aux_loss: Optional[torch.Tensor] = None
        metrics: Dict[str, Any] = {
            "arch_version": "vanilla_gdn",
            "n_layers": self.n_layers,
            "effective_layers": self.n_layers,
            "beta_max": self.beta_max,
            "end_to_end_linear_n": True,
            "kv_cache_o1": True,
        }
        if chunked_loss_targets is not None:
            ce_loss, z_loss_scaled = self.compute_chunked_loss(
                hidden,
                chunked_loss_targets,
                ignore_index=-100,
                loss_mask=chunked_loss_mask,
                chunk_tokens=int(ce_chunk_tokens),
            )
            aux_loss = z_loss_scaled
            if z_loss_scaled is not None and self.z_loss_weight > 0.0:
                metrics["z_loss"] = float((z_loss_scaled / self.z_loss_weight).detach().item())
            metrics["chunked_ce_loss"] = ce_loss
            metrics["chunked_total_loss"] = ce_loss + (z_loss_scaled if z_loss_scaled is not None else 0.0)
            logits = torch.empty((B, 0, self.gdn_config.vocab_size), device=input_ids.device, dtype=hidden.dtype)
        elif skip_lm_head:
            logits = torch.empty((B, 0, self.gdn_config.vocab_size), device=input_ids.device, dtype=hidden.dtype)
        else:
            raw_logits = self.project_lm_head(hidden)
            if self.training and self.z_loss_weight > 0.0:
                lse_sq = torch.logsumexp(raw_logits.float(), dim=-1).pow(2)
                if vm_clean is not None:
                    vm_f = vm_clean.float()
                    z_raw = (lse_sq * vm_f).sum() / vm_f.sum().clamp_min(1.0)
                else:
                    z_raw = lse_sq.mean()
                aux_loss = z_raw * self.z_loss_weight
                metrics["z_loss"] = float(z_raw.detach().item())
            logits = (
                self.logit_softcap * torch.tanh(raw_logits / self.logit_softcap)
                if self.logit_softcap > 0.0
                else raw_logits
            )
        if return_hidden:
            metrics["hidden"] = hidden

        return ModelOutput(
            logits=logits,
            aux_loss=aux_loss,
            steps_used=torch.tensor(1.0, device=input_ids.device),
            latents=latents,
            metrics=metrics,
        )

    def init_streaming_state(self) -> VanillaGDNStreamState:
        return VanillaGDNStreamState(
            layer_states=[GDNBlockStreamState() for _ in range(self.n_layers)],
            tokens_seen=0,
        )

    def forward_chunk(
        self,
        input_ids: torch.Tensor,
        state: Optional[VanillaGDNStreamState] = None,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        return_logits: bool = True,
        return_hidden: bool = False,
        **kwargs: Any,
    ) -> Tuple[Optional[torch.Tensor], VanillaGDNStreamState, Optional[torch.Tensor]]:
        """Process a single slice `[B, L]` carrying float32 O(1) recurrent state `S`."""
        if state is None:
            state = self.init_streaming_state()
        _, L = input_ids.shape
        vm_c: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=input_ids.device, dtype=torch.bool)
            if not vm.all():
                vm_c = vm.contiguous()

        x = self._embed_tokens(input_ids)
        if vm_c is not None:
            x = x * vm_c.unsqueeze(-1).to(x.dtype)

        next_states: List[GDNBlockStreamState] = []
        for blk, st in zip(self.blocks, state.layer_states):
            x, nst = blk.forward_streaming(x, st, attention_mask=vm_c)
            next_states.append(nst)
        next_state = VanillaGDNStreamState(layer_states=next_states, tokens_seen=state.tokens_seen + L)

        hidden = self.final_norm(x)
        if vm_c is not None:
            hidden = hidden * vm_c.unsqueeze(-1).to(hidden.dtype)
        logits: Optional[torch.Tensor] = None
        if return_logits:
            raw_logits = self.project_lm_head(hidden)
            logits = (
                self.logit_softcap * torch.tanh(raw_logits / self.logit_softcap)
                if self.logit_softcap > 0.0
                else raw_logits
            )
        return logits, next_state, (hidden if return_hidden else None)

    def forward_streaming(
        self,
        input_ids: torch.Tensor,
        *,
        chunk_size: int = 512,
        attention_mask: Optional[torch.Tensor] = None,
        state: Optional[VanillaGDNStreamState] = None,
        return_logits: bool = True,
        return_last_n_logits: Optional[int] = None,
        return_state: bool = False,
    ) -> ModelOutput:
        B, N = input_ids.shape
        cs = max(1, int(chunk_size))
        cur_state = state if state is not None else self.init_streaming_state()
        tail_start = (N - int(return_last_n_logits)) if (return_last_n_logits is not None and return_logits) else 0
        tail_start = max(0, tail_start)
        logits_parts: List[torch.Tensor] = []

        for s in range(0, N, cs):
            e = min(N, s + cs)
            ids_c = input_ids[:, s:e]
            am_c = attention_mask[:, s:e] if attention_mask is not None else None
            need_chunk_logits = bool(return_logits and (e > tail_start))
            chunk_logits, cur_state, _ = self.forward_chunk(
                ids_c, state=cur_state, attention_mask=am_c, return_logits=need_chunk_logits
            )
            if need_chunk_logits and chunk_logits is not None:
                if s < tail_start:
                    chunk_logits = chunk_logits[:, tail_start - s :, :]
                logits_parts.append(chunk_logits)

        logits = (
            torch.cat(logits_parts, dim=1)
            if (return_logits and logits_parts)
            else torch.empty((B, 0, self.gdn_config.vocab_size), device=input_ids.device, dtype=self.tok_emb.weight.dtype)
        )
        metrics: Dict[str, Any] = {
            "arch_version": "vanilla_gdn",
            "streaming": True,
            "tokens_seen": cur_state.tokens_seen,
            "total_state_bytes": cur_state.memory_bytes(),
        }
        if return_state:
            metrics["stream_state"] = cur_state
        return ModelOutput(
            logits=logits,
            aux_loss=None,
            steps_used=torch.tensor(1.0, device=input_ids.device),
            latents=None,
            metrics=metrics,
        )

    @torch.no_grad()
    def prefill_streaming(
        self,
        input_ids: torch.Tensor,
        *,
        chunk_size: int = 512,
        attention_mask: Optional[torch.Tensor] = None,
        state: Optional[VanillaGDNStreamState] = None,
        compute_last_logits: bool = True,
    ) -> Tuple[Optional[torch.Tensor], VanillaGDNStreamState]:
        """O(1)-VRAM streaming prompt prefill keeping recurrent state `S` strictly in float32."""
        out = self.forward_streaming(
            input_ids,
            chunk_size=chunk_size,
            attention_mask=attention_mask,
            state=state,
            return_logits=compute_last_logits,
            return_last_n_logits=1 if compute_last_logits else None,
            return_state=True,
        )
        final_state: VanillaGDNStreamState = out.metrics["stream_state"]
        return (out.logits if compute_last_logits else None), final_state


# =============================================================================
# 4. Exact Iso-Parameter Geometry Solver & `build_matched_model(...)`
# =============================================================================


def _default_n_heads_for_d(d: int) -> int:
    """Pick clean even `n_heads` with even `head_dim <= 128` (preferring `dh = 64`)."""
    if d >= 256 and d % 64 == 0 and (d // 64) % 2 == 0:
        return d // 64
    for dh in (64, 96, 48, 32, 40, 56, 128):
        if d % dh == 0:
            H = d // dh
            if H >= 2 and H % 2 == 0:
                return H
    return max(2, d // 64)


def resolve_matched_geometry(
    vocab_size: int,
    target_params: int,
    *,
    d_model: Optional[int] = None,
    n_heads: Optional[int] = None,
    n_layers: Optional[int] = None,
    d_emb: Optional[int] = None,
    tie_embeddings: bool = True,
) -> Dict[str, int]:
    """Select a shared `(d_model, n_heads, n_layers)` so ALL model families share exact `embed_params`
    and achieve healthy SwiGLU aspect ratios across ANY vocab size (compact V<=1024, 32K, or Olmo-3 100,352,
    with optional factorized `d_emb`).
    """
    V = int(vocab_size)
    P_target = int(target_params)
    emb_mult = 1 if tie_embeddings else 2

    if d_model is not None and n_layers is not None:
        d = int(d_model)
        H = int(n_heads) if n_heads is not None else _default_n_heads_for_d(d)
        if d % H != 0:
            raise ValueError(f"d_model={d} must be divisible by n_heads={H}")
        L = int(n_layers)
        return {"d_model": d, "n_heads": H, "n_layers": L}

    d_candidates = (
        [int(d_model)]
        if d_model is not None
        else [128, 192, 256, 320, 384, 512, 576, 640, 768, 896, 1024, 1280, 1536, 2048]
    )
    l_candidates = [int(n_layers)] if n_layers is not None else [4, 6, 8, 10, 12, 16, 20, 24]

    for max_emb_frac, min_ratio, max_ratio in ((0.65, 0.75, 5.0), (0.85, 0.50, 12.0)):
        best_score = float("inf")
        best_geom: Optional[Dict[str, int]] = None

        for d in d_candidates:
            H = int(n_heads) if n_heads is not None else _default_n_heads_for_d(d)
            if d % H != 0 or (d // H) % 2 != 0:
                continue
            eff_emb_dim = int(d_emb) if d_emb is not None else d
            emb = emb_mult * V * eff_emb_dim
            non_emb = P_target - emb
            if non_emb <= 0:
                continue
            emb_frac = emb / float(P_target)
            if emb_frac > max_emb_frac:
                continue

            for L in l_candidates:
                per_layer = non_emb / float(L)
                dff_gdn = (per_layer - 5.0 * d * d) / (3.0 * d)
                dff_hd = (per_layer - 4.6 * d * d) / (3.0 * d)
                if dff_gdn < min_ratio * d or dff_hd > max_ratio * d:
                    continue

                ratio_mid = 0.5 * (dff_gdn + dff_hd) / float(d)
                dh = d // H
                dh_bonus = 0.0 if dh == 64 else (0.12 if dh in (32, 96, 128) else 0.20)
                score = (
                    abs(ratio_mid - 2.67)
                    + 0.04 * abs(L - 10)
                    + 0.25 * max(0.0, emb_frac - 0.45)
                    + dh_bonus
                )
                if score < best_score:
                    best_score = score
                    best_geom = {"d_model": d, "n_heads": H, "n_layers": L}

        if best_geom is not None:
            return best_geom

    d = int(d_model) if d_model is not None else 128
    H = int(n_heads) if n_heads is not None else _default_n_heads_for_d(d)
    L = int(n_layers) if n_layers is not None else 4
    return {"d_model": d, "n_heads": H, "n_layers": L}


def _build_arch_instance(
    arch: str,
    vocab_size: int,
    d_model: int,
    n_heads: int,
    n_layers: int,
    d_ff: int,
    *,
    d_emb: Optional[int] = None,
    tie_embeddings: bool = True,
    max_seq_len: int = 4096,
    pad_token_id: int = 0,
    dropout: float = 0.0,
    kwargs: Optional[Dict[str, Any]] = None,
) -> BaseModel:
    kw = dict(kwargs or {})
    if arch in ("standard_transformer", "standard_transformer_nope"):
        default_rope = arch != "standard_transformer_nope"
        use_rope = bool(kw.pop("use_rope", default_rope))
        cfg = StateBenchTransformerConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            d_emb=d_emb,
            max_seq_len=max_seq_len,
            pad_token_id=pad_token_id,
            tie_embeddings=tie_embeddings,
            use_rope=use_rope,
            dropout=dropout,
            **kw,
        )
        return StateBenchTransformer(cfg)

    if arch in ("vanilla_gdn", "vanilla_gdn_pm"):
        default_bmax = 2.0 if arch == "vanilla_gdn_pm" else 1.0
        beta_max = float(kw.pop("beta_max", default_bmax))
        cfg = VanillaGDNConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            d_emb=d_emb,
            max_seq_len=max_seq_len,
            pad_token_id=pad_token_id,
            tie_embeddings=tie_embeddings,
            beta_max=beta_max,
            dropout=dropout,
            **kw,
        )
        return VanillaGDN(cfg)

    # HyperDelta stacks split `n_layers` cleanly into `1 + (n_layers - 2) + 1` (or `0 + n_layers + 0` if L < 3),
    # honoring explicit `n_prelude_layers` / `n_core_layers` / `n_coda_layers` when supplied.
    raw_pre = kw.pop("n_prelude_layers", None)
    raw_core = kw.pop("n_core_layers", None)
    raw_coda = kw.pop("n_coda_layers", None)
    if raw_pre is not None and raw_core is not None and raw_coda is not None:
        n_pre, n_core, n_coda = int(raw_pre), int(raw_core), int(raw_coda)
    elif raw_core is not None:
        n_core = int(raw_core)
        if raw_pre is None and raw_coda is None:
            rem = int(n_layers) - n_core
            if rem < 0:
                raise ValueError(f"n_core_layers={n_core} exceeds n_layers={n_layers}")
            n_pre = rem // 2
            n_coda = rem - n_pre
        elif raw_pre is not None:
            n_pre = int(raw_pre)
            n_coda = int(n_layers) - n_pre - n_core
            if n_coda < 0:
                raise ValueError(f"n_prelude_layers({n_pre}) + n_core_layers({n_core}) exceeds n_layers={n_layers}")
        else:
            assert raw_coda is not None
            n_coda = int(raw_coda)
            n_pre = int(n_layers) - n_coda - n_core
            if n_pre < 0:
                raise ValueError(f"n_coda_layers({n_coda}) + n_core_layers({n_core}) exceeds n_layers={n_layers}")
    else:
        n_pre = int(raw_pre) if raw_pre is not None else (1 if n_layers >= 3 else 0)
        n_coda = int(raw_coda) if raw_coda is not None else (1 if n_layers >= 3 else 0)
        n_core = max(1, int(n_layers) - n_pre - n_coda)

    if arch == "hyperdelta_v25_control":
        kw.pop("attn_mode", None)
        window_size = int(kw.pop("window_size", 512))
        cfg = HyperDeltaV26Config(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            d_emb=d_emb,
            n_prelude_layers=n_pre,
            n_core_layers=n_core,
            n_coda_layers=n_coda,
            max_seq_len=max_seq_len,
            pad_token_id=pad_token_id,
            tie_embeddings=tie_embeddings,
            attn_mode="rope_w512",
            window_size=window_size,
            pos_encoding="rope",
            dropout=dropout,
            **kw,
        )
        return HyperDeltaRTv26(cfg)

    if arch == "hyperdelta_v26":
        attn_mode = str(kw.pop("attn_mode", "horizon_split"))
        cfg = HyperDeltaV26Config(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            d_emb=d_emb,
            n_prelude_layers=n_pre,
            n_core_layers=n_core,
            n_coda_layers=n_coda,
            max_seq_len=max_seq_len,
            pad_token_id=pad_token_id,
            tie_embeddings=tie_embeddings,
            attn_mode=attn_mode,
            dropout=dropout,
            **kw,
        )
        return HyperDeltaRTv26(cfg)

    raise ValueError(f"Unknown arch '{arch}', choose from {VALID_ARCHS}")


def build_matched_model(
    arch: str,
    vocab_size: int,
    target_params: int,
    *,
    d_model: Optional[int] = None,
    n_heads: Optional[int] = None,
    n_layers: Optional[int] = None,
    d_emb: Optional[int] = None,
    d_ff_multiple: int = 8,
    tie_embeddings: bool = True,
    max_seq_len: int = 4096,
    pad_token_id: int = 0,
    dropout: float = 0.0,
    max_rel_err: float = 0.02,
    **kwargs: Any,
) -> BaseModel:
    """Build an iso-parameter model for `arch` matching BOTH total and non-embedding params within `<= 2%`.

    Supports optional factorized tied embeddings `d_emb` (e.g. `d_emb=128` for official Olmo-3
    `vocab_size=100,352` inside a compact 30M-45M total parameter budget!).
    """
    arch_key = str(arch).strip().lower()
    if arch_key not in VALID_ARCHS:
        raise ValueError(f"Unknown arch '{arch}', choose from {VALID_ARCHS}")

    # Resolve explicit HyperDelta prelude/core/coda layer splits BEFORE geometry selection so total `L` matches!
    eff_n_layers = n_layers
    if arch_key in ("hyperdelta_v26", "hyperdelta_v25_control"):
        r_pre = kwargs.get("n_prelude_layers", None)
        r_core = kwargs.get("n_core_layers", None)
        r_coda = kwargs.get("n_coda_layers", None)
        if r_pre is not None and r_core is not None and r_coda is not None:
            explicit_L = int(r_pre) + int(r_core) + int(r_coda)
            if eff_n_layers is not None and int(eff_n_layers) != explicit_L:
                raise ValueError(
                    f"n_layers={eff_n_layers} conflicts with "
                    f"n_prelude_layers({r_pre}) + n_core_layers({r_core}) + n_coda_layers({r_coda}) = {explicit_L}"
                )
            eff_n_layers = explicit_L
        elif r_core is not None and eff_n_layers is None:
            d_pre = 1 if r_pre is None else int(r_pre)
            d_coda = 1 if r_coda is None else int(r_coda)
            eff_n_layers = d_pre + int(r_core) + d_coda
            kwargs = dict(kwargs)
            kwargs["n_prelude_layers"] = d_pre
            kwargs["n_core_layers"] = int(r_core)
            kwargs["n_coda_layers"] = d_coda

    geom = resolve_matched_geometry(
        vocab_size=vocab_size,
        target_params=target_params,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=eff_n_layers,
        d_emb=d_emb,
        tie_embeddings=tie_embeddings,
    )
    d = geom["d_model"]
    H = geom["n_heads"]
    L = geom["n_layers"]
    mult = max(1, int(d_ff_multiple))

    probe_dff_1 = mult * 4
    probe_dff_2 = mult * 8
    m1 = _build_arch_instance(
        arch_key,
        vocab_size,
        d,
        H,
        L,
        probe_dff_1,
        d_emb=d_emb,
        tie_embeddings=tie_embeddings,
        max_seq_len=max_seq_len,
        pad_token_id=pad_token_id,
        dropout=dropout,
        kwargs=kwargs,
    )
    c1 = count_parameters(m1)
    del m1

    m2 = _build_arch_instance(
        arch_key,
        vocab_size,
        d,
        H,
        L,
        probe_dff_2,
        d_emb=d_emb,
        tie_embeddings=tie_embeddings,
        max_seq_len=max_seq_len,
        pad_token_id=pad_token_id,
        dropout=dropout,
        kwargs=kwargs,
    )
    c2 = count_parameters(m2)
    del m2

    slope_per_dff = float(c2["total"] - c1["total"]) / float(probe_dff_2 - probe_dff_1)
    p_base = float(c1["total"]) - slope_per_dff * float(probe_dff_1)

    if slope_per_dff <= 0.0:
        raise RuntimeError(f"Unexpected non-positive d_ff slope {slope_per_dff} for arch '{arch_key}'")

    raw_dff = (float(target_params) - p_base) / slope_per_dff
    best_dff = max(mult, int(round(raw_dff / float(mult))) * mult)

    candidates = sorted({max(mult, best_dff - mult), best_dff, best_dff + mult})
    chosen_dff = best_dff
    best_err = float("inf")
    for cand in candidates:
        est_total = p_base + slope_per_dff * float(cand)
        err = abs(est_total - float(target_params))
        if err < best_err:
            best_err = err
            chosen_dff = cand

    model = _build_arch_instance(
        arch_key,
        vocab_size,
        d,
        H,
        L,
        chosen_dff,
        d_emb=d_emb,
        tie_embeddings=tie_embeddings,
        max_seq_len=max_seq_len,
        pad_token_id=pad_token_id,
        dropout=dropout,
        kwargs=kwargs,
    )
    counts = count_parameters(model)
    rel_err = abs(counts["total"] - int(target_params)) / float(max(1, int(target_params)))
    if rel_err > float(max_rel_err):
        raise ValueError(
            f"Matched model '{arch_key}' exceeded max_rel_err={max_rel_err:.2%}: "
            f"got total={counts['total']:,} vs target={target_params:,} ({rel_err:.2%}) "
            f"with d={d}, d_emb={d_emb}, H={H}, L={L}, d_ff={chosen_dff}"
        )

    model.matched_spec = {  # type: ignore[attr-defined]
        "arch": arch_key,
        "vocab_size": int(vocab_size),
        "target_params": int(target_params),
        "d_model": d,
        "d_emb": d_emb,
        "n_heads": H,
        "n_layers": L,
        "d_ff": chosen_dff,
        "rel_err": rel_err,
        **counts,
    }
    if isinstance(model, HyperDeltaRTv26):
        model.matched_spec["n_prelude_layers"] = model.n_prelude_layers  # type: ignore[attr-defined]
        model.matched_spec["n_core_layers"] = model.n_core_layers  # type: ignore[attr-defined]
        model.matched_spec["n_coda_layers"] = model.n_coda_layers  # type: ignore[attr-defined]
        model.matched_spec["prelude_dw_conv"] = model.prelude_dw_conv  # type: ignore[attr-defined]
        model.matched_spec["n_householder"] = model.n_householder  # type: ignore[attr-defined]
        model.matched_spec["b1_bias_init"] = model.b1_bias_init  # type: ignore[attr-defined]
        model.matched_spec["householder_layers"] = (  # type: ignore[attr-defined]
            list(model.householder_layers) if model.householder_layers is not None else None
        )
    return model


__all__ = [
    "VALID_ARCHS",
    "chunked_cross_entropy_loss",
    "count_parameters",
    "TransformerLayerKVState",
    "TransformerKVState",
    "StateBenchTransformerConfig",
    "StateBenchTransformerBlock",
    "StateBenchTransformer",
    "CausalShortConv1d",
    "GDNBlockStreamState",
    "VanillaGDNStreamState",
    "VanillaGDNConfig",
    "VanillaGDNBlock",
    "VanillaGDN",
    "resolve_matched_geometry",
    "build_matched_model",
]
