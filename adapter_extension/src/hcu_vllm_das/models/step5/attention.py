# SPDX-License-Identifier: Apache-2.0
"""Step5 projection layout for channel INT8 attention and BF16 indexers."""
import torch
from torch import nn

from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear, QKVParallelLinear, ReplicatedLinear, RowParallelLinear,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.utils import extract_layer_index
from vllm.models.step5.nvidia import model as core
from vllm.models.step5.nvidia.csa_tail_ring import Step5CSATailRing
from vllm.models.step5.nvidia.sparse_summary_cache import Step5SparseSummaryCacheLayer

from ...attention.step5_dsa import Step5DSAAttentionBackend, Step5SplitKVFlashAttentionBackend
from .layernorm import HcuRMSNorm


def _check_transfer(config):
    transfer = config.kv_transfer_config
    if transfer is None or not transfer.is_kv_transfer_instance:
        return
    if (transfer.kv_connector != "MooncakeConnector"
            or transfer.kv_connector_module_path != "hcu_vllm_das.step5_mooncake"):
        raise ValueError("HCU Step5 PD requires hcu_vllm_das.step5_mooncake")


class _ReplayAttention(Attention):
    """Legacy P only. Keep the SWA mask unchanged while retaining replay KV."""

    def get_kv_cache_spec(self, vllm_config):
        from ...step5_mooncake import replay_cache_spec

        return replay_cache_spec(super().get_kv_cache_spec(vllm_config), vllm_config)


class Step5Attention(nn.Module):
    """Keep separate checkpoint scales for QKV and gate on both layer types."""

    def __init__(
        self, *, vllm_config, prefix, hidden_size, num_heads, num_kv_heads,
        head_dim, max_position, rms_norm_eps, qkv_bias, rope_theta, cache_config,
        quant_config, rope_scaling, sliding_window, use_head_wise_attn_gate,
        layer_types, use_rope_layers, yarn_only_types, swa_num_attention_heads,
        partial_rotary_factor, zero_centered, sparse_config, norm_dtype,
    ):
        super().__init__()
        layer = extract_layer_index(prefix)
        kind = layer_types[layer]
        swa = kind == "sliding_attention"
        if not swa and (kind != "full_attention" or sparse_config is None):
            raise ValueError(f"Missing Step5 DSA for layer {layer}")
        if swa and (not sliding_window or sparse_config is not None):
            raise ValueError(f"Invalid Step5 SWA configuration for layer {layer}")
        if qkv_bias or not use_head_wise_attn_gate or head_dim != 192:
            raise ValueError("Expected bias-free, head-gated Step5 attention with D=192")
        _check_transfer(vllm_config)
        tp = get_tensor_model_parallel_world_size()
        if swa and swa_num_attention_heads:
            num_heads = swa_num_attention_heads
        if num_heads % tp or (num_kv_heads % tp and tp % num_kv_heads):
            raise ValueError("Incompatible Step5 GQA partition")
        self.num_heads = num_heads // tp
        self.num_kv_heads = max(1, num_kv_heads // tp)
        self.head_dim = head_dim
        self.q_size = self.num_heads * head_dim
        self.kv_size = self.num_kv_heads * head_dim
        self.use_rope = bool(core._per_layer_value(
            use_rope_layers, layer, name="use_rope_layers", default=True
        ))
        self.zero_centered = zero_centered
        self.qkv_proj = QKVParallelLinear(
            hidden_size, head_dim, num_heads, num_kv_heads, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.qkv_proj",
        )
        self.params_dtype = self.qkv_proj.params_dtype
        self.g_proj = ColumnParallelLinear(
            hidden_size, num_heads, bias=False, quant_config=quant_config,
            prefix=f"{prefix}.g_proj",
        )
        self.o_proj = RowParallelLinear(
            num_heads * head_dim, hidden_size, bias=False, quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.q_norm = HcuRMSNorm(head_dim, rms_norm_eps, zero_centered, norm_dtype)
        self.k_norm = HcuRMSNorm(head_dim, rms_norm_eps, zero_centered, norm_dtype)
        self.max_position_embeddings = min(max_position, vllm_config.model_config.max_model_len)
        theta = rope_theta[layer] if isinstance(rope_theta, list) else rope_theta
        rope = dict(rope_scaling or {})
        rope.setdefault("rope_type", "default")
        rope.update(rope_theta=theta, partial_rotary_factor=partial_rotary_factor)
        self._sparse_indexer_base_rope_parameters = rope.copy()
        if yarn_only_types and kind not in yarn_only_types:
            rope = dict(rope_type="default", rope_theta=theta,
                        partial_rotary_factor=partial_rotary_factor)
        self.rotary_emb = get_rope(
            head_size=head_dim, max_position=self.max_position_embeddings,
            rope_parameters=rope, dtype=self.params_dtype,
        )

        extra = {}
        if not swa:
            if vllm_config.parallel_config.use_ubatching:
                raise ValueError("Step5 DSA does not support DBO")
            core._validate_step5_dsa_parallel_geometry(
                total_num_heads=num_heads, total_num_kv_heads=num_kv_heads,
                indexer_num_heads=sparse_config.sparse_indexer_num_heads,
                index_tp_size=sparse_config.index_tp_size, tp_size=tp,
            )
            extra = dict(
                sparse_config=sparse_config,
                max_model_len=vllm_config.model_config.max_model_len,
                max_num_seqs=vllm_config.scheduler_config.max_num_seqs,
                num_speculative_tokens=vllm_config.num_speculative_tokens,
            )
        attention_cls = Attention
        if swa and getattr(vllm_config.kv_transfer_config, "kv_role", None) == "kv_producer":
            from ...step5_mooncake import _target_only

            if not _target_only(vllm_config):
                attention_cls = _ReplayAttention
        self.attn = attention_cls(
            self.num_heads, head_dim, head_dim ** -0.5,
            num_kv_heads=self.num_kv_heads, cache_config=cache_config,
            quant_config=None, prefix=f"{prefix}.attn",
            per_layer_sliding_window=sliding_window if swa else None,
            attn_backend=(Step5SplitKVFlashAttentionBackend if swa
                          else Step5DSAAttentionBackend), **extra,
        )
        self.sparse_attn = None
        if swa:
            return

        dim = sparse_config.proxy_dim
        heads = sparse_config.sparse_indexer_num_heads
        index_tp = sparse_config.index_tp_size
        self.heads_per_group = heads // index_tp
        self.sparse_indexer_q = core.Step5SparseIndexerIndexTPLinear(
            hidden_size, heads * dim, params_dtype=self.params_dtype,
            index_tp_size=index_tp, prefix=f"{prefix}.sparse_indexer_q",
        )
        self.sparse_indexer_w = core.Step5SparseIndexerIndexTPLinear(
            hidden_size, heads, params_dtype=self.params_dtype,
            index_tp_size=index_tp, prefix=f"{prefix}.sparse_indexer_w",
        )
        for name in ("sparse_indexer_k", "sparse_indexer_z"):
            setattr(self, name, ReplicatedLinear(
                hidden_size, dim, bias=False, params_dtype=self.params_dtype,
                prefix=f"{prefix}.{name}",
            ))
        self.sparse_indexer_q_norm = HcuRMSNorm(dim, rms_norm_eps, zero_centered)
        self.sparse_indexer_k_norm = core.Step5IndexerLayerNorm(dim, rms_norm_eps)
        self.ssmax_s = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32),
                                    requires_grad=False)
        context = vllm_config.compilation_config.static_forward_context
        self.sparse_summary_cache = Step5SparseSummaryCacheLayer(
            prefix=f"{prefix}.attn.sparse_summary_cache", target_impl=self.attn.impl,
            static_forward_context=context,
        )
        self.csa_tail_ring = Step5CSATailRing(
            prefix=f"{prefix}.attn.csa_tail_ring", main_layer_name=f"{prefix}.attn",
            num_speculative_tokens=extra["num_speculative_tokens"],
            static_forward_context=context,
        )
        self.attn.impl.csa_ring = self.csa_tail_ring
        self.sparse_attn = core.Step5SparseAttention(self, sparse_config)

    def forward(self, positions, hidden_states):
        n = hidden_states.shape[0]
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), -1)
        q = self.q_norm(q.unflatten(-1, (self.num_heads, self.head_dim))).flatten(1)
        k = self.k_norm(k.unflatten(-1, (self.num_kv_heads, self.head_dim))).flatten(1)
        if self.use_rope:
            q, k = self.rotary_emb(positions, q, k)
        gate, _ = self.g_proj(hidden_states)
        if self.sparse_attn is None:
            out = self.attn(q, k, v.contiguous())
            out = (out.view(n, self.num_heads, self.head_dim)
                   * gate.sigmoid().unsqueeze(-1)).flatten(1)
        else:
            iq, _ = self.sparse_indexer_q(hidden_states)
            ik, _ = self.sparse_indexer_k(hidden_states)
            iz, _ = self.sparse_indexer_z(hidden_states)
            iw, _ = self.sparse_indexer_w(hidden_states)
            dim = self.sparse_attn.sparse_config.proxy_dim
            iq = self.sparse_indexer_q_norm(iq.unflatten(-1, (-1, dim))).flatten(1)
            ik = self.sparse_indexer_k_norm(ik)
            iq, ik = self.sparse_indexer_rotary_emb(positions, iq, ik)
            # Core performs the KV write, graph break and transfer callbacks.
            out = self.sparse_attn._forward_dsa_attention(
                q, k, v.contiguous(),
                dsa_proxy_query=iq.view(n, self.num_kv_heads, self.heads_per_group, dim),
                dsa_proxy_key=ik.view(n, 1, dim),
                dsa_proxy_weights=iw.view(n, self.num_kv_heads, self.heads_per_group),
                dsa_proxy_z=iz.view(n, 1, dim), gate=gate,
            )
        return self.o_proj(out)[0]
