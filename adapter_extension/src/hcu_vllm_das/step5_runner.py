# SPDX-License-Identifier: Apache-2.0
"""Step5 producer on MRV2. Core partitions queries and owns sampling / PP."""
from types import MethodType

from vllm.distributed import get_pcp_group
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.pcp_manager import PCPManager
from vllm_hcu.model_executor.layers.attention.pcp import replicated_mtp_batch_scope
from vllm_hcu.v1.step5_pcp_config import validate_step5_pcp_config
from vllm_hcu.v1.step5_pcp_metadata import (
    install_step5_pcp,
    prepare_step5_pcp_attn,
)


class Step5PCPManager(PCPManager):
    @staticmethod
    def validate_config(vllm_config, supports_mm_inputs):
        validate_step5_pcp_config(vllm_config)
        if supports_mm_inputs or vllm_config.speculative_config is not None:
            raise ValueError("Step5 PD producer requires text-only, non-MTP PCP")

    def __init__(self, **kwargs):
        # Decode-only batches use the replicated fast path in gather_global_tokens.
        super().__init__(**{**kwargs, "shard_decode_requests": False})
        self._pcp_group = get_pcp_group()

    def _build_batch_layout(self, *args, **kwargs):
        segments, counts = super()._build_batch_layout(*args, **kwargs)
        self._local_segments = segments[self.pcp_rank]
        return segments, counts

    def prepare_global_attn(self):
        # prepare_attn already computed these slots before gathering into rank
        # order. Core keeps separate buffers for local and global block tables.
        batch = self.global_batch
        tables = self._block_tables.gather_block_tables(
            batch.idx_mapping, batch.num_reqs_after_padding
        )
        return tables, self._global_batch_slot_mappings[:, :batch.num_tokens]


class Step5Runner(GPUModelRunner):
    @property
    def pcp_manager_cls(self):
        return Step5PCPManager

    def initialize_kv_cache(self, *args, **kwargs):
        install_step5_pcp(self)
        state = self.model_state
        if not hasattr(state, "_step5_native_prepare_attn"):
            state._step5_native_prepare_attn = state.prepare_attn
            state.prepare_attn = MethodType(prepare_step5_pcp_attn, state)
        return super().initialize_kv_cache(*args, **kwargs)

    def _dummy_run(self, *args, **kwargs):
        # Profile queries have no corresponding global request rows.
        with replicated_mtp_batch_scope():
            return super()._dummy_run(*args, **kwargs)
