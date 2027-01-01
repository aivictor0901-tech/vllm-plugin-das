# SPDX-License-Identifier: Apache-2.0
"""Direct Mooncake P/D with Step5 target-only or matching draft caches.

In target-only mode P stops at N-1. D receives this exact prefix, runs the
last prompt token and owns the entire reply. Matched draft caches retain
the region-aligned transfer path.
"""
from dataclasses import replace

import torch
from hcu_adapter.infra.native_namespace import bind_native
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
    mooncake_connector as native,
)
from vllm.v1.kv_cache_interface import CircularBufferSpec, SlidingWindowSpec

_REGION_SIZE = 8


def _target_only(config):
    transfer = getattr(config, "kv_transfer_config", None)
    value = getattr(transfer, "kv_connector_extra_config", {}).get("step5_target_only", False)
    if type(value) is not bool:
        raise ValueError("step5_target_only must be a JSON boolean")
    return value


def _record_draft_views(worker, kv_caches):
    """Keep only the local draft slices. BLNHC can alias target storage."""
    if not getattr(worker, "_target_only", False) or not worker.is_kv_consumer:
        return
    views = {}
    for name, spec in worker._layer_specs.items():
        if spec.is_draft or ".mtp_block." in name:
            group = worker.kv_cache_config.transfer_group_index_by_layer[name]
            views.setdefault(group, []).append(kv_caches[name])
    if worker.vllm_config.speculative_config is not None and not views:
        raise RuntimeError("Missing Step5 MTP views for local KV initialization")
    worker._draft_views = views


def _reset_draft_pages(worker, metadata):
    """Initialize the allocated prefix before decoding, including a partial page."""
    views = getattr(worker, "_draft_views", None)
    if not views or not metadata.reqs_to_recv:
        return
    for group, tensors in views.items():
        pages = {page for requests in metadata.reqs_to_recv.values()
                 for request in requests.values() if request.local_block_ids
                 for page in request.local_block_ids[group] if page > 0}
        if not pages:
            continue
        indices = torch.tensor(sorted(pages), dtype=torch.long, device=tensors[0].device)
        for tensor in tensors:
            tensor.view(torch.uint8).index_fill_(0, indices, 0)


def _draft_replay_tokens(config):
    # Only matched draft transfers need to rewind to a complete CSA region.
    spec = config.speculative_config
    return max(1, spec.num_speculative_tokens) if spec is not None else 1


def producer_tail(config):
    return 0 if _target_only(config) else _draft_replay_tokens(config) + _REGION_SIZE - 1


def replay_cache_spec(spec, config):
    if isinstance(spec, SlidingWindowSpec) and (tail := producer_tail(config)):
        return replace(spec, sliding_window=spec.sliding_window + tail)
    return spec


def _spec(group):
    spec = group.kv_cache_spec
    return getattr(spec, "first_spec", spec)


def _transfer_blocks(kv_config, block_ids, committed, *, producer=False, tail=0, transfer_ring=False):
    """Slice by absolute token position before dropping SWA null padding.

    P may have a final page that D doesn't need. Clipping to the last N pages
    would silently shift the transferred prefix forward by one page.
    """
    groups = kv_config.select_transfer_block_ids(block_ids)
    result = []
    for group, ids in zip(kv_config.transfer_groups, groups):
        spec = _spec(group)
        if isinstance(spec, CircularBufferSpec):
            if transfer_ring and committed % _REGION_SIZE:
                if len(ids) != 1 or ids[0] == native.NULL_BLOCK_ID:
                    raise RuntimeError("Missing live Step5 CSA ring page")
                # C is metadata on P only. All IDs sent by D must be real
                # pages, as the failure cleanup code may invalidate them.
                result.append([ids[0], committed] if producer else [ids[0]])
            else:
                result.append([])
            continue
        first = 0
        if isinstance(spec, SlidingWindowSpec):
            window = spec.sliding_window - tail
            first = max(0, committed - window + 1) // spec.block_size
        end = (committed + spec.block_size - 1) // spec.block_size
        live = ids[first:end]
        if len(ids) < end or native.NULL_BLOCK_ID in live:
            raise RuntimeError(
                f"Step5 P/D missing live KV pages [{first}, {end}) for "
                f"{group.layer_names[0]} at token {committed}"
            )
        result.append(live)
    return result


class Step5MooncakeScheduler(native.MooncakeConnectorScheduler):
    def __init__(self, vllm_config, engine_id, kv_cache_config):
        parallel = vllm_config.parallel_config
        if (parallel.pipeline_parallel_size != 1
                or parallel.prefill_context_parallel_size != 1
                or parallel.decode_context_parallel_size != 1):
            raise ValueError("Step5 direct Mooncake requires PP=PCP=DCP=1")
        if vllm_config.kv_transfer_config.kv_role not in ("kv_producer", "kv_consumer"):
            raise ValueError("Step5 P/D requires separate producer and consumer roles")
        if vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("Step5 P/D requires --no-enable-prefix-caching")
        if vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
            raise ValueError("Step5 P/D requires the hybrid KV cache manager")
        super().__init__(vllm_config, engine_id, kv_cache_config)
        self.target_only = _target_only(vllm_config)

    def on_new_request(self, request):
        if not self.target_only:
            return super().on_new_request(request)
        params = request.kv_transfer_params or {}
        if self.is_kv_producer and params.get("do_remote_decode"):
            # Use Mooncake's idempotent prefill truncation before KV allocation.
            # The SWA eviction boundary and CSA ring now both describe N-1.
            self._truncate_mamba_request_for_prefill(request)

    def _get_remote_prefill_token_count(self, num_prompt_tokens):
        if self.target_only:
            # A one-token prompt has no transferable prefix. The native empty
            # pull releases P's page and D evaluates the single input token.
            return max(0, num_prompt_tokens - 1)
        replay = _draft_replay_tokens(self.vllm_config)
        return max(0, num_prompt_tokens - replay) // _REGION_SIZE * _REGION_SIZE

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if num_external_tokens and request.request_id in self._reqs_need_recv:
            # Core's unhashed IDs have already lost their SWA null placeholders.
            # Use the original table so P and D agree on the same page indices.
            ids = _transfer_blocks(
                self.kv_cache_config, blocks.get_block_ids(), num_external_tokens,
                transfer_ring=self.target_only,
            )
            self._reqs_need_recv[request.request_id] = (request, ids)
        # Keep Core's release-only pull for aborts and zero external hits.

    def request_finished(self, request, block_ids):
        result = super().request_finished(request, block_ids)
        if self.is_kv_producer and result[0]:
            # Only the D request still carries the original prompt length.
            committed = request.num_prompt_tokens
            if not self.target_only:
                committed = self._get_remote_prefill_token_count(committed)
            ids = _transfer_blocks(
                self.kv_cache_config, block_ids, committed,
                producer=True, tail=producer_tail(self.vllm_config),
                transfer_ring=self.target_only,
            )
            # A nonempty outer list marks readiness even for a release-only ACK.
            self._reqs_need_send[request.request_id] = (request, ids)
        return result


_HEAD_BYTES = 2 * 192  # One Step5 FP8 K|V head.
_TP_FANOUT = 4


def _validate_step5_region_lengths(**kwargs):
    # CSA summaries are equally sized on both sides. Each ring is as large
    # as a local KV page (4:1), even though its live rows are replicated.
    if kwargs["local_tp_size"] != 1 or kwargs["remote_tp_size"] != _TP_FANOUT:
        return native._validate_asymmetric_region_lengths(**kwargs)
    src, dst = kwargs["local_regions"], kwargs["remote_regions"]
    if len(src) != len(dst):
        return "Step5 target KV region count mismatch"
    for p, d in zip(src, dst):
        ratio = 1 if p.layer_name.endswith(".sparse_summary_cache") else _TP_FANOUT
        if p.layer_name != d.layer_name or p.kv_block_len != ratio * d.kv_block_len:
            return f"Step5 target KV length mismatch for {p.layer_name}"
    return None


class Step5MooncakeWorker(native.MooncakeConnectorWorker):
    _target_only = False
    _RING_ROW_BYTES = 2 * 256 * 2  # [index_k | index_z] in BF16

    # Preserve Core's peer handshake, layout cache, ready events and four
    # consumer completions per producer. Only the per-layer size rule changes.
    send_kv_to_decode = bind_native(
        native.MooncakeConnectorWorker.send_kv_to_decode,
        {"_validate_asymmetric_region_lengths": _validate_step5_region_lengths},
    )

    def __init__(self, vllm_config, engine_id, kv_cache_config):
        self._target_only = _target_only(vllm_config)
        super().__init__(vllm_config, engine_id, kv_cache_config)

    def start_load_kv(self, metadata):
        _reset_draft_pages(self, metadata)
        # V2 copies sampled tokens back before launching the MTP drafter.
        # The scheduler can finish a prompt while its last draft KV writes
        # are still in flight. Fence the batch before publishing any pages.
        spec = self.vllm_config.speculative_config
        if (
            self.is_kv_producer
            and spec is not None
            and spec.method == "mtp"
            and spec.num_speculative_tokens
            and any(any(groups) for _, groups in metadata.reqs_to_send.values())
        ):
            torch.cuda.synchronize(self.device_id)
        super().start_load_kv(metadata)

    def register_kv_caches(self, kv_caches):
        _record_draft_views(self, kv_caches)
        # Keep Core's packed BLNHC registration, including per-layer row
        # offsets/strides. Target-only transfer can resume inside a region.
        required = {
            name for name, spec in self._layer_specs.items()
            if (self._target_only or not isinstance(spec, CircularBufferSpec))
            and not (self._target_only and (spec.is_draft or ".mtp_block." in name))
        }
        missing = required.difference(kv_caches)
        if missing:
            raise RuntimeError(f"Missing Step5 KV caches: {sorted(missing)}")
        if not any(name.endswith(".sparse_summary_cache") for name in required):
            raise RuntimeError("Step5 P/D requires the DSA summary cache")
        if self._target_only:
            rings = {name for name in required
                     if isinstance(self._layer_specs[name], CircularBufferSpec)}
            expected = {name.removesuffix(".sparse_summary_cache") + ".csa_tail_ring"
                        for name in required if name.endswith(".sparse_summary_cache")}
            if rings != expected:
                raise RuntimeError("Step5 target-only transfer needs one CSA ring per summary")
        if self._physical_blocks_per_logical_kv_block != 1:
            raise ValueError("Step5 P/D requires unsplit physical KV blocks")
        if self._target_only:
            views = {
                name: self._target_page_view(name, cache)
                for name, cache in kv_caches.items() if name in required
            }
            super().register_kv_caches(views)
            if set(self.registered_layer_names) != required:
                raise RuntimeError("Step5 lost target layer aliases during registration")
            return
        # Present [B,H,N,C] in its physical [B,N,H,C] order. A view keeps
        # the row stride and offset, even when multiple heads make [H,N,C]
        # non-contiguous. Never register a temporary contiguous copy.
        super().register_kv_caches({
            name: cache.transpose(1, 2).view(cache.shape[0], -1)
            for name, cache in kv_caches.items() if name in required
        })

    def _target_page_view(self, name, cache):
        spec = self._layer_specs[name]
        if isinstance(spec, CircularBufferSpec):
            # Core preserves the per-layer view of a CircularBufferSpec.
            # Capacity comes from the page, not the packed block stride.
            if (cache.dtype != torch.bfloat16 or not cache[0].is_contiguous()
                    or cache[0].nbytes != spec.page_size_bytes
                    or cache.stride(0) * cache.element_size() % self._RING_ROW_BYTES
                    or spec.page_size_bytes % self._RING_ROW_BYTES):
                raise ValueError(f"Invalid Step5 CSA ring layout for {name}")
            return cache
        # P and D have different HMA packing. Identical storage offsets can
        # refer to different layers in different groups. Keep all names by
        # registering one dense [1, N, H*C] view per layer, with the storage
        # itself still registered exactly once by Core.
        summary = name.endswith(".sparse_summary_cache")
        heads = _TP_FANOUT if self.is_kv_producer and not summary else 1
        tokens = self.block_size // _REGION_SIZE if summary else self.block_size
        width = 256 if summary else _HEAD_BYTES
        if (
            cache.shape[1:] != (heads, tokens, width)
            or cache.element_size() != 1
            or not cache[0].transpose(0, 1).is_contiguous()
            or spec.page_size_bytes != heads * tokens * width
        ):
            raise ValueError(f"Unexpected Step5 BLNHC target cache for {name}")
        return cache.transpose(1, 2).view(cache.shape[0], tokens, -1).unsqueeze(1)

    def _prepare_target_regions(self, meta):
        if (self.tp_size != 1 or meta.remote_tp_size != _TP_FANOUT
                or meta.remote_pp_size != 1):
            return [], [], "Step5 target-only transfer requires TP1 to TP4 and PP1"
        if sorted(self.registered_layer_names) != sorted(meta.registered_layer_names):
            return [], [], "Step5 P/D target layer names differ"
        if len(meta.registered_group_indices) != len(meta.registered_layer_names):
            return [], [], "Step5 D did not publish all KV group indices"
        # The same layer can have a different block table and row offset on D.
        # Never align by group number or promote a span to the whole HMA row.
        src = self._get_transfer_regions(
            self.kv_caches_base_addr, self.block_len_per_layer,
            self.kv_block_len_per_layer, self.registered_layer_names,
            self.registered_layer_indices, self.registered_group_indices,
        )
        by_name = {
            r.layer_name: r for r in self._get_transfer_regions(
                meta.kv_caches_base_addr, meta.block_lens, meta.kv_block_lens,
                meta.registered_layer_names, meta.registered_layer_indices,
                meta.registered_group_indices,
            )
        }
        dst = [by_name[r.layer_name] for r in src]
        for p, d in zip(src, dst):
            if (min(p.group_index, d.group_index) < 0 or d.kv_block_len <= 0
                    or d.block_len < d.kv_block_len or p.block_len < p.kv_block_len):
                return [], [], f"Invalid Step5 KV layout for {p.layer_name}"
        error = _validate_step5_region_lengths(
            local_regions=src, remote_regions=dst, local_tp_size=self.tp_size,
            remote_tp_size=meta.remote_tp_size,
        )
        result = (src, dst, error)
        self._remember_peer_layout(meta, result)
        return result

    def _prepare_transfer_regions(self, meta):
        if self._target_only:
            return self._prepare_target_regions(meta)
        if self.tp_size != meta.remote_tp_size or meta.remote_pp_size != 1:
            return [], [], "Step5 P/D requires identical TP sizes and PP=1"
        # Core aligns P's layers against D's and permits extra layers on D.
        # With MTP this would leave the extra draft caches uninitialized.
        if sorted(self.registered_layer_names) != sorted(meta.registered_layer_names):
            return [], [], "Step5 P/D requires matching target, summary and MTP caches"
        return super()._prepare_transfer_regions(meta)

    async def _build_transfer_params(
        self, ready_reqs, agent_meta, local_regions, remote_regions
    ):
        if self._target_only:
            return self._target_transfer_params(
                ready_reqs, agent_meta, local_regions, remote_regions
            )
        # A smaller D table usually means a partial prefix-cache hit in
        # Mooncake. Step5 disallows that, since a suffix copy would shift KV.
        valid, rejected = [], []
        for req_id, send in ready_reqs:
            remote = agent_meta.req_blocks[req_id][1]
            if remote and list(map(len, remote)) != list(map(len, send.local_block_ids)):
                rejected.append(req_id)
            else:
                valid.append((req_id, send))
        src, dst, sizes, failed, error = await super()._build_transfer_params(
            valid, agent_meta, local_regions, remote_regions
        )
        if rejected:
            failed.extend(rejected)
            error = error or "Step5 P/D cache group lengths differ"
        return src, dst, sizes, failed, error

    @classmethod
    def _ring_copies(cls, p, d, local, remote):
        # Only P's private metadata carries the prefix length and page id.
        # Keep D's list a pure block table, including on failed transfers.
        if not local and not remote:
            return
        if len(local) != 2 or len(remote) != 1:
            raise ValueError("Invalid Step5 CSA ring metadata")
        src_page, n = local
        dst_page = remote[0]
        tail = n % _REGION_SIZE
        if min(src_page, dst_page, n, tail) <= 0:
            raise ValueError("Invalid Step5 CSA ring page or prefix")
        # Every D rank needs the same BF16 rows. Wrap each side at its
        # own capacity (96 vs 24 rows for block size 64), not its stride.
        start = (n - tail) * cls._RING_ROW_BYTES
        remaining = tail * cls._RING_ROW_BYTES
        while remaining:
            a, b = start % p.kv_block_len, start % d.kv_block_len
            count = min(remaining, p.kv_block_len - a, d.kv_block_len - b)
            yield (
                p.base_addr + src_page * p.block_len + a,
                d.base_addr + dst_page * d.block_len + b,
                count,
            )
            remaining -= count
            start += count

    def _target_transfer_params(self, ready_reqs, meta, src_regions, dst_regions):
        # One compact entry per page. Expand strided tokens in the sending
        # thread so long prompts do not stall the Mooncake event loop.
        src, dst, sizes, failed = [], [], [], []
        pairs, rings = [], []
        for p, d in zip(src_regions, dst_regions):
            if p.layer_name.endswith(".csa_tail_ring"):
                rings.append((p, d))
            else:
                pairs.append((p, d))
        error = None
        for req_id, send in ready_reqs:
            local = send.local_block_ids
            remote = meta.req_blocks[req_id][1]
            if not remote:  # Release-only pull (short prompt or cancellation).
                continue
            if any(
                p.group_index >= len(local) or d.group_index >= len(remote)
                or len(local[p.group_index]) != len(remote[d.group_index])
                for p, d in pairs
            ):
                failed.append(req_id)
                error = "Step5 target KV page counts differ"
                continue
            try:
                # Validate the whole request before scheduling any writes.
                tails = []
                for p, d in rings:
                    tails.extend(self._ring_copies(
                        p, d, local[p.group_index], remote[d.group_index]
                    ))
            except (IndexError, ValueError):
                failed.append(req_id)
                error = "Invalid Step5 CSA ring transfer"
                continue
            for a, b, length in tails:
                src.append(a)
                dst.append(b)
                sizes.append(length)
            for p, d in pairs:
                summary = p.layer_name.endswith(".sparse_summary_cache")
                offset = 0 if summary else meta.remote_tp_rank * _HEAD_BYTES
                for a, b in zip(local[p.group_index], remote[d.group_index]):
                    src.append(p.base_addr + a * p.block_len + offset)
                    dst.append(d.base_addr + b * d.block_len)
                    sizes.append(d.kv_block_len)
        return src, dst, sizes, failed, error

    def _send_blocks(self, remote_session, src_ptrs, dst_ptrs, lengths):
        if not self._target_only:
            return super()._send_blocks(remote_session, src_ptrs, dst_ptrs, lengths)
        # BLNHC interleaves the four producer heads within *each* token.
        # A decoder rank receives one head at every row, and a complete copy
        # of each summary. Bound descriptor memory independently of prompt size.
        src, dst, sizes = [], [], []
        for a, b, size in zip(src_ptrs, dst_ptrs, lengths):
            is_kv = size == self.block_size * _HEAD_BYTES
            if len(src) + (self.block_size if is_kv else 1) > 4096:
                ret = super()._send_blocks(remote_session, src, dst, sizes)
                if ret:
                    return ret
                src, dst, sizes = [], [], []
            if is_kv:
                src.extend(range(a, a + size * _TP_FANOUT, _HEAD_BYTES * _TP_FANOUT))
                dst.extend(range(b, b + size, _HEAD_BYTES))
                sizes.extend([_HEAD_BYTES] * self.block_size)
            else:
                src.append(a)
                dst.append(b)
                sizes.append(size)
        return super()._send_blocks(remote_session, src, dst, sizes) if src else 0


class MooncakeConnector(native.MooncakeConnector):
    # Select this subclass via kv_connector_module_path. Keep native bootstrap,
    # transport, ACKs, timeouts and failure reporting private to this connector.
    __init__ = bind_native(
        native.MooncakeConnector.__init__,
        {"MooncakeConnectorScheduler": Step5MooncakeScheduler,
         "MooncakeConnectorWorker": Step5MooncakeWorker},
    )

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config):
        return "BLNHC"

    def get_loaded_kv_cache_group_ids(self, request):
        config = self._kv_cache_config
        target_only = _target_only(getattr(self, "_vllm_config", None))
        return tuple(
            idx for idx in config.transfer_group_ids
            if (target_only or not isinstance(
                _spec(config.kv_cache_groups[idx]), CircularBufferSpec))
            and not (target_only and all(
                ".mtp_block." in name for name in config.kv_cache_groups[idx].layer_names))
        )
