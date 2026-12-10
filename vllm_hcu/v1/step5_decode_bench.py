"""Region-aligned fake prefill for Step5 DecodeBenchConnector.

Keep native KV filling. Replay the final DSA region and clear summaries of
reused physical pages; never fabricate pending state or affect real PD.
"""
from __future__ import annotations


def region_aligned_match(count: int, computed: int, region: int = 8) -> int:
    if not count:
        return count
    end = ((computed + count) // region) * region
    return max(0, end - computed)


def clear_decode_bench_summaries(worker, metadata) -> None:
    import torch
    from vllm_hcu.model_executor.layers.step4_dsa import _INDEXERS

    # One state owns all DSA layers' summary slices. Clear it once per group,
    # exactly as the original launcher hook did, after native KV initialization.
    cleared = set()
    for group_idx, names in worker.group_to_layers.items():
        for name in names:
            indexer = _INDEXERS.get(name)
            if indexer is None:
                continue
            state = indexer.state
            key = (id(state), group_idx)
            if key in cleared:
                continue
            cache = worker.kv_caches[name]
            state.ensure_allocated(cache, cache.device)
            if state.geometry.region_size != 8:
                raise ValueError("Step5 fake prefill requires the 8-token DSA region.")
            logical_block = worker._step5_fake_groups[group_idx].kv_cache_spec.block_size
            ratio, remainder = divmod(logical_block, cache.shape[2])
            if remainder or ratio < 1:
                raise ValueError("Invalid Step5 fake logical/kernel block sizes.")
            rpp = state.regions_per_page
            for groups, _ in metadata.reqs_to_fill.values():
                physical = [b * ratio + i for b in groups[group_idx] for i in range(ratio)]
                if not physical:
                    continue
                if min(physical) < 0 or max(physical) >= cache.shape[0]:
                    raise ValueError("Step5 fake KV page is outside cache capacity.")
                block_ids = torch.tensor(physical, dtype=torch.long, device=cache.device)
                slots = (block_ids[:, None] * rpp + torch.arange(rpp, device=cache.device)).flatten()
                state.summary.view(torch.uint8).index_fill_(1, slots, 0)
            cleared.add(key)
