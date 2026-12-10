# SPDX-License-Identifier: Apache-2.0
"""Restore Step5's region-aligned DecodeBench initialization in the plugin."""
from __future__ import annotations

from functools import wraps
from types import ModuleType

from ._common import load_exact_module, require_class, require_callable, require_signature_prefix

TARGET_MODULE = "vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector"
PATCH_ID = "platform.framework_opt.step5_decode_bench_region_tail"
TARGETS = tuple(f"{TARGET_MODULE}.{name}" for name in (
    "DecodeBenchConnectorScheduler.__init__",
    "DecodeBenchConnectorScheduler.get_num_new_matched_tokens",
    "DecodeBenchConnectorWorker.__init__",
    "DecodeBenchConnectorWorker.start_fill_kv",
))
_MARKER = "_hcu_step5_region_fake_applied"


def apply_to_module(module: ModuleType) -> bool:
    target = load_exact_module(TARGET_MODULE, module)
    scheduler = require_class(target, "DecodeBenchConnectorScheduler", TARGET_MODULE)
    worker = require_class(target, "DecodeBenchConnectorWorker", TARGET_MODULE)
    if getattr(scheduler, _MARKER, False):
        return False
    originals = (
        require_callable(scheduler, "__init__", TARGETS[0]),
        require_callable(scheduler, "get_num_new_matched_tokens", TARGETS[1]),
        require_callable(worker, "__init__", TARGETS[2]),
        require_callable(worker, "start_fill_kv", TARGETS[3]),
    )
    for fn, path, signature in zip(originals, TARGETS, (
        ("self", "vllm_config", "kv_cache_config"),
        ("self", "request", "num_computed_tokens"),
        ("self", "vllm_config", "kv_cache_config"),
        ("self", "metadata"),
    )):
        require_signature_prefix(fn, path, signature)
    scheduler_init, matched, worker_init, fill = originals

    @wraps(scheduler_init)
    def init_scheduler(self, vllm_config, kv_cache_config):
        scheduler_init(self, vllm_config, kv_cache_config)
        from vllm_hcu.runtime_compat.step5 import is_step5_config
        self._step5_region_fake = is_step5_config(vllm_config)

    @wraps(matched)
    def get_matched(self, request, num_computed_tokens):
        count, asynchronous = matched(self, request, num_computed_tokens)
        if self._step5_region_fake:
            from vllm_hcu.v1.step5_decode_bench import region_aligned_match
            count = region_aligned_match(count, num_computed_tokens)
        return count, asynchronous

    @wraps(worker_init)
    def init_worker(self, vllm_config, kv_cache_config):
        worker_init(self, vllm_config, kv_cache_config)
        from vllm_hcu.runtime_compat.step5 import is_step5_config
        self._step5_region_fake = is_step5_config(vllm_config)
        if self._step5_region_fake:
            if self.fill_mean != 0.0 or self.fill_std != 0.0:
                raise ValueError("Region-aligned Step5 fake prefill requires zero KV history.")
            self._step5_fake_groups = kv_cache_config.kv_cache_groups

    @wraps(fill)
    def start_fill(self, metadata):
        result = fill(self, metadata)
        if self._step5_region_fake and metadata.reqs_to_fill:
            from vllm_hcu.v1.step5_decode_bench import clear_decode_bench_summaries
            clear_decode_bench_summaries(self, metadata)
        return result

    scheduler.__init__ = init_scheduler
    scheduler.get_num_new_matched_tokens = get_matched
    worker.__init__ = init_worker
    worker.start_fill_kv = start_fill
    setattr(scheduler, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))
