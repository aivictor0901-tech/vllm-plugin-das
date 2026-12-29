# SPDX-License-Identifier: Apache-2.0
"""Step5 PD state transfer and native Mooncake request semantics."""

import asyncio
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake import step5_pd as pd


def _manager(monkeypatch, *, producer, device="cpu"):
    from vllm_hcu.model_executor.layers import step4_dsa as dsa

    names = [f"model.layers.{i}.self_attn" for i in range(2)]
    state = NS(
        geometry=NS(region_size=8, proxy_dim=4), regions_per_page=2, block_size=16,
        summary=torch.zeros((2, 8, 1, 4), dtype=torch.float8_e4m3fn, device=device),
        pending_key=torch.zeros((2, 8, 8, 4), dtype=torch.bfloat16, device=device),
        pending_z=torch.zeros((2, 8, 8, 4), dtype=torch.bfloat16, device=device),
        pending=dsa.Step4PendingTable(8), ensure_allocated=lambda *args: None,
    )
    monkeypatch.setattr(dsa, "_INDEXERS", {
        name: NS(state=state, slot=i) for i, name in enumerate(names)
    })
    caches = {name: torch.zeros((4, 1, 16, 8), dtype=torch.uint8, device=device) for name in names}
    worker = NS(_physical_blocks_per_logical_kv_block=1, is_kv_producer=producer,
                _layer_specs={}, _layer_group_indices={name: 0 for name in names},
                _logical_to_kernel_block_ids=lambda groups: groups)
    return pd.Step5StateTransfer(worker, caches), state


@pytest.mark.parametrize("prompt_tokens", [2, 8, 9, 16, 17, 31, 32, 33])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tail_restore_remaps_physical_blocks_and_preserves_bytes(monkeypatch, prompt_tokens, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("GPU required")
    p, ps = _manager(monkeypatch, producer=True, device=device)
    d, ds = _manager(monkeypatch, producer=False, device=device)
    source_blocks, dest_blocks = [[0, 2, 1]], [[3, 1, 2]]
    past, prefix = prompt_tokens - 1, (prompt_tokens - 1) % 8
    logical_region = past // 8
    pslot = source_blocks[0][past // 16] * 2 + logical_region % 2
    dslot = dest_blocks[0][past // 16] * 2 + logical_region % 2
    original_key = torch.arange(64, device=device).reshape(2, 8, 4).to(torch.bfloat16)
    original_z = -original_key
    if prefix:
        row = ps.pending.acquire(pslot)
        ps.pending_key[:, row] = original_key
        ps.pending_z[:, row] = original_z
    # Force a different pending-buffer row on the receiver as well.
    ds.pending.acquire(0)
    tails = p.capture(source_blocks, prompt_tokens)
    d.restore(dest_blocks, prompt_tokens, tails)
    if prefix:
        row = ds.pending.get(dslot)
        assert row != 0
        assert torch.equal(ds.pending_key[:, row, :prefix], original_key[:, :prefix])
        assert torch.equal(ds.pending_z[:, row, :prefix], original_z[:, :prefix])
    assert len(p.views) == 2
    assert next(iter(p.views.values())).untyped_storage().data_ptr() == ps.summary.untyped_storage().data_ptr()
    with pytest.raises(ValueError, match="every DSA layer"):
        d.restore(dest_blocks, prompt_tokens, {})
    bad = dict(tails)
    bad[next(iter(bad))] += b"x"
    with pytest.raises(ValueError, match="payload"):
        d.restore(dest_blocks, prompt_tokens, bad)


@pytest.mark.parametrize("pd_mode", [False, True])
def test_prefill_retains_only_last_closed_region_for_pd(pd_mode):
    from vllm_hcu.model_executor.layers.step4_dsa import Step4DSAState, Step4DSAGeometry

    state = Step4DSAState(1, Step4DSAGeometry(), 8, torch.bfloat16, spec_query_len=4)
    state.regions_per_page = 8
    state.pd_keep_prefill_tail = pd_mode
    table = torch.tensor([[3]], dtype=torch.int32)
    seq = torch.tensor([32], dtype=torch.int32)
    md = NS(query_start_loc_cpu=torch.tensor([0, 32], dtype=torch.int32),
            seq_lens_cpu=seq, seq_lens=seq, block_table=table,
            block_table_np=table.numpy(), num_decodes=0, num_prefills=1)
    schedule = state._general_schedule(md)
    keep = schedule.requests[0].keep_rows
    assert len(keep) == int(pd_mode)
    if pd_mode:
        assert keep == [(state.pending.get(3 * 8 + 3), 24)]


def test_receive_is_restored_on_worker_before_scheduler_readiness(monkeypatch):
    import concurrent.futures
    from vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector as mc

    worker = object.__new__(mc.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker.is_kv_producer, worker.is_kv_consumer = False, True
    worker.receiver_loop = None
    worker._kv_load_error = None
    worker.finished_recving_reqs = set()
    worker.tp_rank = 0
    calls = []
    worker._step5_state = NS(received={}, restore=lambda *args: calls.append(args))
    pull = mc.PullReqMeta("d", "x", [[3]], "p", "http://p:8998",
                         pull_tasks_count=1, step5_prompt_tokens=17)
    response = mc.MooncakeXferResponse(status=mc.MooncakeXferResponseStatus.FINISH,
                                      ok_reqs=["d"], step5_tails={"d": {"layer": b""}})
    worker.process_pulling_result(response, {"d": pull})
    assert not calls

    def submit(coro, loop):
        future = concurrent.futures.Future()
        future.set_result(asyncio.run(coro))
        return future

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", submit)
    assert worker.get_finished() == (None, {"d"})
    assert calls == [([[3]], 17, {"layer": b""})]
    assert worker._step5_state.received == {}


def test_protocol_rejects_missing_state_without_publishing_ready():
    from vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector as mc

    worker = object.__new__(mc.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker._step5_state = NS(received={})
    worker._kv_load_error = None
    worker.finished_recving_reqs = set()
    pull = mc.PullReqMeta("d", "x", [[3]], "p", "http://p:8998",
                         pull_tasks_count=1, step5_prompt_tokens=17)
    worker.process_pulling_result(mc.MooncakeXferResponse(
        status=mc.MooncakeXferResponseStatus.FINISH, ok_reqs=["d"]), {"d": pull})
    assert worker._kv_load_error is not None
    assert not worker.finished_recving_reqs


@pytest.mark.parametrize("producer", [False, True])
@pytest.mark.parametrize("params", [None, {}, {"do_remote_prefill": False},
                                     {"_step5_received": True}])
def test_ordinary_and_recomputed_requests_keep_native_behavior(producer, params):
    from vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector as mc

    scheduler = object.__new__(mc.MooncakeConnectorScheduler)
    scheduler.step5_pd_enabled = True
    scheduler.is_kv_producer, scheduler.is_kv_consumer = producer, not producer
    scheduler._has_mamba = False
    req = NS(kv_transfer_params=params, num_prompt_tokens=17,
             num_computed_tokens=0, max_tokens=256)
    assert scheduler.get_num_new_matched_tokens(req, 0) == (0, False)


@pytest.mark.parametrize("producer", [False, True])
def test_standard_handoff_uses_engine_prompt_length(producer):
    from vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector as mc

    scheduler = object.__new__(mc.MooncakeConnectorScheduler)
    scheduler.step5_pd_enabled = True
    scheduler.is_kv_producer, scheduler.is_kv_consumer = producer, not producer
    scheduler._has_mamba = False
    scheduler._reqs_need_recv, scheduler._reqs_need_send = {}, {}
    scheduler._reqs_not_processed = set()
    params = {"transfer_id": "transfer"}
    if producer:
        params["do_remote_decode"] = True
    else:
        params.update(do_remote_prefill=True, remote_engine_id="p",
                      remote_bootstrap_addr="http://p:8998")
    req = NS(kv_transfer_params=params, num_prompt_tokens=17, prompt_token_ids=list(range(17)),
             num_computed_tokens=0, max_tokens=1 if producer else 256)
    expected = (0, False) if producer else (16, True)
    assert scheduler.get_num_new_matched_tokens(req, 0) == expected
    # The client does not supply extension fields. Even if it does, lengths
    # used for state capture/restore must come from the tokenized request.
    params["step5_prompt_tokens"] = 999
    pending = scheduler._reqs_need_send if producer else scheduler._reqs_need_recv
    pending["req"] = (req, [[3, 4]])
    meta = scheduler.build_connector_meta(None)
    assert meta.step5_prompt_tokens == {"req": 17}
    if not producer:
        assert meta.reqs_to_recv["p"]["req"].step5_prompt_tokens == 17
    else:
        req.max_tokens = 2
        with pytest.raises(ValueError, match="exactly one token"):
            scheduler.get_num_new_matched_tokens(req, 0)


def test_mrv2_pcp_restores_uneven_prefill_with_replicated_decode(monkeypatch):
    import numpy as np
    from hcu_vllm_das import step5_runner
    from vllm.v1.worker.gpu import pcp_manager
    from vllm_hcu.v1.step5_pcp import Step5PCPMetadata, gather_global_tokens

    group = NS(rank_in_group=2, world_size=8)
    monkeypatch.setattr(step5_runner, "get_pcp_group", lambda: group)
    monkeypatch.setattr(pcp_manager, "async_tensor_h2d", torch.as_tensor)
    manager = step5_runner.Step5PCPManager(
        pcp_world_size=8, pcp_rank=2, device=torch.device("cpu"),
        shard_decode_requests=True,
    )
    sizes = np.array([1, 17, 79])
    segments, counts = manager._build_batch_layout(
        sizes, np.zeros_like(sizes), np.array([False, True, True]),
        np.array([0, 1, 18, 97]),
    )
    assert manager._local_segments == segments[2]
    assert all(rank[0].global_batch_req_idx == 0 for rank in segments)
    rows = torch.arange(97)
    width = max(counts)
    parts = torch.full((8, width), -1)
    for i, chunks in enumerate(segments):
        for chunk in chunks:
            parts[i, chunk.rank_local_batch_slice] = rows[chunk.global_batch_slice]
    group.all_gather = lambda x, dim: parts.flatten()
    context = Step5PCPMetadata(
        group, NS(num_actual_tokens=97), manager._hidden_restore_idx,
        counts[2], width, 97, True,
    )
    assert torch.equal(gather_global_tokens(parts[2], context), rows)


def test_ll_capacity_uses_synchronized_dp_sizes_and_graph_padding(monkeypatch):
    from vllm_hcu.model_executor.layers.quantization import ct_w4a8_step5_deepep as ll

    ctx = NS(dp_metadata=None)
    monkeypatch.setattr(ll, "get_forward_context", lambda: ctx)
    moe = NS(sp_size=1)
    assert ll._ll_boltops_capacity(moe, 16, 4096) == 4096
    ctx.dp_metadata = NS(num_tokens_across_dp_cpu=torch.tensor([1, 5, 3, 2]))
    assert ll._ll_boltops_capacity(moe, 16, 4096) == 80
    ctx.batch_descriptor = NS(num_tokens=8)
    assert ll._ll_boltops_capacity(moe, 16, 4096) == 128
    assert ll._ll_boltops_capacity(moe, 16, 64) == 64


def test_ll_backend_respects_failed_deepgemm_probe(monkeypatch):
    from vllm.model_executor.layers.fused_moe import all2all_utils
    from vllm_hcu.model_executor.layers.quantization import ct_w4a8_step5_deepep as ll

    moe = NS(moe_backend="deep_gemm")
    prepare = NS(
        activation_format=ll.mk.FusedMoEActivationFormat.BatchedExperts,
        max_num_tokens_per_rank=lambda: 256, num_dispatchers=lambda: 16,
    )
    monkeypatch.setattr(ll, "bounded_ll_config", lambda x: x)
    monkeypatch.setattr(all2all_utils, "maybe_make_prepare_finalize", lambda **kw: prepare)
    monkeypatch.setattr(ll.mk, "FusedMoEKernel", lambda p, e: NS(prepare_finalize=p, experts=e))
    monkeypatch.setattr(ll.Step5LLBoltOpsExperts, "__init__", lambda self, *a: None)
    layer = NS(w13_weight_scale=torch.empty(22, 1))
    kernel = ll.make_step5_w4a8_ll_kernel(moe, None, layer, use_deepgemm=False)
    assert type(kernel.experts) is ll.Step5LLBoltOpsExperts
    assert kernel.experts._local_expert_map.tolist() == [*range(22), -1]


def test_pcp_runner_preserves_adapter_worker_and_post_load(monkeypatch):
    from hcu_adapter.bridges import vllm_model_load, vllm_model_runner
    from hcu_adapter.bridges.vllm_worker import Worker
    from hcu_vllm_das import step5_pd, step5_runner

    monkeypatch.setenv("VLLM_STEP5_PCP", "1")
    parallel = NS(
        worker_cls=vllm_model_load.POST_MODEL_LOAD_WORKER,
        distributed_executor_backend="mp",
        prefill_context_parallel_size=8,
        enable_elastic_ep=False,
    )
    transfer = NS(kv_role="kv_producer", kv_connector_extra_config={"step5_pd": True})
    cfg = NS(
        model_config=NS(hf_config=NS(model_type="step5")),
        parallel_config=parallel, kv_transfer_config=transfer,
    )
    # Runner selection freezes the registry. Isolate it from other tests.
    monkeypatch.setattr(vllm_model_runner, "_factories", {})
    monkeypatch.setattr(vllm_model_runner, "_frozen", False)
    vllm_model_runner.register_model_runner_factory(
        "test-step5-pd", matches=step5_pd._matches_producer, create=step5_pd._create_runner
    )
    worker = Worker.__new__(Worker)
    worker.vllm_config, worker.device = cfg, torch.device("cpu")
    monkeypatch.setattr(step5_runner.Step5Runner, "__init__", lambda self, cfg, device: None)
    runner = worker._make_model_runner()
    assert isinstance(runner, step5_runner.Step5Runner)
    assert runner.pcp_manager_cls is step5_runner.Step5PCPManager
    vllm_model_load.require_post_model_load(cfg)
    transfer.kv_role = "kv_consumer"
    assert not step5_pd._matches_producer(cfg)
    transfer.kv_role = "kv_producer"
    parallel.prefill_context_parallel_size = 1
    assert not step5_pd._matches_producer(cfg)


@pytest.mark.parametrize("runner_owns_gate", [True, False])
def test_step5_moe_gate_is_evaluated_once(runner_owns_gate):
    from unittest.mock import Mock

    from vllm_hcu.models.step5_text import FusedMoEBlock

    x = torch.arange(12, dtype=torch.float32).reshape(2, 6)
    logits = x[:, :3].contiguous()
    gate = Mock(return_value=(logits, None))

    class Runner:
        # The vLLM 0.33 runner exposes the gate directly.
        moe_config = NS(is_sequence_parallel=False)

        def __call__(self, hidden_states, router_logits):
            if self.gate is not None:
                assert router_logits is hidden_states
                router_logits, _ = self.gate(hidden_states)
            assert router_logits is logits
            return hidden_states + 1

    experts = Runner()
    experts.gate = gate if runner_owns_gate else None
    block = NS(experts=experts, gate=gate, fold_shared_expert=True)
    shared, routed = FusedMoEBlock.forward(block, x)
    assert shared is None
    assert torch.equal(routed, x + 1)
    gate.assert_called_once()
    assert torch.equal(gate.call_args.args[0], x)
