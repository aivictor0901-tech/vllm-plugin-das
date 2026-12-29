# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Reject invalid Step5 PD handoff requests before they reach EngineCore.

The Mooncake connector treats a producer-side handoff request whose effective
``max_tokens`` is not 1 as a fatal scheduler error. That check runs inside
``Scheduler.schedule`` from the EngineCore busy loop, so an ordinary chat
request mistakenly sent to P (with ``do_remote_decode`` set but a normal
generation budget) raises ``ValueError`` and kills the whole engine.

The API server already has the request metadata and the KV-transfer role.
Validate there and return a request-scoped 400 ErrorResponse instead. The
engine never sees the malformed request, so other in-flight requests and the
EngineCore survive.

The hook is the shared
``GenerateBaseServing._with_kv_transfer_rejection_cleanup`` wrapper used by
chat, completion, and responses serving.
"""

from __future__ import annotations

import functools
from http import HTTPStatus
from types import ModuleType

from ._common import (
    already_applied,
    load_exact_module,
    require_callable,
    require_class,
    require_signature_prefix,
)

TARGET_MODULE = "vllm.entrypoints.generate.base.serving"
_CLASS_NAME = "GenerateBaseServing"
_METHOD_NAME = "_with_kv_transfer_rejection_cleanup"
PATCH_ID = "platform.framework_opt.step5_pd_api_guard"
TARGETS = (
    f"{TARGET_MODULE}.{_CLASS_NAME}",
    f"{TARGET_MODULE}.{_CLASS_NAME}.{_METHOD_NAME}",
)
_MARKER = "_vllm_hcu_step5_pd_api_guard"
_WRAPPER_MARKER = "_vllm_hcu_step5_pd_api_guard_wrapper"


def _step5_prefill_producer(serving) -> bool:
    vllm_config = getattr(
        getattr(serving, "engine_client", None), "vllm_config", None
    )
    kv_config = getattr(vllm_config, "kv_transfer_config", None)
    if kv_config is None:
        return False
    role = getattr(kv_config, "kv_role", None)
    extra = getattr(kv_config, "kv_connector_extra_config", None) or {}
    try:
        step5_pd = bool(extra.get("step5_pd"))
    except AttributeError:
        step5_pd = False
    return role == "kv_producer" and step5_pd


def _effective_max_tokens(request) -> tuple[int | None, str]:
    """Return the generation budget the engine will actually use."""
    value = getattr(request, "max_completion_tokens", None)
    if value is not None:
        return value, "max_completion_tokens"
    value = getattr(request, "max_output_tokens", None)
    if value is not None:
        return value, "max_output_tokens"
    return getattr(request, "max_tokens", None), "max_tokens"


def _handoff_contract_error(serving, request):
    if not _step5_prefill_producer(serving):
        return None
    params = getattr(request, "kv_transfer_params", None)
    if not isinstance(params, dict) or not params.get("do_remote_decode"):
        return None
    max_tokens, param = _effective_max_tokens(request)
    if max_tokens == 1:
        return None
    return serving.create_error_response(
        message=(
            "Step5 P is a prefill-only kv_producer. A request with "
            "kv_transfer_params.do_remote_decode=true must generate exactly "
            "one token before handoff; %s is %r, not 1. Send normal chat "
            "requests through the PD proxy instead of connecting to the P "
            "API directly." % (param, max_tokens)
        ),
        err_type="BadRequestError",
        status_code=HTTPStatus.BAD_REQUEST,
        param=param,
    )


def _install_api_guard(serving_cls: type) -> None:
    original = require_callable(serving_cls, _METHOD_NAME, TARGETS[1])

    @functools.wraps(original)
    async def _with_kv_transfer_rejection_cleanup(
        self, awaitable, request, raw_request
    ):
        error = _handoff_contract_error(self, request)
        if error is not None:
            # The request coroutine is created eagerly by the caller. Close it
            # so returning early does not leave an un-awaited coroutine.
            close = getattr(awaitable, "close", None)
            if close is not None:
                close()
            return error
        return await original(self, awaitable, request, raw_request)

    setattr(_with_kv_transfer_rejection_cleanup, _WRAPPER_MARKER, True)
    serving_cls._with_kv_transfer_rejection_cleanup = (
        _with_kv_transfer_rejection_cleanup
    )


def apply_to_module(module: ModuleType) -> bool:
    target = load_exact_module(TARGET_MODULE, module)
    serving_cls = require_class(target, _CLASS_NAME, TARGETS[0])
    require_signature_prefix(
        require_callable(serving_cls, _METHOD_NAME, TARGETS[1]),
        TARGETS[1],
        ("self", "awaitable", "request", "raw_request"),
    )
    if already_applied(
        target,
        _MARKER,
        ((serving_cls, _METHOD_NAME, _WRAPPER_MARKER),),
    ):
        return False

    _install_api_guard(serving_cls)
    setattr(target, _MARKER, True)
    return True


__all__ = ["PATCH_ID", "TARGETS", "TARGET_MODULE", "apply_to_module"]
