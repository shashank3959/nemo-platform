from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nemo_platform_plugin.inference_middleware import (
    InferenceMiddlewareContext,
    InferenceRequest,
    InferenceResponse,
    NemoInferenceMiddleware,
)
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_JSONL_WRITE_LOCK = threading.Lock()
_PLUGIN_NAME = "nemo-inference-telemetry"
_SCHEMA_VERSION = "nemo-inference-telemetry:v1"


class InferenceTelemetryConfig(BaseModel):
    """Validated inline config for the telemetry middleware."""

    output_path: str | None = Field(
        default=None,
        description=(
            "JSONL file path for telemetry records. If unset, "
            "NEMO_INFERENCE_TELEMETRY_JSONL is used. If neither is set, records are logged."
        ),
    )
    run_id: str | None = Field(
        default=None,
        description=(
            "Optional run identifier attached to each record. If unset, "
            "NEMO_INFERENCE_TELEMETRY_RUN_ID is used, then run_id_header is checked."
        ),
    )
    run_id_header: str = Field(
        default="x-agent-eval-run-id",
        description="Request header to capture as the run id when no explicit run_id is set.",
    )
    capture_request_headers: list[str] = Field(
        default_factory=lambda: ["x-agent-eval-run-id"],
        description="Allow-list of request headers to copy into the telemetry record.",
    )
    include_raw_usage: bool = Field(
        default=True,
        description="Include the provider response usage object in addition to normalized token fields.",
    )
    log_records: bool = Field(
        default=True,
        description="Emit telemetry records to the service log when output_path is not set.",
    )
    capture_latency: bool = Field(
        default=True,
        description=(
            "When this middleware also runs in request_middleware, capture elapsed "
            "VirtualModel request latency from request hook entry to response hook entry."
        ),
    )


class InferenceTelemetryMiddleware(NemoInferenceMiddleware):
    """Inference middleware that records token usage and optional latency."""

    async def validate_middleware_config(self, config_type: str, config: Any) -> InferenceTelemetryConfig:
        if config_type not in {"telemetry_config", "inference_telemetry_config", "inference_telemetry"}:
            raise ValueError(
                f"{_PLUGIN_NAME} supports config_type 'telemetry_config', "
                f"got {config_type!r}."
            )
        return InferenceTelemetryConfig.model_validate(config or {})

    async def process_request(
        self,
        ctx: InferenceMiddlewareContext,
        request: InferenceRequest,
        middleware_config: InferenceTelemetryConfig,
    ) -> InferenceRequest:
        if middleware_config.capture_latency:
            state = ctx.state(_PLUGIN_NAME)
            state.set("request_start_perf_ns", time.perf_counter_ns())
            state.set("request_start_timestamp", datetime.now(UTC).isoformat())
        return request

    async def process_response(
        self,
        ctx: InferenceMiddlewareContext,
        response: InferenceResponse,
        middleware_config: InferenceTelemetryConfig,
    ) -> InferenceResponse:
        record = _build_record(ctx, response, middleware_config)
        await _emit_record(record, middleware_config)
        return response


def _build_record(
    ctx: InferenceMiddlewareContext,
    response: InferenceResponse,
    config: InferenceTelemetryConfig,
) -> dict[str, Any]:
    payload = _response_payload(response)
    usage = payload.get("usage") if isinstance(payload, dict) else None
    usage = usage if isinstance(usage, dict) else {}
    token_usage = _normalize_usage(usage)

    original_body = ctx.original_request.body
    proxied_body = ctx.proxied_request.body if ctx.proxied_request is not None else {}
    request_headers = _capture_headers(ctx.original_request.headers, config.capture_request_headers)

    run_id = (
        config.run_id
        or os.getenv("NEMO_INFERENCE_TELEMETRY_RUN_ID")
        or _get_header(ctx.original_request.headers, config.run_id_header)
    )
    response_timestamp = datetime.now(UTC).isoformat()
    latency = _latency_fields(ctx, response_timestamp)

    record: dict[str, Any] = {
        "schema_version": _SCHEMA_VERSION,
        "timestamp": response_timestamp,
        "request_id": ctx.request_id,
        "workspace": ctx.workspace,
        "virtual_model": ctx.virtual_model_name,
        "backend_format": ctx.backend_format.value if ctx.backend_format is not None else None,
        "path": ctx.proxied_request.path if ctx.proxied_request is not None else ctx.original_request.path,
        "request_model": original_body.get("model") if isinstance(original_body, dict) else None,
        "proxied_model": proxied_body.get("model") if isinstance(proxied_body, dict) else None,
        "response_model": payload.get("model") if isinstance(payload, dict) else None,
        "response_id": payload.get("id") if isinstance(payload, dict) else None,
        "finish_reason": _finish_reason(payload),
        "run_id": run_id,
        "captured_request_headers": request_headers,
        "usage_found": bool(usage),
        **latency,
        **token_usage,
    }
    if config.include_raw_usage:
        record["raw_usage"] = usage
    return record


def _latency_fields(ctx: InferenceMiddlewareContext, response_timestamp: str) -> dict[str, Any]:
    state = ctx.state(_PLUGIN_NAME)
    start_perf_ns = state.get("request_start_perf_ns")
    start_timestamp = state.get("request_start_timestamp")
    if isinstance(start_perf_ns, int):
        elapsed_ms = (time.perf_counter_ns() - start_perf_ns) / 1_000_000.0
        elapsed_seconds = elapsed_ms / 1000.0
    else:
        elapsed_ms = None
        elapsed_seconds = None
    return {
        "request_start_timestamp": start_timestamp if isinstance(start_timestamp, str) else None,
        "response_timestamp": response_timestamp,
        "latency_ms": None if elapsed_ms is None else round(elapsed_ms, 3),
        "latency_seconds": None if elapsed_seconds is None else round(elapsed_seconds, 6),
    }


def _response_payload(response: InferenceResponse) -> dict[str, Any]:
    if response.typed_body is not None and hasattr(response.typed_body, "model_dump"):
        dumped = response.typed_body.model_dump(mode="json")
        if isinstance(dumped, dict):
            return dumped
    if isinstance(response.result, dict):
        return response.result
    return {}


def _normalize_usage(usage: dict[str, Any]) -> dict[str, int]:
    prompt_tokens = _as_int(usage.get("prompt_tokens", usage.get("input_tokens")))
    completion_tokens = _as_int(usage.get("completion_tokens", usage.get("output_tokens")))
    total_tokens = _as_int(usage.get("total_tokens"))

    prompt_details = usage.get("prompt_tokens_details")
    if not isinstance(prompt_details, dict):
        prompt_details = {}

    completion_details = usage.get("completion_tokens_details")
    if not isinstance(completion_details, dict):
        completion_details = {}

    cached_tokens = _as_int(
        prompt_details.get("cached_tokens", usage.get("cached_input_tokens", usage.get("cache_read_input_tokens")))
    )
    reasoning_tokens = _as_int(completion_details.get("reasoning_tokens", usage.get("reasoning_output_tokens")))

    if total_tokens == 0 and (prompt_tokens or completion_tokens):
        total_tokens = prompt_tokens + completion_tokens

    return {
        "input_tokens": prompt_tokens,
        "output_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cached_input_tokens": cached_tokens,
        "reasoning_output_tokens": reasoning_tokens,
    }


def _finish_reason(payload: dict[str, Any]) -> str | None:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if isinstance(first, dict):
        value = first.get("finish_reason")
        return str(value) if value is not None else None
    return None


def _capture_headers(headers: dict[str, str], header_names: list[str]) -> dict[str, str]:
    captured: dict[str, str] = {}
    for header_name in header_names:
        value = _get_header(headers, header_name)
        if value is not None:
            captured[header_name.lower()] = value
    return captured


def _get_header(headers: dict[str, str], header_name: str) -> str | None:
    expected = header_name.lower()
    for key, value in headers.items():
        if key.lower() == expected:
            return value
    return None


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


async def _emit_record(record: dict[str, Any], config: InferenceTelemetryConfig) -> None:
    output_path = config.output_path or os.getenv("NEMO_INFERENCE_TELEMETRY_JSONL")
    if output_path:
        await asyncio.to_thread(_append_jsonl, Path(output_path), record)
        return
    if config.log_records:
        logger.info("%s %s", _PLUGIN_NAME, json.dumps(record, sort_keys=True))


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
    with _JSONL_WRITE_LOCK:
        with path.open("a", encoding="utf-8") as file:
            file.write(line)
