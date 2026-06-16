from __future__ import annotations

import json

import pytest
from nemo_inference_telemetry.middleware import (
    InferenceTelemetryConfig,
    InferenceTelemetryMiddleware,
    _normalize_usage,
)
from nemo_platform_plugin.inference_middleware import (
    BackendFormat,
    InferenceMiddlewareContext,
    InferenceRequest,
    InferenceResponse,
)


def _ctx() -> InferenceMiddlewareContext:
    ctx = InferenceMiddlewareContext(
        request_id="req-1",
        virtual_model_name="sample-detail",
        workspace="default",
        original_request=InferenceRequest(
            body={"model": "default/sample-detail"},
            headers={"X-Agent-Eval-Run-ID": "run-123"},
            path="v1/chat/completions",
        ),
    )
    ctx.proxied_request = InferenceRequest(
        body={"model": "nvidia/nvidia/nemotron-3-ultra"},
        headers={},
        path="v1/chat/completions",
    )
    ctx.backend_format = BackendFormat.OPENAI_CHAT
    return ctx


@pytest.mark.asyncio
async def test_process_response_writes_openai_usage_jsonl(tmp_path):
    output_path = tmp_path / "usage.jsonl"
    middleware = InferenceTelemetryMiddleware()
    config = await middleware.validate_middleware_config(
        "telemetry_config",
        {"output_path": str(output_path)},
    )
    response = InferenceResponse(
        result={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "default/sample-detail",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 12,
                "total_tokens": 112,
                "prompt_tokens_details": {"cached_tokens": 30},
                "completion_tokens_details": {"reasoning_tokens": 4},
            },
        },
        headers={},
    )

    returned = await middleware.process_response(_ctx(), response, config)

    assert returned is response
    lines = output_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["schema_version"] == "nemo-inference-telemetry:v1"
    assert record["request_id"] == "req-1"
    assert record["workspace"] == "default"
    assert record["virtual_model"] == "sample-detail"
    assert record["request_model"] == "default/sample-detail"
    assert record["proxied_model"] == "nvidia/nvidia/nemotron-3-ultra"
    assert record["response_model"] == "default/sample-detail"
    assert record["run_id"] == "run-123"
    assert record["captured_request_headers"] == {"x-agent-eval-run-id": "run-123"}
    assert record["input_tokens"] == 100
    assert record["output_tokens"] == 12
    assert record["total_tokens"] == 112
    assert record["cached_input_tokens"] == 30
    assert record["reasoning_output_tokens"] == 4
    assert record["raw_usage"]["prompt_tokens"] == 100
    assert record["request_start_timestamp"] is None
    assert record["latency_ms"] is None
    assert record["latency_seconds"] is None


@pytest.mark.asyncio
async def test_validate_rejects_unknown_config_type():
    middleware = InferenceTelemetryMiddleware()

    with pytest.raises(ValueError, match="supports config_type"):
        await middleware.validate_middleware_config("other", {})


def test_config_can_disable_raw_usage():
    config = InferenceTelemetryConfig.model_validate({"include_raw_usage": False})

    assert config.include_raw_usage is False


def test_usage_fallback_total_excludes_detail_subsets():
    usage = _normalize_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 12,
            "prompt_tokens_details": {"cached_tokens": 30},
            "completion_tokens_details": {"reasoning_tokens": 4},
        }
    )

    assert usage == {
        "input_tokens": 100,
        "output_tokens": 12,
        "total_tokens": 112,
        "cached_input_tokens": 30,
        "reasoning_output_tokens": 4,
    }


@pytest.mark.asyncio
async def test_request_phase_enables_latency_fields(tmp_path):
    output_path = tmp_path / "usage.jsonl"
    middleware = InferenceTelemetryMiddleware()
    config = await middleware.validate_middleware_config(
        "telemetry_config",
        {"output_path": str(output_path)},
    )
    ctx = _ctx()
    request = ctx.original_request
    await middleware.process_request(ctx, request, config)
    response = InferenceResponse(
        result={
            "id": "chatcmpl-2",
            "model": "default/sample-detail",
            "choices": [{"finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        },
        headers={},
    )

    await middleware.process_response(ctx, response, config)

    record = json.loads(output_path.read_text(encoding="utf-8").splitlines()[0])
    assert record["request_start_timestamp"] is not None
    assert record["response_timestamp"] is not None
    assert isinstance(record["latency_ms"], float)
    assert record["latency_ms"] >= 0
    assert isinstance(record["latency_seconds"], float)
    assert record["latency_seconds"] >= 0
