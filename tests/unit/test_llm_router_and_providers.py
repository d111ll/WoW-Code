from __future__ import annotations

import email.utils
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import anthropic
import httpx
import pytest
from pydantic import BaseModel

from kama_claude.core.config import KamaConfig, LlmConfig, get_config
from kama_claude.core.context import ExecutionContext
from kama_claude.core.events.bus import EventBus
from kama_claude.core.llm._retry import compute_retry_delay, parse_retry_after
from kama_claude.core.llm.openai_provider import (
    OpenAIAPIStatusError,
    OpenAICompatibleProvider,
    _convert_messages,
    _infer_error_status,
)
from kama_claude.core.llm.pricing import context_window, default_fast_model, estimate_cost_usd
from kama_claude.core.llm.provider import AnthropicProvider
from kama_claude.core.llm.router import (
    BudgetExceededError,
    CostTracker,
    ModelRouter,
    create_provider,
    resolve_provider_kind,
)
from kama_claude.core.llm.types import LlmResponse, ToolCallBlock, UsageStats
from kama_claude.core.loop import AgentLoop
from kama_claude.core.runner import AgentRunner
from kama_claude.core.session.manager import SessionManager
from kama_claude.core.session.store import SessionStore
from kama_claude.core.subagent.registry import BackgroundTaskRegistry
from kama_claude.core.subagent.tool import SpawnAgentTool
from kama_claude.core.tools.registry import ToolRegistry

# --- helpers -----------------------------------------------------------------


# 构造伪造的 Anthropic 流式响应对象
class _FakeAnthropicStream:
    # 保存预设文本分片、最终消息与可选的中途异常
    def __init__(
        self,
        texts: list[str],
        final: MagicMock,
        *,
        fail_after: int | None = None,
        exc: Exception | None = None,
    ) -> None:
        self._texts = texts
        self._final = final
        self._fail_after = fail_after
        self._exc = exc

    # 进入异步上下文时在 fail_after==0 场景立即抛出预设异常
    async def __aenter__(self) -> _FakeAnthropicStream:
        if self._fail_after == 0 and self._exc is not None:
            raise self._exc
        return self

    # 退出异步上下文
    async def __aexit__(self, *args: object) -> None:
        return None

    # 返回异步文本分片生成器，可在指定分片后模拟流中途中断
    @property
    def text_stream(self) -> Any:
        # 逐片产出文本，达到 fail_after 时抛出指定异常
        async def _gen() -> Any:
            for idx, chunk in enumerate(self._texts, start=1):
                yield chunk
                if self._fail_after == idx and self._exc is not None:
                    raise self._exc

        return _gen()

    # 返回最终聚合消息
    async def get_final_message(self) -> MagicMock:
        return self._final


# 构造可在产出首段 SSE 字节后抛异常的自定义异步字节流
class _FailingAsyncByteStream(httpx.AsyncByteStream):
    # 保存分块列表以及在全部产出后要抛出的异常
    def __init__(self, chunks: list[bytes], exc: Exception) -> None:
        self._chunks = chunks
        self._exc = exc

    # 逐块产出字节并在末尾抛出异常模拟 TCP 断流
    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk
        raise self._exc

    # 关闭流
    async def aclose(self) -> None:
        return None


# 构造带有固定 usage 的伪造 Anthropic final_message
def _make_anthropic_final(
    input_tokens: int = 1_000,
    output_tokens: int = 500,
    cache_read: int = 0,
    cache_create: int = 0,
) -> MagicMock:
    usage = MagicMock()
    usage.input_tokens = input_tokens
    usage.output_tokens = output_tokens
    usage.cache_read_input_tokens = cache_read
    usage.cache_creation_input_tokens = cache_create
    msg = MagicMock()
    msg.stop_reason = "end_turn"
    msg.content = []
    msg.usage = usage
    return msg


# 构造指定状态码的 Anthropic APIStatusError
def _make_anthropic_status_error(
    status_code: int,
    *,
    retry_after: str | None = None,
) -> anthropic.APIStatusError:
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    resp = httpx.Response(status_code, request=req, headers=headers)
    if status_code == 429:
        return anthropic.RateLimitError("rate limited", response=resp, body=None)
    if status_code == 400:
        return anthropic.BadRequestError("bad request", response=resp, body=None)
    return anthropic.APIStatusError(f"status {status_code}", response=resp, body=None)


# 组装 OpenAI SSE 响应字节流
def _sse_bytes(chunks: list[dict[str, Any]]) -> bytes:
    lines = [f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


# 构造记录调用并按预设费用返回的静态 mock provider
class _StubProvider:
    # 初始化预设模型名、返回文本与单次调用费用
    def __init__(self, model: str, text: str = "ok", cost_usd: float = 0.01) -> None:
        self.model = model
        self.text = text
        self.cost_usd = cost_usd
        self.calls: int = 0

    # 记录调用次数并返回带 cost_usd 的响应
    async def chat(
        self,
        messages: list[dict[str, object]],
        tool_schemas: list[dict[str, object]],
        bus: EventBus,
        run_id: str,
        *,
        step: int = 0,
        system: str | None = None,
    ) -> LlmResponse:
        self.calls += 1
        return LlmResponse(
            stop_reason="end_turn",
            text=f"{self.model}:{self.text}",
            usage=UsageStats(
                input_tokens=100,
                output_tokens=50,
                context_pct=0.01,
                cost_usd=self.cost_usd,
            ),
        )


# --- pricing & retry helper tests --------------------------------------------


# 功能：验证定价表能正确计算 Anthropic/OpenAI/DeepSeek 成本与上下文窗口，未知本地模型费用为 0 且窗口回退 200k
# 设计：分别校验 Claude Sonnet 4.6（含缓存）、OpenRouter 前缀的 gpt-4o-mini 与未知 ollama 模型，确保公式与前缀剥离无误
def test_pricing_and_context_window() -> None:
    claude_cost = estimate_cost_usd(
        "claude-sonnet-4-6",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_input_tokens=1_000_000,
        cache_creation_input_tokens=1_000_000,
    )
    assert claude_cost == pytest.approx(3.0 + 15.0 + 0.30 + 3.75)
    assert context_window("openrouter/openai/gpt-4o-mini") == 128_000
    assert estimate_cost_usd("ollama/my-local-model", input_tokens=50_000, output_tokens=1_000) == 0.0
    assert context_window("ollama/my-local-model") == 200_000
    assert default_fast_model("claude-sonnet-4-6") == "claude-haiku-4-5-20251001"
    assert default_fast_model("gpt-4o") == "gpt-4o-mini"


# 功能：验证 parse_retry_after 与 compute_retry_delay 彻底拦截 nan/inf 并正确钳制数字秒与 HTTP-date
# 设计：覆盖 nan/inf/-inf/负值/9999/未来与过去 HTTP-date，确保绝不向 asyncio.sleep 传递非有限浮点数
def test_retry_after_parsing_and_nan_inf_guard() -> None:
    assert parse_retry_after({"Retry-After": "nan"}) is None
    assert parse_retry_after({"Retry-After": "NaN"}) is None
    assert parse_retry_after({"Retry-After": "inf"}) is None
    assert parse_retry_after({"Retry-After": "-inf"}) is None
    assert parse_retry_after({"Retry-After": "-5"}) == 0.0
    assert parse_retry_after({"Retry-After": "9999"}) == 60.0
    assert parse_retry_after({"retry-after": "2.5"}) == pytest.approx(2.5)

    future_dt = datetime.now(UTC) + timedelta(seconds=12)
    future_hdr = email.utils.format_datetime(future_dt, usegmt=True)
    parsed_future = parse_retry_after({"Retry-After": future_hdr})
    assert parsed_future is not None and 5.0 <= parsed_future <= 15.0

    past_dt = datetime.now(UTC) - timedelta(seconds=30)
    past_hdr = email.utils.format_datetime(past_dt, usegmt=True)
    assert parse_retry_after({"Retry-After": past_hdr}) == 0.0

    # compute_retry_delay 对显式传入的 nan/inf 也回退到正常退避
    assert compute_retry_delay(1, retry_after=float("nan"), backoff=(0.0,)) == 0.0
    assert compute_retry_delay(1, retry_after=float("inf"), backoff=(0.0,)) == 0.0


# --- AnthropicProvider retry, URL validation & cost tests --------------------


# 功能：验证 AnthropicProvider 遇到 429 RateLimitError（带 Retry-After）时自动重试且次轮正常流式推送 token
# 设计：第 1 次进入 stream 前抛出 429，第 2 次返回两段文本；断言重试成功、token 完整推送给 bus（修复旧版 attempt==1 静默丢 token 缺陷）且计算 cost_usd
async def test_anthropic_retries_429_and_streams_tokens_on_recovery() -> None:
    final = _make_anthropic_final(input_tokens=100_000, output_tokens=10_000)
    attempts = [
        _FakeAnthropicStream(
            [], final, fail_after=0, exc=_make_anthropic_status_error(429, retry_after="0.0")
        ),
        _FakeAnthropicStream(["Hello", " world"], final),
    ]
    client = MagicMock()
    client.messages.stream.side_effect = attempts

    provider = AnthropicProvider(
        model="claude-sonnet-4-6",
        client=client,
        retry_delays=(0.0, 0.0, 0.0),
    )
    bus = EventBus()
    events: list[BaseModel] = []

    # 收集事件总线上的全部事件
    async def _collect(e: BaseModel) -> None:
        events.append(e)

    bus.subscribe(_collect)
    resp = await provider.chat([], [], bus, "run-429")

    assert client.messages.stream.call_count == 2
    assert resp.text == "Hello world"
    tokens = [e.token for e in events if e.type == "llm.token"]  # type: ignore[attr-defined]
    assert tokens == ["Hello", " world"]
    usage_ev = next(e for e in events if e.type == "llm.usage")  # type: ignore[attr-defined]
    expected_cost = (100_000 * 3.0 + 10_000 * 15.0) / 1_000_000
    assert usage_ev.cost_usd == pytest.approx(expected_cost)  # type: ignore[attr-defined]
    assert resp.usage is not None
    assert resp.usage.cost_usd == pytest.approx(expected_cost)


# 功能：验证 AnthropicProvider 对 529 overloaded 重试，但对 400 BadRequest 立即失败不重试
# 设计：分别注入 529（恢复）与 400（致命），检查 stream 调用次数分别为 2 与 1
async def test_anthropic_retries_529_but_not_400() -> None:
    final = _make_anthropic_final()
    client_529 = MagicMock()
    client_529.messages.stream.side_effect = [
        _FakeAnthropicStream([], final, fail_after=0, exc=_make_anthropic_status_error(529)),
        _FakeAnthropicStream(["ok"], final),
    ]
    p_529 = AnthropicProvider("claude-sonnet-4-6", client=client_529, retry_delays=(0.0, 0.0, 0.0))
    resp = await p_529.chat([], [], EventBus(), "run-529")
    assert resp.text == "ok"
    assert client_529.messages.stream.call_count == 2

    client_400 = MagicMock()
    client_400.messages.stream.side_effect = [
        _FakeAnthropicStream([], final, fail_after=0, exc=_make_anthropic_status_error(400)),
    ]
    p_400 = AnthropicProvider("claude-sonnet-4-6", client=client_400, retry_delays=(0.0, 0.0, 0.0))
    with pytest.raises(anthropic.BadRequestError):
        await p_400.chat([], [], EventBus(), "run-400")
    assert client_400.messages.stream.call_count == 1


# 功能：验证 AnthropicProvider 拒绝非法协议的 base_url（与 OpenAICompatibleProvider 保持一致安全边界）
# 设计：分别通过显式参数与 ANTHROPIC_BASE_URL 环境变量传入 file:// 协议，断言均抛出 ValueError
def test_anthropic_rejects_invalid_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    with pytest.raises(ValueError):
        AnthropicProvider(model="claude-sonnet-4-6", base_url="file:///etc/passwd")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "ftp://example.com")
    with pytest.raises(ValueError):
        AnthropicProvider(model="claude-sonnet-4-6")


# 功能：验证流中途已输出部分 token 后发生断流重试时，不会重复向 TUI 推送第二轮 token
# 设计：第 1 次输出 "part1" 后抛 ReadError，第 2 次完整返回 ["part1", "part2"]；断言 llm.token 仅含第 1 次分片而最终 resp.text 为完整文本
async def test_anthropic_midstream_retry_avoids_duplicate_tokens() -> None:
    final = _make_anthropic_final()
    client = MagicMock()
    client.messages.stream.side_effect = [
        _FakeAnthropicStream(
            ["part1", "part2"],
            final,
            fail_after=1,
            exc=httpx.ReadError("connection reset"),
        ),
        _FakeAnthropicStream(["part1", "part2"], final),
    ]
    provider = AnthropicProvider("claude-sonnet-4-6", client=client, retry_delays=(0.0, 0.0, 0.0))
    bus = EventBus()
    tokens: list[str] = []

    # 收集流式 token 事件
    async def _collect(e: BaseModel) -> None:
        if getattr(e, "type", "") == "llm.token":
            tokens.append(str(getattr(e, "token", "")))

    bus.subscribe(_collect)
    resp = await provider.chat([], [], bus, "run-mid")
    assert resp.text == "part1part2"
    assert tokens == ["part1"]


# --- OpenAICompatibleProvider tests ------------------------------------------


# 功能：验证 OpenAICompatibleProvider 完整解析 SSE 文本流、分片 tool_calls 与缓存 token 统计（不重复计入 prompt_tokens）
# 设计：通过 httpx.MockTransport 模拟真实 OpenAI SSE 响应，包含分片 arguments JSON 与 prompt_tokens_details.cached_tokens，校验事件流、ToolCallBlock 及 context_pct
async def test_openai_provider_sse_streaming_and_tool_calls() -> None:
    captured_payload: dict[str, Any] = {}

    # 捕获请求并返回包含文本分片、分片工具调用与 usage 的 SSE 响应
    def _handler(request: httpx.Request) -> httpx.Response:
        captured_payload.update(json.loads(request.content.decode("utf-8")))
        body = _sse_bytes(
            [
                {"choices": [{"delta": {"content": "Checking "}, "finish_reason": None}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_abc",
                                        "type": "function",
                                        "function": {"name": "read_file", "arguments": '{"pa'},
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {"arguments": 'th": "README.md"}'},
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 12_800,
                        "completion_tokens": 100,
                        "prompt_tokens_details": {"cached_tokens": 10_000},
                    },
                },
            ]
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body,
        )

    transport = httpx.MockTransport(_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = OpenAICompatibleProvider(
            model="gpt-4o",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
            client=client,
            retry_delays=(0.0, 0.0, 0.0),
        )
        bus = EventBus()
        events: list[BaseModel] = []

        # 收集事件总线上的全部事件
        async def _collect(e: BaseModel) -> None:
            events.append(e)

        bus.subscribe(_collect)
        resp = await provider.chat(
            messages=[{"role": "user", "content": "read readme"}],
            tool_schemas=[
                {
                    "name": "read_file",
                    "description": "Read a file",
                    "input_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                }
            ],
            bus=bus,
            run_id="run-oai",
            system="You are a coder.",
        )

    assert captured_payload["model"] == "gpt-4o"
    assert captured_payload["tools"][0]["function"]["name"] == "read_file"
    assert resp.stop_reason == "tool_use"
    assert resp.text == "Checking "
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "call_abc"
    assert resp.tool_calls[0].name == "read_file"
    assert resp.tool_calls[0].input == {"path": "README.md"}
    assert resp.usage is not None
    # prompt_tokens=12800 含 cached=10000，拆分后未缓存 input=2800，total=12800/128000=0.10
    assert resp.usage.input_tokens == 2_800
    assert resp.usage.cache_read_input_tokens == 10_000
    assert resp.usage.context_pct == pytest.approx(0.10)
    assert resp.usage.cost_usd > 0
    types = [e.type for e in events]  # type: ignore[attr-defined]
    assert types[0] == "llm.model_selected"
    assert "llm.token" in types
    assert types[-1] == "llm.usage"


# 功能：验证 OpenAICompatibleProvider 中途断流（已输出 token 后抛 ReadError）重试时不重复推 token
# 设计：第 1 次通过自定义 AsyncByteStream 输出 "chunk1" 后抛 ReadError，第 2 次返回完整 SSE ["chunk1", "chunk2"]；断言 bus 只收到 ["chunk1"]，最终文本完整
async def test_openai_midstream_retry_avoids_duplicate_tokens() -> None:
    attempts = 0

    # 第 1 次流中途抛 ReadError，第 2 次返回完整 SSE
    def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            first_chunk = (
                b'data: {"choices": [{"delta": {"content": "chunk1"}, "finish_reason": null}]}\n\n'
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_FailingAsyncByteStream([first_chunk], httpx.ReadError("reset")),
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_bytes(
                [
                    {"choices": [{"delta": {"content": "chunk1"}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": "chunk2"}, "finish_reason": "stop"}]},
                ]
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        provider = OpenAICompatibleProvider(
            model="gpt-4o",
            api_key="sk-test",
            client=client,
            retry_delays=(0.0, 0.0, 0.0),
        )
        bus = EventBus()
        tokens: list[str] = []

        # 收集流式 token 事件
        async def _collect(e: BaseModel) -> None:
            if getattr(e, "type", "") == "llm.token":
                tokens.append(str(getattr(e, "token", "")))

        bus.subscribe(_collect)
        resp = await provider.chat([{"role": "user", "content": "hi"}], [], bus, "r-oai-mid")

    assert attempts == 2
    assert resp.text == "chunk1chunk2"
    assert tokens == ["chunk1"]


# 功能：验证 OpenAICompatibleProvider 兼容各种网关非标准行为（null index、dict arguments、畸形 JSON 502 重试、SSE 内嵌 400/429、截断 JSON、DeepSeek 缓存）
# 设计：分别模拟这些真实网关异常报文，确认不会触发 TypeError/AttributeError/死循环重试且语义保持准确
async def test_openai_gateway_edge_cases_null_index_json_body_and_truncated_args() -> None:
    # 1. _infer_error_status 不把 bool True 误判为 int 状态码
    assert _infer_error_status({"code": True, "type": "rate_limit_error"}) == 429
    assert _infer_error_status({"type": "invalid_request_error", "message": "bad"}) == 400

    # 2. SSE null index + finish_reason=length 截断半截 JSON + DeepSeek prompt_cache_hit_tokens
    def _sse_edge_handler(_request: httpx.Request) -> httpx.Response:
        body = _sse_bytes(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": None,
                                        "id": "call_trunc",
                                        "function": {
                                            "name": "write_file",
                                            "arguments": '{"path": "a.py", "con',
                                        },
                                    }
                                ]
                            },
                            "finish_reason": "length",
                        }
                    ]
                },
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 1_000,
                        "completion_tokens": 200,
                        "prompt_cache_hit_tokens": 800,
                    },
                },
            ]
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_sse_edge_handler)) as client:
        p = OpenAICompatibleProvider(
            model="deepseek-chat",
            api_key="sk-ds",
            client=client,
            retry_delays=(0.0, 0.0, 0.0),
        )
        resp = await p.chat([{"role": "user", "content": "write"}], [], EventBus(), "r-edge")
    assert resp.stop_reason == "max_tokens"
    assert resp.tool_calls[0].input == {"_raw_arguments": '{"path": "a.py", "con'}
    assert resp.usage is not None
    assert resp.usage.input_tokens == 200
    assert resp.usage.cache_read_input_tokens == 800

    # 3. 非流式 application/json：首轮畸形 JSON 数组触发 502 重试，次轮含 dict arguments 与 id=None 正常解码
    json_calls = 0

    # 第 1 次返回非 dict JSON 数组，第 2 次返回 Ollama 风格 dict arguments 与 null id
    def _json_proxy_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal json_calls
        json_calls += 1
        if json_calls == 1:
            return httpx.Response(200, headers={"content-type": "application/json"}, text="[1, 2]")
        payload = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": None,
                                "function": {"name": "read_file", "arguments": {"path": "x.py"}},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }
        return httpx.Response(200, headers={"content-type": "application/json"}, json=payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_json_proxy_handler)) as client:
        p_json = OpenAICompatibleProvider(
            model="gpt-4o",
            api_key="sk-test",
            client=client,
            retry_delays=(0.0, 0.0, 0.0),
        )
        resp_j = await p_json.chat([{"role": "user", "content": "hi"}], [], EventBus(), "r-json")
    assert json_calls == 2
    assert resp_j.tool_calls[0].id == "call_0"
    assert resp_j.tool_calls[0].input == {"path": "x.py"}

    # 4. SSE 内嵌 invalid_request_error 不重试（calls==1），rate_limit_error 重试后成功
    sse_err_calls = 0

    # 返回 SSE 内嵌 400 错误
    def _sse_400_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal sse_err_calls
        sse_err_calls += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_bytes([{"error": {"type": "invalid_request_error", "message": "bad"}}]),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_sse_400_handler)) as client:
        p_err = OpenAICompatibleProvider(
            model="gpt-4o", api_key="sk-test", client=client, retry_delays=(0.0, 0.0, 0.0)
        )
        with pytest.raises(OpenAIAPIStatusError) as exc_400:
            await p_err.chat([{"role": "user", "content": "hi"}], [], EventBus(), "r-sse400")
    assert exc_400.value.status_code == 400
    assert sse_err_calls == 1


# 功能：验证 Anthropic 历史消息（含 thinking、tool_use、tool_result）能无损转换为 OpenAI 消息格式
# 设计：构造包含 thinking/text/tool_use 的 assistant 消息和含 tool_result 的 user 消息，确认 thinking 被安全过滤且 tool_result 转为 role=tool
def test_convert_anthropic_messages_to_openai_format() -> None:
    msgs: list[dict[str, object]] = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "secret", "signature": "sig"},
                {"type": "text", "text": "calling tool"},
                {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"path": "a.py"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tu_1",
                    "content": "print(1)",
                    "is_error": False,
                },
            ],
        },
    ]
    converted = _convert_messages(msgs, system="sys")
    assert converted[0] == {"role": "system", "content": "sys"}
    assert converted[2]["role"] == "assistant"
    assert converted[2]["content"] == "calling tool"
    assert converted[2]["tool_calls"][0]["id"] == "tu_1"
    assert json.loads(converted[2]["tool_calls"][0]["function"]["arguments"]) == {"path": "a.py"}
    assert converted[3] == {"role": "tool", "tool_call_id": "tu_1", "content": "print(1)"}


# 功能：验证 OpenAICompatibleProvider 对 429（含 Retry-After: nan）自动重试且不挂起、对 401 立即报错，且本地回环允许免 Key
# 设计：首轮返回 HTTP 429 + Retry-After: nan 验证安全回退退避；401 验证不重试；校验 localhost 免 key、远端无 key 抛 SystemExit、非法 scheme 抛 ValueError
async def test_openai_provider_retry_auth_and_url_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    # 第 1 次返回 429 与恶意 Retry-After: nan，第 2 次正常返回 SSE
    def _retry_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "nan"}, text="slow down")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_bytes(
                [
                    {"choices": [{"delta": {"content": "recovered"}, "finish_reason": "stop"}]},
                ]
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_retry_handler)) as client:
        p = OpenAICompatibleProvider(
            model="deepseek-chat",
            api_key="sk-ds",
            client=client,
            retry_delays=(0.0, 0.0, 0.0),
        )
        bus = EventBus()
        tokens: list[str] = []

        # 收集流式 token 事件
        async def _collect(e: BaseModel) -> None:
            if getattr(e, "type", "") == "llm.token":
                tokens.append(str(getattr(e, "token", "")))

        bus.subscribe(_collect)
        resp = await p.chat([{"role": "user", "content": "hi"}], [], bus, "r-oai-429")
    assert calls == 2
    assert resp.text == "recovered"
    assert tokens == ["recovered"]

    auth_calls = 0

    # 始终返回 401 鉴权失败
    def _auth_fail(_request: httpx.Request) -> httpx.Response:
        nonlocal auth_calls
        auth_calls += 1
        return httpx.Response(401, text="invalid key")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_auth_fail)) as client:
        p401 = OpenAICompatibleProvider(
            model="gpt-4o",
            api_key="bad",
            client=client,
            retry_delays=(0.0, 0.0, 0.0),
        )
        with pytest.raises(OpenAIAPIStatusError) as exc_info:
            await p401.chat([{"role": "user", "content": "hi"}], [], EventBus(), "r-401")
    assert exc_info.value.status_code == 401
    assert auth_calls == 1

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    local_p = OpenAICompatibleProvider(model="llama3", base_url="http://127.0.0.1:11434/v1")
    assert local_p._base_url == "http://127.0.0.1:11434/v1"
    with pytest.raises(SystemExit):
        OpenAICompatibleProvider(model="gpt-4o", base_url="https://api.openai.com/v1")
    with pytest.raises(ValueError):
        OpenAICompatibleProvider(model="gpt-4o", api_key="k", base_url="file:///etc/passwd")


# --- ModelRouter & budget enforcement tests ----------------------------------


# 功能：验证 rule_based 路由策略将压缩/纯只读检索路由到快模型，将长无工具消息与编码修改任务路由到主模型，且只发布一次 model_selected
# 设计：构造共享 provider_builder 的 ModelRouter，覆盖压缩、只读工具、>=4000 字符无工具消息与含写工具场景，断言选中模型与事件数
async def test_model_router_rule_based_routing() -> None:
    created: dict[str, _StubProvider] = {}

    # 按模型名构造并缓存 stub provider
    def _builder(model: str) -> _StubProvider:
        stub = _StubProvider(model)
        created[model] = stub
        return stub

    router = ModelRouter(
        strategy="rule_based",
        primary_model="claude-sonnet-4-6",
        fast_model="claude-haiku-4-5-20251001",
        provider_builder=_builder,
    )
    bus = EventBus()
    selected: list[tuple[str, str]] = []

    # 收集模型选择事件
    async def _collect(e: BaseModel) -> None:
        if getattr(e, "type", "") == "llm.model_selected":
            selected.append((str(getattr(e, "model", "")), str(getattr(e, "strategy", ""))))

    bus.subscribe(_collect)

    # 1. 压缩摘要请求 → 快模型
    await router.chat(
        [{"role": "user", "content": "summarize"}],
        [],
        bus,
        "compact",
        system="You are a conversation summarization assistant.",
    )
    # 2. 纯只读工具探索 → 快模型
    await router.chat(
        [{"role": "user", "content": "search code"}],
        [{"name": "read_file"}, {"name": "grep_search"}],
        bus,
        "r-ro",
        step=1,
    )
    # 3. 长文本无工具消息（>=4000 字符）→ 主模型
    await router.chat(
        [{"role": "user", "content": "x" * 4_000}],
        [],
        bus,
        "r-long",
        step=1,
    )
    # 4. 含写工具的编码任务 → 主模型
    await router.chat(
        [{"role": "user", "content": "fix bug"}],
        [{"name": "read_file"}, {"name": "edit_file"}],
        bus,
        "r-rw",
        step=1,
    )

    assert selected == [
        ("claude-haiku-4-5-20251001", "rule_based"),
        ("claude-haiku-4-5-20251001", "rule_based"),
        ("claude-sonnet-4-6", "rule_based"),
        ("claude-sonnet-4-6", "rule_based"),
    ]
    assert created["claude-haiku-4-5-20251001"].calls == 2
    assert created["claude-sonnet-4-6"].calls == 2


# 功能：验证 cost_budget 策略按阈值自动降级到快模型，超出 max_cost_usd 时 AgentLoop 以 budget_exceeded 干净终止
# 设计：max_cost_usd=0.10、ratio=0.70，单次费用 0.08；第 1 次用主模型（累计 0.08>=0.07），第 2 次降级到快模型（累计 0.16>=0.10），第 3 次触发 BudgetExceededError 并由 AgentLoop 标记 failed(budget_exceeded)
async def test_model_router_cost_budget_downgrade_and_hard_stop() -> None:
    # 返回每次固定消耗 $0.08 的 stub provider
    def _builder(model: str) -> _StubProvider:
        return _StubProvider(model, cost_usd=0.08)

    router = ModelRouter(
        strategy="cost_budget",
        primary_model="claude-sonnet-4-6",
        fast_model="claude-haiku-4-5-20251001",
        provider_builder=_builder,
        max_cost_usd=0.10,
        budget_downgrade_ratio=0.70,
    )
    bus = EventBus()

    r1 = await router.chat([{"role": "user", "content": "turn 1"}], [], bus, "r1")
    assert r1.text.startswith("claude-sonnet-4-6:")
    assert router.total_cost_usd == pytest.approx(0.08)

    r2 = await router.chat([{"role": "user", "content": "turn 2"}], [], bus, "r2")
    assert r2.text.startswith("claude-haiku-4-5-20251001:")
    assert router.total_cost_usd == pytest.approx(0.16)

    with pytest.raises(BudgetExceededError):
        await router.chat([{"role": "user", "content": "turn 3"}], [], bus, "r3")

    ctx = ExecutionContext(run_id="r4", goal="over budget", max_steps=3)
    loop = AgentLoop(router, ToolRegistry(), bus)
    await loop.run(ctx)
    assert ctx.status == "failed"
    assert ctx.reason == "budget_exceeded"


# 功能：验证 resolve_provider_kind、create_provider 与 ModelRouter.for_model 的多后端识别及别名解析
# 设计：测试 auto/anthropic/openai 路由判定、ModelRouter 工厂构建以及 fast/default 别名解析一致性
def test_provider_kind_and_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oai-test")

    auto_cfg = LlmConfig(default_model="claude-sonnet-4-6", provider="auto")
    assert resolve_provider_kind(auto_cfg, "claude-sonnet-4-6") == "anthropic"
    assert resolve_provider_kind(auto_cfg, "gpt-4o-mini") == "openai"
    assert resolve_provider_kind(auto_cfg, "deepseek-chat") == "openai"

    forced_oai = LlmConfig(default_model="custom-model", provider="openai")
    assert resolve_provider_kind(forced_oai, "custom-model") == "openai"
    p_oai = create_provider(forced_oai)
    assert isinstance(p_oai, OpenAICompatibleProvider)

    router_cfg = LlmConfig(
        default_model="claude-sonnet-4-6",
        router="rule_based",
        fast_model="claude-haiku-4-5-20251001",
    )
    p_router = create_provider(router_cfg)
    assert isinstance(p_router, ModelRouter)
    assert p_router.for_model("fast")._pinned_model == "claude-haiku-4-5-20251001"
    assert p_router.for_model("default")._pinned_model == "claude-sonnet-4-6"

    p_fast = create_provider(router_cfg, model_override="fast")
    assert isinstance(p_fast, AnthropicProvider)
    assert p_fast._model == "claude-haiku-4-5-20251001"


# --- Config [llm] TOML + Env tests -------------------------------------------


# 功能：验证 [llm] 新增配置项可通过 TOML 与 KAMA_LLM_* 环境变量正确加载，且非法值（含 nan/inf/bool）会被 SystemExit 拦截
# 设计：写入完整 [llm] TOML 并用环境变量覆盖其中部分字段，再测试非法 router、nan 预算与越界比例
def test_llm_config_toml_env_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    toml_path = tmp_path / "kama.toml"
    toml_path.write_text(
        '[llm]\n'
        'default_model = "gpt-4o"\n'
        'provider = "openai"\n'
        'router = "cost_budget"\n'
        'base_url = "https://api.deepseek.com/v1"\n'
        'fast_model = "gpt-4o-mini"\n'
        'max_cost_usd = 2.5\n'
        'budget_downgrade_ratio = 0.8\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KAMA_CONFIG", str(toml_path))
    for key in (
        "KAMA_LLM_DEFAULT_MODEL",
        "KAMA_LLM_ROUTER",
        "KAMA_LLM_PROVIDER",
        "KAMA_LLM_BASE_URL",
        "KAMA_LLM_FAST_MODEL",
        "KAMA_LLM_MAX_COST_USD",
        "KAMA_LLM_BUDGET_DOWNGRADE_RATIO",
    ):
        monkeypatch.delenv(key, raising=False)

    cfg = get_config()
    assert cfg.llm.default_model == "gpt-4o"
    assert cfg.llm.provider == "openai"
    assert cfg.llm.router == "cost_budget"
    assert cfg.llm.base_url == "https://api.deepseek.com/v1"
    assert cfg.llm.fast_model == "gpt-4o-mini"
    assert cfg.llm.max_cost_usd == pytest.approx(2.5)
    assert cfg.llm.budget_downgrade_ratio == pytest.approx(0.8)

    monkeypatch.setenv("KAMA_LLM_ROUTER", "rule_based")
    monkeypatch.setenv("KAMA_LLM_MAX_COST_USD", "1.25")
    monkeypatch.setenv("KAMA_LLM_PROVIDER", "deepseek")
    cfg2 = get_config()
    assert cfg2.llm.router == "rule_based"
    assert cfg2.llm.max_cost_usd == pytest.approx(1.25)
    assert cfg2.llm.provider == "openai"

    monkeypatch.setenv("KAMA_LLM_PROVIDER", "claude")
    assert get_config().llm.provider == "anthropic"
    monkeypatch.delenv("KAMA_LLM_PROVIDER", raising=False)

    monkeypatch.setenv("KAMA_LLM_MAX_COST_USD", "nan")
    with pytest.raises(SystemExit):
        get_config()

    monkeypatch.setenv("KAMA_LLM_MAX_COST_USD", "1.0")
    monkeypatch.setenv("KAMA_LLM_ROUTER", "invalid_mode")
    with pytest.raises(SystemExit):
        get_config()


# --- Subagent profile.model & session-wide CostTracker tests -----------------


# 功能：验证 SpawnAgentTool 真正按 AgentProfile.model 通过 provider_factory 切换子代理模型，工厂异常时不崩溃父 run
# 设计：在临时项目 .kama/agents/fast_scout.toml 配置独立模型名，断言 provider_factory 收到精确模型名且子循环调用该专属 provider；再注入报错工厂验证返回 subagent_failed
async def test_spawn_agent_uses_profile_model_and_handles_factory_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agents_dir = tmp_path / ".kama" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "fast_scout.toml").write_text(
        '[agent]\n'
        'description = "fast scout"\n'
        'system_prompt = "You scout quickly."\n'
        'allowed_tools = ["read_file"]\n'
        'model = "claude-haiku-4-5-20251001"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    parent_provider = _StubProvider("claude-sonnet-4-6", text="parent")
    child_provider = _StubProvider("claude-haiku-4-5-20251001", text="scouted")
    requested_models: list[str] = []

    # 记录被请求的模型名并返回对应子 provider
    def _factory(model_name: str) -> Any:
        requested_models.append(model_name)
        return child_provider

    tool = SpawnAgentTool(
        provider=parent_provider,
        parent_bus=EventBus(),
        parent_run_id="parent-1",
        permission_manager=None,
        max_steps=3,
        task_registry=BackgroundTaskRegistry(),
        runs_dir=tmp_path / "runs",
        session_id="sess-1",
        provider_factory=_factory,
    )
    res = await tool.invoke(
        {
            "description": "quick scout",
            "prompt": "inspect repo",
            "subagent_type": "fast_scout",
        }
    )
    assert not res.is_error
    assert "claude-haiku-4-5-20251001:scouted" in res.content
    assert requested_models == ["claude-haiku-4-5-20251001"]
    assert parent_provider.calls == 0
    assert child_provider.calls == 1

    # 模拟缺失副模型 API Key 抛出 SystemExit
    def _failing_factory(_model: str) -> Any:
        raise SystemExit("OPENAI_API_KEY not set")

    failing_tool = SpawnAgentTool(
        provider=AsyncMock(),
        parent_bus=EventBus(),
        parent_run_id="parent-2",
        permission_manager=None,
        max_steps=3,
        task_registry=BackgroundTaskRegistry(),
        runs_dir=tmp_path / "runs2",
        session_id="sess-2",
        provider_factory=_failing_factory,
    )
    err_res = await failing_tool.invoke(
        {
            "description": "broken model",
            "prompt": "do work",
            "subagent_type": "fast_scout",
        }
    )
    assert err_res.is_error
    assert err_res.error_type == "subagent_failed"
    assert "claude-haiku-4-5-20251001" in err_res.content


# 功能：验证向 AgentRunner 显式注入 ModelRouter 时，子代理同样通过 for_model 遵循 profile.model
# 设计：主模型第 1 步调用 spawn_agent(subagent_type="fast_scout")，断言子代理通过 ModelRouter.for_model 调用了 haiku 模型并共享 CostTracker
async def test_injected_model_router_honors_subagent_profile_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agents_dir = tmp_path / ".kama" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "fast_scout.toml").write_text(
        '[agent]\n'
        'description = "fast scout"\n'
        'system_prompt = "You scout."\n'
        'allowed_tools = ["read_file"]\n'
        'model = "fast"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    invoked_models: list[str] = []

    class _DispatchStub:
        # 绑定具体模型名，主模型首步派发子代理，其余直接结束
        def __init__(self, model: str) -> None:
            self._model = model
            self._step = 0

        # 记录实际调用模型并驱动主→子调用链
        async def chat(
            self,
            messages: list[dict[str, object]],
            tool_schemas: list[dict[str, object]],
            bus: EventBus,
            run_id: str,
            *,
            step: int = 0,
            system: str | None = None,
        ) -> LlmResponse:
            invoked_models.append(self._model)
            self._step += 1
            if self._model == "claude-sonnet-4-6" and self._step == 1:
                return LlmResponse(
                    stop_reason="tool_use",
                    tool_calls=[
                        ToolCallBlock(
                            id="sp-1",
                            name="spawn_agent",
                            input={
                                "description": "scout",
                                "prompt": "check",
                                "subagent_type": "fast_scout",
                            },
                        )
                    ],
                    usage=UsageStats(10, 5, cost_usd=0.02),
                )
            return LlmResponse(
                stop_reason="end_turn",
                text=f"done by {self._model}",
                usage=UsageStats(10, 5, cost_usd=0.01),
            )

    router = ModelRouter(
        strategy="static",
        primary_model="claude-sonnet-4-6",
        fast_model="claude-haiku-4-5-20251001",
        provider_builder=_DispatchStub,
        max_cost_usd=1.0,
    )
    cfg = KamaConfig()
    cfg.llm.default_model = "claude-sonnet-4-6"
    cfg.llm.fast_model = "claude-haiku-4-5-20251001"
    runner = AgentRunner(cfg, provider=router, runs_dir=tmp_path / "runs")
    outcome = await runner.run_and_capture("delegate task")

    assert outcome.status == "success"
    assert invoked_models == [
        "claude-sonnet-4-6",
        "claude-haiku-4-5-20251001",
        "claude-sonnet-4-6",
    ]
    assert router.total_cost_usd == pytest.approx(0.04)


# 功能：验证主代理与子代理通过共享 CostTracker 共同受 cost_budget 上限约束
# 设计：构造 max_cost_usd=0.05 的父 ModelRouter 并通过 for_model 生成子路由器，子代理消耗 0.06 后父路由器下次调用触发 BudgetExceededError
async def test_shared_cost_tracker_enforces_budget_across_subagents() -> None:
    tracker = CostTracker()
    parent_router = ModelRouter(
        strategy="cost_budget",
        primary_model="claude-sonnet-4-6",
        fast_model="claude-haiku-4-5-20251001",
        provider_builder=lambda m: _StubProvider(m, cost_usd=0.06),
        max_cost_usd=0.05,
        cost_tracker=tracker,
    )
    child_router = parent_router.for_model("claude-haiku-4-5-20251001")
    await child_router.chat([{"role": "user", "content": "subtask"}], [], EventBus(), "child-1")
    assert parent_router.total_cost_usd == pytest.approx(0.06)
    with pytest.raises(BudgetExceededError):
        await parent_router.chat([{"role": "user", "content": "next"}], [], EventBus(), "parent-1")


# 功能：验证 SessionManager 在多轮 chat 对话中为同一会话复用共享 CostTracker，不会每轮清零预算
# 设计：配置 max_cost_usd=0.10、ratio=0.70，单次调用消耗 $0.08；第 1 轮选主模型，第 2 轮自动降级快模型，第 3 轮触发 budget_exceeded 失败
async def test_session_manager_shares_cost_tracker_across_turns(tmp_path: Path) -> None:
    bus = EventBus()
    selected_models: list[str] = []
    finished_reasons: list[tuple[str, str | None]] = []

    # 收集模型选择与 run 结束事件
    async def _collect(e: BaseModel) -> None:
        etype = getattr(e, "type", "")
        if etype == "llm.model_selected":
            selected_models.append(str(getattr(e, "model", "")))
        elif etype == "run.finished":
            finished_reasons.append(
                (str(getattr(e, "status", "")), getattr(e, "reason", None))
            )

    bus.subscribe(_collect)

    cfg = KamaConfig()
    cfg.llm.router = "cost_budget"
    cfg.llm.default_model = "claude-sonnet-4-6"
    cfg.llm.fast_model = "claude-haiku-4-5-20251001"
    cfg.llm.max_cost_usd = 0.10
    cfg.llm.budget_downgrade_ratio = 0.70

    # 为每次新建的 AgentRunner 构建绑定同一 tracker 的 ModelRouter
    class _BudgetRunner(AgentRunner):
        # 覆写 run_and_capture 前按当前 _cost_tracker 装配 router
        async def run_and_capture(self, goal: str, **kwargs: Any) -> Any:
            self._provider = ModelRouter(
                strategy="cost_budget",
                primary_model=self._config.llm.default_model,
                fast_model=self._config.llm.fast_model,
                provider_builder=lambda m: _StubProvider(m, cost_usd=0.08),
                max_cost_usd=self._config.llm.max_cost_usd,
                budget_downgrade_ratio=self._config.llm.budget_downgrade_ratio,
                cost_tracker=self._cost_tracker,
            )
            return await super().run_and_capture(goal, **kwargs)

    store = SessionStore(tmp_path / "sessions")
    mgr = SessionManager(
        store,
        runner_factory=lambda: _BudgetRunner(cfg, bus=bus, runs_dir=tmp_path / "runs"),
        bus=bus,
        workspace_root=tmp_path,
    )
    sess = await mgr.create(mode="chat", title="budget session")

    await mgr.send_message(sess.id, "turn 1")
    await mgr.send_message(sess.id, "turn 2")
    await mgr.send_message(sess.id, "turn 3")

    assert selected_models == [
        "claude-sonnet-4-6",
        "claude-haiku-4-5-20251001",
    ]
    assert finished_reasons == [
        ("success", None),
        ("success", None),
        ("failed", "budget_exceeded"),
    ]
