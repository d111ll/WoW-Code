from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

import httpx

from kama_claude.core.bus.events import LlmModelSelectedEvent, LlmTokenEvent, LlmUsageEvent
from kama_claude.core.events.bus import EventBus
from kama_claude.core.llm._retry import (
    DEFAULT_RETRY_BACKOFF_S,
    MAX_STREAM_RETRIES,
    RETRYABLE_STATUS_CODES,
    compute_retry_delay,
    parse_retry_after,
    validate_base_url,
)
from kama_claude.core.llm.pricing import context_window, estimate_cost_usd
from kama_claude.core.llm.types import LlmResponse, ToolCallBlock, UsageStats

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "Use the available tools to complete the user's goal. "
    "When the goal is fully achieved, respond with a final answer and do not call any more tools."
)

log = logging.getLogger(__name__)


# 返回当前 UTC 时间的 ISO 8601 字符串
def _now() -> str:
    return datetime.now(UTC).isoformat()


# 判断 URL 是否指向本机回环地址（Ollama/vLLM 等本地服务允许免 API Key 访问）
def _is_loopback_url(base_url: str) -> bool:
    parsed = urlparse(base_url)
    return (parsed.hostname or "").lower() in _LOOPBACK_HOSTS


# 从 OpenAI 错误载荷解析等效 HTTP 状态码，区分可重试限流/服务端异常与不可重试客户端错误
def _infer_error_status(err: dict[str, Any]) -> int:
    raw_code = err.get("status_code")
    if raw_code is None:
        raw_code = err.get("code")
    if isinstance(raw_code, int) and not isinstance(raw_code, bool):
        return raw_code
    if isinstance(raw_code, str) and raw_code.isdigit():
        return int(raw_code)
    hint = f"{err.get('type', '')} {err.get('code', '')}".lower()
    if "rate_limit" in hint or "too_many_requests" in hint:
        return 429
    if "overload" in hint or "server_error" in hint or "internal" in hint:
        return 503
    return 400


class OpenAIAPIStatusError(RuntimeError):
    # 封装 OpenAI 兼容接口的非 2xx HTTP 错误，附带状态码与 Retry-After 信息
    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(f"OpenAI-compatible API error {status_code}: {message}")
        self.status_code = status_code
        self.retry_after = retry_after


# 从 tool_result 的 content 字段提取纯文本（兼容字符串与 Anthropic content block 列表）
def _extract_tool_result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


# 将内部 Anthropic 风格消息列表转换为 OpenAI Chat Completions 消息列表
def _convert_messages(
    messages: list[dict[str, object]],
    system: str | None,
) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = [
        {"role": "system", "content": system or _SYSTEM_PROMPT}
    ]
    for msg in messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        if role == "user":
            if isinstance(content, str):
                converted.append({"role": "user", "content": content})
            elif isinstance(content, list):
                text_parts: list[str] = []
                tool_msgs: list[dict[str, Any]] = []
                for block in content:
                    if not isinstance(block, dict):
                        text_parts.append(str(block))
                        continue
                    btype = block.get("type")
                    if btype == "tool_result":
                        tool_msgs.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(block.get("tool_use_id", "")),
                                "content": _extract_tool_result_text(block.get("content", "")),
                            }
                        )
                    elif btype == "text":
                        text_parts.append(str(block.get("text", "")))
                converted.extend(tool_msgs)
                if text_parts:
                    converted.append({"role": "user", "content": "\n".join(text_parts)})
                elif not tool_msgs:
                    converted.append({"role": "user", "content": ""})
            else:
                converted.append({"role": "user", "content": str(content)})
        elif role == "assistant":
            if isinstance(content, str):
                converted.append({"role": "assistant", "content": content})
            elif isinstance(content, list):
                text_parts = []
                tool_calls: list[dict[str, Any]] = []
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "text":
                        text_parts.append(str(block.get("text", "")))
                    elif btype == "tool_use":
                        raw_input = block.get("input", {})
                        args_json = (
                            json.dumps(raw_input, ensure_ascii=False)
                            if not isinstance(raw_input, str)
                            else raw_input
                        )
                        tool_calls.append(
                            {
                                "id": str(block.get("id", "")),
                                "type": "function",
                                "function": {
                                    "name": str(block.get("name", "")),
                                    "arguments": args_json,
                                },
                            }
                        )
                    # thinking / redacted_thinking 为 Anthropic 专有块，跨厂商切换时安全跳过
                out: dict[str, Any] = {
                    "role": "assistant",
                    "content": "".join(text_parts) if text_parts else (None if tool_calls else ""),
                }
                if tool_calls:
                    out["tool_calls"] = tool_calls
                converted.append(out)
            else:
                converted.append({"role": "assistant", "content": str(content)})
        else:
            converted.append({"role": role, "content": str(content)})
    return converted


# 将 Anthropic 工具 schema 列表转换为 OpenAI function tools 定义
def _convert_tools(tool_schemas: list[dict[str, object]]) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    for schema in tool_schemas:
        params = schema.get("input_schema") or {"type": "object", "properties": {}}
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": str(schema.get("name", "")),
                    "description": str(schema.get("description", "")),
                    "parameters": params,
                },
            }
        )
    return tools


# 将 OpenAI finish_reason 映射为内部 stop_reason（兼容带工具调用但返回 stop 的网关）
def _map_stop_reason(finish_reason: str | None, has_tool_calls: bool) -> str:
    if finish_reason == "tool_calls":
        return "tool_use"
    if finish_reason == "length":
        return "max_tokens"
    if has_tool_calls and finish_reason in (None, "stop"):
        return "tool_use"
    return "end_turn"


# 将流式增量拼接出的工具调用字典表解码为 ToolCallBlock 列表
def _finalize_tool_calls(
    accumulated: dict[int, dict[str, str]],
    stop_reason: str,
) -> list[ToolCallBlock]:
    blocks: list[ToolCallBlock] = []
    for idx in sorted(accumulated.keys()):
        item = accumulated[idx]
        raw_args = item.get("arguments", "")
        parsed: dict[str, object]
        if not raw_args.strip():
            parsed = {}
        else:
            try:
                loaded = json.loads(raw_args)
                parsed = loaded if isinstance(loaded, dict) else {"value": loaded}
            except json.JSONDecodeError:
                log.warning(
                    "failed to decode OpenAI tool arguments for %s: %r",
                    item.get("name", ""),
                    raw_args[:200],
                )
                parsed = {"_raw_arguments": raw_args} if stop_reason == "max_tokens" else {}
        blocks.append(
            ToolCallBlock(
                id=item.get("id") or f"call_{idx}",
                name=item.get("name", ""),
                input=parsed,
            )
        )
    return blocks


# 从 OpenAI / DeepSeek usage 字典提取未缓存输入、缓存命中、输出 token 与成本
def _extract_usage(model: str, raw_usage: dict[str, Any] | None) -> UsageStats:
    if not raw_usage:
        return UsageStats(input_tokens=0, output_tokens=0)
    prompt_tokens = int(raw_usage.get("prompt_tokens") or 0)
    output_tokens = int(raw_usage.get("completion_tokens") or 0)
    details = raw_usage.get("prompt_tokens_details")
    cached_from_details = (
        int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
    )
    cache_read = cached_from_details or int(raw_usage.get("prompt_cache_hit_tokens") or 0)
    cache_create = int(raw_usage.get("prompt_cache_creation_tokens") or 0)
    # OpenAI / DeepSeek 的 prompt_tokens 已包含 cached_tokens，拆分避免重复计费与重复统计上下文
    uncached_input = max(0, prompt_tokens - cache_read)
    total_input = uncached_input + cache_read + cache_create
    pct = total_input / context_window(model)
    cost = estimate_cost_usd(
        model,
        input_tokens=uncached_input,
        output_tokens=output_tokens,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_create,
    )
    return UsageStats(
        input_tokens=uncached_input,
        output_tokens=output_tokens,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_create,
        context_pct=pct,
        cost_usd=cost,
    )


class OpenAICompatibleProvider:
    # 初始化 OpenAI 兼容流式客户端，支持 OpenAI / DeepSeek / Qwen / OpenRouter / vLLM / Ollama
    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        client: httpx.AsyncClient | None = None,
        strategy: str = "static",
        emit_model_selected: bool = True,
        retry_delays: tuple[float, ...] | None = None,
        max_tokens: int = 8192,
    ) -> None:
        resolved_base = base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL
        self._base_url = validate_base_url(resolved_base)
        resolved_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        if client is None and not resolved_key and not _is_loopback_url(self._base_url):
            raise SystemExit("OPENAI_API_KEY not set")
        self._api_key = resolved_key
        self._client = client
        self._model = model
        self._strategy = strategy
        self._emit_model_selected = emit_model_selected
        self._retry_delays = (
            retry_delays if retry_delays is not None else DEFAULT_RETRY_BACKOFF_S
        )
        self._max_tokens = max_tokens

    # 流式调用 OpenAI 兼容 /chat/completions 接口，支持 SSE 工具调用拼接与 429/5xx 重试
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
        if self._emit_model_selected:
            await bus.publish(
                LlmModelSelectedEvent(
                    run_id=run_id,
                    model=self._model,
                    strategy=self._strategy,
                    ts=_now(),
                )
            )

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": _convert_messages(messages, system),
            "max_tokens": self._max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        openai_tools = _convert_tools(tool_schemas)
        if openai_tools:
            payload["tools"] = openai_tools

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        url = f"{self._base_url}/chat/completions"
        if self._client is not None:
            return await self._execute_with_retry(
                self._client, url, headers, payload, bus, run_id, step
            )

        timeout = httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)
        async with httpx.AsyncClient(timeout=timeout) as owned_client:
            return await self._execute_with_retry(
                owned_client, url, headers, payload, bus, run_id, step
            )

    # 执行带 429/5xx/网络抖动退避重试的流式请求，防止重试阶段重复推送已流出的 token
    async def _execute_with_retry(
        self,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        bus: EventBus,
        run_id: str,
        step: int,
    ) -> LlmResponse:
        emitted_any_token = False

        # 实时标记已向客户端流出过 token，确保流中途抛异常后重试不会重复推送
        def _mark_token_emitted() -> None:
            nonlocal emitted_any_token
            emitted_any_token = True

        for attempt in range(1, MAX_STREAM_RETRIES + 1):
            can_stream_tokens = not emitted_any_token
            text_parts: list[str] = []
            tool_acc: dict[int, dict[str, str]] = {}
            finish_reason: str | None = None
            raw_usage: dict[str, Any] | None = None
            try:
                async with client.stream("POST", url, headers=headers, json=payload) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", errors="replace")[:500]
                        raise OpenAIAPIStatusError(
                            resp.status_code,
                            body,
                            retry_after=parse_retry_after(resp.headers),
                        )

                    ctype = resp.headers.get("content-type", "").lower()
                    if "application/json" in ctype:
                        raw_body = await resp.aread()
                        try:
                            data = json.loads(raw_body.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                            snippet = raw_body.decode("utf-8", errors="replace")[:200]
                            raise OpenAIAPIStatusError(
                                502, f"invalid JSON response body: {snippet}"
                            ) from exc
                        if not isinstance(data, dict):
                            raise OpenAIAPIStatusError(
                                502, f"unexpected JSON payload type: {type(data).__name__}"
                            )
                        (
                            text_parts,
                            tool_acc,
                            finish_reason,
                            raw_usage,
                        ) = await self._consume_json_body(
                            data, bus, run_id, can_stream_tokens, _mark_token_emitted
                        )
                    else:
                        (
                            text_parts,
                            tool_acc,
                            finish_reason,
                            raw_usage,
                        ) = await self._consume_sse_stream(
                            resp, bus, run_id, can_stream_tokens, _mark_token_emitted
                        )
                break
            except OpenAIAPIStatusError as exc:
                if exc.status_code not in RETRYABLE_STATUS_CODES or attempt == MAX_STREAM_RETRIES:
                    log.error(
                        "openai stream failed status=%d attempt=%d/%d run_id=%s step=%d: %s",
                        exc.status_code,
                        attempt,
                        MAX_STREAM_RETRIES,
                        run_id,
                        step,
                        exc,
                    )
                    raise
                delay = compute_retry_delay(
                    attempt,
                    retry_after=exc.retry_after,
                    backoff=self._retry_delays,
                )
                log.warning(
                    "openai transient HTTP %d (attempt %d/%d) run_id=%s step=%d — retry in %.2fs",
                    exc.status_code,
                    attempt,
                    MAX_STREAM_RETRIES,
                    run_id,
                    step,
                    delay,
                )
                await asyncio.sleep(delay)
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                if attempt == MAX_STREAM_RETRIES:
                    log.error(
                        "openai stream transport failed after %d attempts run_id=%s step=%d: %s",
                        MAX_STREAM_RETRIES,
                        run_id,
                        step,
                        exc,
                    )
                    raise
                delay = compute_retry_delay(attempt, backoff=self._retry_delays)
                log.warning(
                    "openai stream dropped (attempt %d/%d) run_id=%s step=%d: %s — retry in %.2fs",
                    attempt,
                    MAX_STREAM_RETRIES,
                    run_id,
                    step,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)

        stop_reason = _map_stop_reason(finish_reason, has_tool_calls=bool(tool_acc))
        tool_calls = _finalize_tool_calls(tool_acc, stop_reason)
        usage_stats = _extract_usage(self._model, raw_usage)

        await bus.publish(
            LlmUsageEvent(
                run_id=run_id,
                input_tokens=usage_stats.input_tokens,
                output_tokens=usage_stats.output_tokens,
                cache_read_input_tokens=usage_stats.cache_read_input_tokens,
                cache_creation_input_tokens=usage_stats.cache_creation_input_tokens,
                context_pct=usage_stats.context_pct,
                cost_usd=usage_stats.cost_usd,
                ts=_now(),
            )
        )

        return LlmResponse(
            stop_reason=stop_reason,
            tool_calls=tool_calls,
            text="".join(text_parts),
            usage=usage_stats,
        )

    # 逐行解析 OpenAI SSE 响应流，推送文本 token 并聚合分片 tool_calls 与 usage
    async def _consume_sse_stream(
        self,
        resp: httpx.Response,
        bus: EventBus,
        run_id: str,
        can_stream_tokens: bool,
        on_token_emitted: Callable[[], None],
    ) -> tuple[list[str], dict[int, dict[str, str]], str | None, dict[str, Any] | None]:
        text_parts: list[str] = []
        tool_acc: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        raw_usage: dict[str, Any] | None = None

        async for raw_line in resp.aiter_lines():
            line = raw_line.strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(chunk, dict):
                continue
            if "error" in chunk and isinstance(chunk["error"], dict):
                err = chunk["error"]
                raise OpenAIAPIStatusError(
                    _infer_error_status(err), str(err.get("message", err))
                )
            if isinstance(chunk.get("usage"), dict):
                raw_usage = chunk["usage"]

            choices = chunk.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            choice = choices[0]
            if not isinstance(choice, dict):
                continue
            if choice.get("finish_reason") is not None:
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                continue
            content_delta = delta.get("content")
            if isinstance(content_delta, str) and content_delta:
                if can_stream_tokens:
                    await bus.publish(LlmTokenEvent(run_id=run_id, token=content_delta, ts=_now()))
                    on_token_emitted()
                text_parts.append(content_delta)
            tc_deltas = delta.get("tool_calls")
            if isinstance(tc_deltas, list):
                for tc in tc_deltas:
                    if not isinstance(tc, dict):
                        continue
                    raw_idx = tc.get("index")
                    idx = (
                        raw_idx
                        if isinstance(raw_idx, int) and not isinstance(raw_idx, bool)
                        else 0
                    )
                    slot = tool_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        slot["id"] = str(tc["id"])
                    fn = tc.get("function")
                    if isinstance(fn, dict):
                        if fn.get("name"):
                            slot["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            slot["arguments"] += str(fn["arguments"])

        return text_parts, tool_acc, finish_reason, raw_usage

    # 兼容非流式 application/json 响应（部分 OpenAI 代理会忽略 stream=true）
    async def _consume_json_body(
        self,
        data: dict[str, Any],
        bus: EventBus,
        run_id: str,
        can_stream_tokens: bool,
        on_token_emitted: Callable[[], None],
    ) -> tuple[list[str], dict[int, dict[str, str]], str | None, dict[str, Any] | None]:
        if "error" in data and isinstance(data["error"], dict):
            err = data["error"]
            raise OpenAIAPIStatusError(
                _infer_error_status(err), str(err.get("message", err))
            )
        text_parts: list[str] = []
        tool_acc: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        raw_usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
        choices = data.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            choice = choices[0]
            if choice.get("finish_reason") is not None:
                finish_reason = str(choice["finish_reason"])
            msg = choice.get("message")
            if isinstance(msg, dict):
                content = msg.get("content")
                if isinstance(content, str) and content:
                    if can_stream_tokens:
                        await bus.publish(LlmTokenEvent(run_id=run_id, token=content, ts=_now()))
                        on_token_emitted()
                    text_parts.append(content)
                tcs = msg.get("tool_calls")
                if isinstance(tcs, list):
                    for idx, tc in enumerate(tcs):
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function") or {}
                        raw_args = fn.get("arguments", "") if isinstance(fn, dict) else ""
                        args_str = (
                            json.dumps(raw_args, ensure_ascii=False)
                            if isinstance(raw_args, dict)
                            else str(raw_args or "")
                        )
                        tool_acc[idx] = {
                            "id": str(tc.get("id") or f"call_{idx}"),
                            "name": str(fn.get("name") or "") if isinstance(fn, dict) else "",
                            "arguments": args_str,
                        }
        return text_parts, tool_acc, finish_reason, raw_usage
