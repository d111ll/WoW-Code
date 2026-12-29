from __future__ import annotations

import asyncio
import logging
import os
from datetime import UTC, datetime
from typing import Any

import anthropic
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

log = logging.getLogger(__name__)


# 返回指定模型的最大 context window token 数
def _context_window(model: str) -> int:
    return context_window(model)


_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "Use the available tools to complete the user's goal. "
    "When the goal is fully achieved, respond with a final answer and do not call any more tools."
)


_CACHEABLE_BLOCK_TYPES = frozenset({"text", "tool_result", "image", "document"})


# 判断消息内容块是否支持附加 Anthropic cache_control（排除空文本与 thinking 块）
def _is_cacheable_block(block: object) -> bool:
    if not isinstance(block, dict):
        return False
    btype = block.get("type")
    if btype not in _CACHEABLE_BLOCK_TYPES:
        return False
    if btype == "text":
        text = block.get("text")
        return isinstance(text, str) and bool(text.strip())
    return True


# 深剥离单条消息内已有的 cache_control 字段，确保全请求缓存断点总数不超 Anthropic 4 个上限
def _strip_message_cache_control(msg: dict[str, object]) -> dict[str, object]:
    content = msg.get("content")
    if not isinstance(content, list):
        return dict(msg)
    cleaned: list[object] = []
    changed = False
    for block in content:
        if isinstance(block, dict) and "cache_control" in block:
            copied = {k: v for k, v in block.items() if k != "cache_control"}
            cleaned.append(copied)
            changed = True
        else:
            cleaned.append(block)
    if not changed:
        return dict(msg)
    return {**msg, "content": cleaned}


# 为最近至多 max_breakpoints 条可缓存 user 消息挂载滑动 Prompt Caching 断点，不修改原消息列表
def _apply_sliding_cache_control(
    messages: list[dict[str, object]],
    *,
    max_breakpoints: int = 2,
) -> list[dict[str, object]]:
    if not messages:
        return []

    result = [_strip_message_cache_control(m) for m in messages]
    if max_breakpoints <= 0:
        return result
    placed = 0
    for idx in range(len(result) - 1, -1, -1):
        if placed >= max_breakpoints:
            break
        msg = result[idx]
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            if not content.strip():
                continue
            result[idx] = {
                **msg,
                "content": [
                    {
                        "type": "text",
                        "text": content,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            }
            placed += 1
        elif isinstance(content, list):
            target_bidx: int | None = None
            for bidx in range(len(content) - 1, -1, -1):
                if _is_cacheable_block(content[bidx]):
                    target_bidx = bidx
                    break
            if target_bidx is None:
                continue
            new_blocks = list(content)
            target_block = dict(new_blocks[target_bidx])
            target_block["cache_control"] = {"type": "ephemeral"}
            new_blocks[target_bidx] = target_block
            result[idx] = {**msg, "content": new_blocks}
            placed += 1
    return result


# 返回当前 UTC 时间的 ISO 8601 字符串
def _now() -> str:
    return datetime.now(UTC).isoformat()


class AnthropicProvider:
    # 初始化 Anthropic 客户端；client 可在测试时注入以跳过 API key 检查
    def __init__(
        self,
        model: str,
        client: Any = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        strategy: str = "static",
        emit_model_selected: bool = True,
        retry_delays: tuple[float, ...] | None = None,
    ) -> None:
        if client is None:
            resolved_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY")
            if not resolved_key:
                raise SystemExit("ANTHROPIC_API_KEY not set")
            resolved_url = base_url or os.environ.get("ANTHROPIC_BASE_URL") or None
            client_kwargs: dict[str, Any] = {"api_key": resolved_key}
            if resolved_url:
                client_kwargs["base_url"] = validate_base_url(resolved_url)
            self._client: Any = anthropic.AsyncAnthropic(**client_kwargs)
        else:
            if base_url:
                validate_base_url(base_url)
            self._client = client
        self._model = model
        self._strategy = strategy
        self._emit_model_selected = emit_model_selected
        self._retry_delays = (
            retry_delays if retry_delays is not None else DEFAULT_RETRY_BACKOFF_S
        )

    # 流式调用 Anthropic API，逐 token 发布事件并返回 LlmResponse；429/5xx/网络中断自动重试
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

        system_text = (system or "").strip() or _SYSTEM_PROMPT
        system_blocks: list[dict[str, object]] = [
            {
                "type": "text",
                "text": system_text,
                "cache_control": {"type": "ephemeral"},
            },
        ]

        tools: list[dict[str, object]] = list(tool_schemas)
        if tools:
            last = dict(tools[-1])
            last["cache_control"] = {"type": "ephemeral"}
            tools = tools[:-1] + [last]

        kwargs: dict[str, object] = {
            "model": self._model,
            "max_tokens": 8192,
            "system": system_blocks,
            "messages": _apply_sliding_cache_control(messages, max_breakpoints=2),
        }
        if tools:
            kwargs["tools"] = tools

        text_parts: list[str] = []
        final_message: Any = None
        emitted_any_token = False

        for attempt in range(1, MAX_STREAM_RETRIES + 1):
            can_stream_tokens = not emitted_any_token
            text_parts = []
            try:
                async with self._client.messages.stream(**kwargs) as stream:
                    async for text in stream.text_stream:
                        # 若此前尚未输出任何 token（如首轮 429 重试），则正常流式输出避免界面空白
                        if can_stream_tokens:
                            await bus.publish(LlmTokenEvent(run_id=run_id, token=text, ts=_now()))
                            emitted_any_token = True
                        text_parts.append(text)
                    final_message = await stream.get_final_message()
                break
            except anthropic.APIStatusError as exc:
                if exc.status_code not in RETRYABLE_STATUS_CODES or attempt == MAX_STREAM_RETRIES:
                    log.error(
                        "anthropic API error status=%d attempt=%d/%d run_id=%s step=%d: %s",
                        exc.status_code,
                        attempt,
                        MAX_STREAM_RETRIES,
                        run_id,
                        step,
                        exc,
                    )
                    raise
                headers = getattr(getattr(exc, "response", None), "headers", None)
                delay = compute_retry_delay(
                    attempt,
                    retry_after=parse_retry_after(headers),
                    backoff=self._retry_delays,
                )
                log.warning(
                    "anthropic HTTP %d (attempt %d/%d) run_id=%s step=%d — retry in %.2fs",
                    exc.status_code,
                    attempt,
                    MAX_STREAM_RETRIES,
                    run_id,
                    step,
                    delay,
                )
                await asyncio.sleep(delay)
            except (
                httpx.RemoteProtocolError,
                httpx.ReadError,
                httpx.ConnectError,
                httpx.TimeoutException,
                anthropic.APIConnectionError,
                anthropic.APITimeoutError,
            ) as exc:
                if attempt == MAX_STREAM_RETRIES:
                    log.error(
                        "stream failed after %d attempts run_id=%s step=%d: %s",
                        MAX_STREAM_RETRIES,
                        run_id,
                        step,
                        exc,
                    )
                    raise
                delay = compute_retry_delay(attempt, backoff=self._retry_delays)
                log.warning(
                    "stream dropped (attempt %d/%d) run_id=%s step=%d: %s — retrying in %.2fs",
                    attempt,
                    MAX_STREAM_RETRIES,
                    run_id,
                    step,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)

        assert final_message is not None

        usage = final_message.usage
        cache_read: int = getattr(usage, "cache_read_input_tokens", 0) or 0
        cache_create: int = getattr(usage, "cache_creation_input_tokens", 0) or 0
        total_input = usage.input_tokens + cache_read + cache_create
        context_pct = total_input / _context_window(self._model)
        cost_usd = estimate_cost_usd(
            self._model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=cache_create,
        )

        await bus.publish(
            LlmUsageEvent(
                run_id=run_id,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_input_tokens=cache_read,
                cache_creation_input_tokens=cache_create,
                context_pct=context_pct,
                cost_usd=cost_usd,
                ts=_now(),
            )
        )

        tool_calls: list[ToolCallBlock] = []
        thinking_blocks: list[dict[str, object]] = []
        for block in final_message.content:
            if block.type == "tool_use":
                tool_calls.append(
                    ToolCallBlock(id=block.id, name=block.name, input=dict(block.input))
                )
            elif block.type == "thinking":
                # thinking blocks must be passed back verbatim in subsequent requests
                thinking_blocks.append(
                    {
                        "type": "thinking",
                        "thinking": block.thinking,
                        "signature": block.signature,
                    }
                )
            elif block.type == "redacted_thinking":
                thinking_blocks.append(
                    {"type": "redacted_thinking", "data": block.data}
                )

        return LlmResponse(
            stop_reason=final_message.stop_reason or "end_turn",
            tool_calls=tool_calls,
            text="".join(text_parts),
            thinking_blocks=thinking_blocks,
            usage=UsageStats(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_input_tokens=cache_read,
                cache_creation_input_tokens=cache_create,
                context_pct=context_pct,
                cost_usd=cost_usd,
            ),
        )
