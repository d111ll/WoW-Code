from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from kama_claude.core.bus.events import (
    PermissionDeniedEvent,
    PermissionGrantedEvent,
    PermissionRequestedEvent,
    ToolCallFailedEvent,
    ToolCallFinishedEvent,
    ToolCallStartedEvent,
)
from kama_claude.core.events.bus import EventBus
from kama_claude.core.llm.types import ToolCallBlock
from kama_claude.core.tools.base import BaseTool, ToolResult
from kama_claude.core.tools.errors import RateLimitedError
from kama_claude.core.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from kama_claude.core.hooks.runner import HookRunner
    from kama_claude.core.permissions.manager import PermissionManager

_DEFAULT_TIMEOUT: float = 120.0
_MAX_RETRIES: int = 2
_RETRY_BASE_S: float = 2.0  # backoff base; tests can monkeypatch to 0
_ALWAYS_RETRYABLE: frozenset[str] = frozenset({"rate_limited"})
_IDEMPOTENT_RETRYABLE: frozenset[str] = frozenset({"runtime_error", "transient_error"})


# 返回当前 UTC 时间的 ISO 8601 字符串
def _now() -> str:
    return datetime.now(UTC).isoformat()


# 判断给定工具与错误分类是否允许自动重试（非幂等工具仅允许 rate_limited 重试）
def _should_retry(tool: BaseTool, error_class: str) -> bool:
    if error_class in _ALWAYS_RETRYABLE:
        return True
    return tool.idempotent and error_class in _IDEMPOTENT_RETRYABLE


# 发布 ToolCallFailedEvent 并返回对应 ToolResult
async def _fail(
    bus: EventBus,
    run_id: str,
    tool_call: ToolCallBlock,
    error_class: str,
    error_message: str,
    elapsed_ms: int,
    *,
    attempt: int = 1,
) -> ToolResult:
    await bus.publish(
        ToolCallFailedEvent(
            run_id=run_id,
            tool_use_id=tool_call.id,
            tool_name=tool_call.name,
            error_class=error_class,
            error_message=error_message,
            elapsed_ms=elapsed_ms,
            attempt=attempt,
            ts=_now(),
        )
    )
    return ToolResult(content=error_message, is_error=True, error_type=error_class)


# 校验参数、检查权限、限时调用工具、发布进度事件，失败时指数退避重试，返回 ToolResult（不抛异常）
async def invoke_tool(
    registry: ToolRegistry,
    tool_call: ToolCallBlock,
    bus: EventBus,
    run_id: str,
    timeout: float = _DEFAULT_TIMEOUT,
    *,
    permission_manager: PermissionManager | None = None,
    session_id: str = "",
    hook_runner: HookRunner | None = None,
) -> ToolResult:
    t0 = time.monotonic()

    await bus.publish(
        ToolCallStartedEvent(
            run_id=run_id,
            tool_use_id=tool_call.id,
            tool_name=tool_call.name,
            params=dict(tool_call.input),
            ts=_now(),
        )
    )

    # 计算从调用开始到现在的耗时（毫秒）
    def elapsed() -> int:
        return int((time.monotonic() - t0) * 1000)

    tool = registry.get(tool_call.name)
    if tool is None:
        if registry.is_deferred(tool_call.name):
            return await _fail(
                bus,
                run_id,
                tool_call,
                "runtime_error",
                f"tool '{tool_call.name}' is deferred; call "
                f"mcp_search_tools(query='{tool_call.name}') to inspect its schema "
                "and activate it first",
                elapsed(),
            )
        return await _fail(
            bus, run_id, tool_call,
            "runtime_error", f"unknown tool: {tool_call.name}", elapsed(),
        )

    if tool.params_model is not None:
        try:
            tool.params_model.model_validate(dict(tool_call.input))
        except ValidationError as exc:
            return await _fail(
                bus, run_id, tool_call,
                "schema_error", str(exc), elapsed(),
            )

    if hook_runner is not None:
        pre = await hook_runner.run_pre_tool_use(
            tool_call.name,
            dict(tool_call.input),
            tool_use_id=tool_call.id,
            run_id=run_id,
            session_id=session_id,
            bus=bus,
        )
        if pre.blocked:
            return await _fail(
                bus,
                run_id,
                tool_call,
                "hook_blocked",
                pre.reason or f"Blocked by PreToolUse hook for {tool_call.name}",
                elapsed(),
            )

    if permission_manager is not None:
        async def _emit_permission(raw: dict[str, Any]) -> None:
            await bus.publish(PermissionRequestedEvent(**raw, run_id=run_id))

        try:
            allowed, decision = await permission_manager.check_and_wait(
                tool_use_id=tool_call.id,
                tool_name=tool_call.name,
                params=dict(tool_call.input),
                session_id=session_id,
                event_emitter=_emit_permission,
            )
        except asyncio.CancelledError:
            await bus.publish(
                PermissionDeniedEvent(
                    run_id=run_id,
                    tool_use_id=tool_call.id,
                    decision="cancelled",
                    ts=_now(),
                )
            )
            raise
        if allowed:
            if decision not in ("auto_allow",):
                await bus.publish(
                    PermissionGrantedEvent(
                        run_id=run_id,
                        tool_use_id=tool_call.id,
                        decision=decision,
                        ts=_now(),
                    )
                )
        else:
            if decision != "auto_deny":
                await bus.publish(
                    PermissionDeniedEvent(
                        run_id=run_id,
                        tool_use_id=tool_call.id,
                        decision=decision,
                        ts=_now(),
                    )
                )
            return await _fail(
                bus, run_id, tool_call,
                "permission_denied",
                "Permission denied by user. You may not execute this command. "
                "Try an alternative approach or ask the user what to do.",
                elapsed(),
            )

    eff_timeout = tool.effective_timeout(dict(tool_call.input), timeout)
    succeeded_result: ToolResult | None = None
    succeeded_attempt = 1

    for attempt in range(1, _MAX_RETRIES + 2):
        error_class: str | None = None
        error_message: str | None = None

        try:
            result = await asyncio.wait_for(
                tool.invoke(dict(tool_call.input)), timeout=eff_timeout
            )
            ms = elapsed()

            if result.is_error:
                error_class = result.error_type or "runtime_error"
                error_message = result.content
            else:
                succeeded_result = result
                succeeded_attempt = attempt
                break

        except RateLimitedError as exc:
            error_class = "rate_limited"
            error_message = str(exc)
        except TimeoutError:
            return await _fail(
                bus, run_id, tool_call,
                "timeout", f"tool timed out after {eff_timeout}s", elapsed(),
                attempt=attempt,
            )
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError) as exc:
            error_class = "not_found"
            error_message = str(exc)
        except PermissionError as exc:
            error_class = "permission_error"
            error_message = str(exc)
        except KeyError as exc:
            error_class = "schema_error"
            error_message = f"missing required parameter: {exc}"
        except ValueError as exc:
            error_class = "validation_error"
            error_message = str(exc)
        except Exception as exc:
            error_class = "runtime_error"
            error_message = str(exc)

        assert error_class is not None and error_message is not None
        ms = elapsed()

        if _should_retry(tool, error_class) and attempt <= _MAX_RETRIES:
            await bus.publish(
                ToolCallFailedEvent(
                    run_id=run_id,
                    tool_use_id=tool_call.id,
                    tool_name=tool_call.name,
                    error_class=error_class,
                    error_message=error_message,
                    elapsed_ms=ms,
                    attempt=attempt,
                    ts=_now(),
                )
            )
            await asyncio.sleep(_RETRY_BASE_S * (2 ** (attempt - 1)))
            continue

        return await _fail(
            bus, run_id, tool_call,
            error_class, error_message, ms,
            attempt=attempt,
        )

    if succeeded_result is not None:
        final_output = succeeded_result.content
        # PostToolUse 放在重试循环之外，避免钩子异常或阻断误触发幂等工具重复执行
        if hook_runner is not None:
            post = await hook_runner.run_post_tool_use(
                tool_call.name,
                dict(tool_call.input),
                tool_use_id=tool_call.id,
                run_id=run_id,
                session_id=session_id,
                output=final_output,
                is_error=False,
                bus=bus,
            )
            if post.feedback:
                final_output = (
                    f"{final_output}\n\n{post.feedback}".strip()
                    if final_output
                    else post.feedback
                )
            if post.blocked:
                return await _fail(
                    bus,
                    run_id,
                    tool_call,
                    "hook_blocked",
                    final_output or post.reason or "Blocked by PostToolUse hook",
                    elapsed(),
                    attempt=succeeded_attempt,
                )
        await bus.publish(
            ToolCallFinishedEvent(
                run_id=run_id,
                tool_use_id=tool_call.id,
                tool_name=tool_call.name,
                elapsed_ms=elapsed(),
                output=final_output,
                ts=_now(),
            )
        )
        return ToolResult(content=final_output)

    # unreachable, but keeps mypy happy
    return ToolResult(content="internal error", is_error=True, error_type="runtime_error")
