from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from kama_claude.core.bus.events import StepFinishedEvent, StepStartedEvent
from kama_claude.core.compact.budget import (
    OBS_MASK_KEEP_RECENT,
    OBS_MASK_THRESHOLD,
    mask_old_observations,
    tool_result_turn_indices,
    truncate_tool_results,
)
from kama_claude.core.context import ExecutionContext
from kama_claude.core.events.bus import EventBus
from kama_claude.core.llm.base import LLMProvider
from kama_claude.core.llm.router import BudgetExceededError
from kama_claude.core.permissions.policy import is_file_tool_outside_cwd
from kama_claude.core.tools.base import ToolResult
from kama_claude.core.tools.invocation import invoke_tool
from kama_claude.core.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from kama_claude.core.compact.compactor import Compactor
    from kama_claude.core.hooks.runner import HookRunner
    from kama_claude.core.llm.types import ToolCallBlock
    from kama_claude.core.permissions.manager import PermissionManager

_DEFAULT_MAX_PARALLEL_TOOLS = 8
STOP_HOOK_PROMPT_PREFIX = "Completion was blocked by a Stop hook."


log = logging.getLogger(__name__)


# 返回当前 UTC 时间的 ISO 8601 字符串
def _now() -> str:
    return datetime.now(UTC).isoformat()


# 判断单个工具调用是否可安全纳入只读并发批次（只读、不越界、免审批且未挂载工具级 Hook）
def _is_parallel_safe(
    tc: ToolCallBlock,
    registry: ToolRegistry,
    *,
    permission_manager: PermissionManager | None = None,
    session_id: str = "",
    hook_runner: HookRunner | None = None,
) -> bool:
    tool = registry.get(tc.name)
    if tool is None or not getattr(tool, "read_only", False):
        return False
    params = dict(tc.input)
    if is_file_tool_outside_cwd(tc.name, params):
        return False
    if permission_manager is not None and not permission_manager.is_auto_allowed(
        tc.name, params, session_id
    ):
        return False
    if hook_runner is not None and (
        hook_runner.has_hooks_for("PreToolUse", tc.name)
        or hook_runner.has_hooks_for("PostToolUse", tc.name)
    ):
        return False
    return True


# 将同一步的 tool_calls 切分为连续只读并行批次与有序写/审批单步批次，保持因果顺序
def _partition_tool_calls(
    tool_calls: list[ToolCallBlock],
    registry: ToolRegistry,
    *,
    permission_manager: PermissionManager | None = None,
    session_id: str = "",
    hook_runner: HookRunner | None = None,
) -> list[tuple[bool, list[ToolCallBlock]]]:
    batches: list[tuple[bool, list[ToolCallBlock]]] = []
    for tc in tool_calls:
        if _is_parallel_safe(
            tc,
            registry,
            permission_manager=permission_manager,
            session_id=session_id,
            hook_runner=hook_runner,
        ):
            if batches and batches[-1][0]:
                batches[-1][1].append(tc)
            else:
                batches.append((True, [tc]))
        else:
            batches.append((False, [tc]))
    return batches


class AgentLoop:
    # 初始化循环所需依赖：LLM provider、工具注册表、事件总线、权限/压缩器及工具输出截断参数
    def __init__(
        self,
        provider: LLMProvider,
        registry: ToolRegistry,
        bus: EventBus,
        *,
        permission_manager: PermissionManager | None = None,
        compactor: Compactor | None = None,
        compact_threshold: float = 0.80,
        session_id: str = "",
        tool_result_limit: int = 0,
        tool_result_keep: int = 0,
        mask_keep_recent: int = OBS_MASK_KEEP_RECENT,
        mask_threshold: int = OBS_MASK_THRESHOLD,
        artifacts_dir: Path | None = None,
        mask_batch_size: int = 2,
        max_parallel_tools: int = _DEFAULT_MAX_PARALLEL_TOOLS,
        hook_runner: HookRunner | None = None,
        max_stop_hook_retries: int = 3,
    ) -> None:
        self._provider = provider
        self._registry = registry
        self._bus = bus
        self._permission_manager = permission_manager
        self._compactor = compactor
        self._compact_threshold = compact_threshold
        self._session_id = session_id
        self._tool_result_limit = tool_result_limit
        self._tool_result_keep = tool_result_keep
        self._mask_keep_recent = mask_keep_recent
        self._mask_threshold = mask_threshold
        self._artifacts_dir = artifacts_dir
        self._mask_batch_size = max(1, mask_batch_size)
        self._max_parallel_tools = max(1, max_parallel_tools)
        self._hook_runner = hook_runner
        self._max_stop_hook_retries = max(0, max_stop_hook_retries)

    # 按并发安全分区执行工具调用：只读批次受信号量并发执行，写/越界串行，按原序回填结果
    async def _execute_tool_calls(
        self,
        tool_calls: list[ToolCallBlock],
        context: ExecutionContext,
    ) -> None:
        batches = _partition_tool_calls(
            tool_calls,
            self._registry,
            permission_manager=self._permission_manager,
            session_id=self._session_id,
            hook_runner=self._hook_runner,
        )
        for is_parallel, batch in batches:
            if not is_parallel or len(batch) == 1:
                for tc in batch:
                    result = await invoke_tool(
                        self._registry,
                        tc,
                        self._bus,
                        context.run_id,
                        permission_manager=self._permission_manager,
                        session_id=self._session_id,
                        hook_runner=self._hook_runner,
                    )
                    context.add_tool_result(tc.id, result.content, is_error=result.is_error)
                continue

            sem = asyncio.Semaphore(self._max_parallel_tools)

            # 在并发上限保护下执行单个只读工具调用
            async def _run_one(tc: ToolCallBlock) -> ToolResult:
                async with sem:
                    return await invoke_tool(
                        self._registry,
                        tc,
                        self._bus,
                        context.run_id,
                        permission_manager=self._permission_manager,
                        session_id=self._session_id,
                        hook_runner=self._hook_runner,
                    )

            tasks = [asyncio.create_task(_run_one(tc)) for tc in batch]
            try:
                results = await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            for tc, result in zip(batch, results, strict=True):
                context.add_tool_result(tc.id, result.content, is_error=result.is_error)

    # 驱动 plan→act→observe 循环直到上下文终止；CancelledError 向上传播
    async def run(self, context: ExecutionContext) -> None:
        masked_upto_idx = 0
        stop_hook_blocks = 0
        while not context.is_done():
            context.step += 1
            await self._bus.publish(
                StepStartedEvent(run_id=context.run_id, step=context.step, ts=_now())
            )

            # [plan] call LLM — API errors terminate the run
            messages_for_llm = context.messages
            if self._mask_keep_recent > 0 and self._mask_threshold > 0:
                tr_indices = tool_result_turn_indices(messages_for_llm)
                if len(tr_indices) > self._mask_keep_recent:
                    eligible = tr_indices[: -self._mask_keep_recent]
                    unmasked_eligible = [i for i in eligible if i >= masked_upto_idx]
                    # 批处理推进遮蔽游标，避免每步改动前缀导致 Anthropic Prompt Cache 失效
                    if len(unmasked_eligible) >= self._mask_batch_size:
                        masked_upto_idx = eligible[-1] + 1
                if masked_upto_idx > 0:
                    messages_for_llm = mask_old_observations(
                        messages_for_llm,
                        keep_recent_turns=self._mask_keep_recent,
                        mask_threshold=self._mask_threshold,
                        artifacts_dir=self._artifacts_dir,
                        mask_upto_index=masked_upto_idx,
                    )
            if self._tool_result_limit > 0:
                keep = (
                    min(self._tool_result_keep, self._tool_result_limit)
                    if self._tool_result_keep > 0
                    else self._tool_result_limit // 2
                )
                messages_for_llm = truncate_tool_results(
                    messages_for_llm, limit=self._tool_result_limit, keep=keep
                )
            try:
                response = await self._provider.chat(
                    messages=messages_for_llm,
                    tool_schemas=self._registry.tool_schemas(),
                    bus=self._bus,
                    run_id=context.run_id,
                    step=context.step,
                    system=context.system_prompt(
                        "You are a helpful AI assistant. "
                        "Use the available tools to complete the user's goal. "
                        "When the goal is fully achieved, respond with a final answer "
                        "and do not call any more tools."
                    ),
                )
            except asyncio.CancelledError:
                context.mark_failed("cancelled")
                raise
            except BudgetExceededError as exc:
                log.warning(
                    "LLM cost budget exceeded run_id=%s step=%d: %s",
                    context.run_id,
                    context.step,
                    exc,
                )
                context.mark_failed("budget_exceeded")
                break
            except Exception:
                logging.getLogger(__name__).exception(
                    "LLM call failed run_id=%s step=%d", context.run_id, context.step
                )
                context.mark_failed("llm_error")
                break

            # [observe] append assistant content blocks to context
            # thinking blocks must come first and be preserved verbatim for extended thinking mode
            blocks: list[dict[str, object]] = list(response.thinking_blocks)
            if response.text:
                blocks.append({"type": "text", "text": response.text})
            for tc in response.tool_calls:
                blocks.append(
                    {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.input}
                )
            context.add_assistant_message(blocks)

            # [act] execute each requested tool; errors become tool results so loop continues
            if response.stop_reason == "tool_use":
                try:
                    await self._execute_tool_calls(response.tool_calls, context)
                except asyncio.CancelledError:
                    context.mark_failed("cancelled")
                    raise
            elif response.stop_reason == "max_tokens" and response.tool_calls:
                # Output token limit hit mid-tool-call; input is incomplete.
                # Add synthetic error results so the conversation stays balanced.
                for tc in response.tool_calls:
                    context.add_tool_result(
                        tc.id,
                        "Error: output token limit reached before this tool call could be "
                        "completed. Please break the task into smaller steps and try again.",
                        is_error=True,
                    )

            # Termination check — end_turn wins over max_steps unless blocked by a Stop hook
            if response.stop_reason == "end_turn":
                stop_blocked = False
                if self._hook_runner is not None and self._hook_runner.has_hooks_for("Stop"):
                    try:
                        stop_outcome = await self._hook_runner.run_stop(
                            run_id=context.run_id,
                            session_id=self._session_id,
                            goal=context.goal,
                            result=response.text or "",
                            step=context.step,
                            bus=self._bus,
                        )
                    except asyncio.CancelledError:
                        if not context.is_done():
                            context.mark_failed("cancelled")
                        raise
                    if stop_outcome.blocked:
                        stop_blocked = True
                        stop_hook_blocks += 1
                        if (
                            stop_hook_blocks <= self._max_stop_hook_retries
                            and context.step < context.max_steps
                        ):
                            detail = stop_outcome.feedback or stop_outcome.reason
                            context.messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        f"{STOP_HOOK_PROMPT_PREFIX} "
                                        "Fix the reported issues before finishing:\n\n"
                                        f"{detail}"
                                    ),
                                }
                            )
                        else:
                            context.result = response.text or ""
                            context.mark_failed("stop_hook_blocked")
                if not stop_blocked:
                    context.result = response.text or ""
                    context.mark_success()
            elif context.step >= context.max_steps:
                context.mark_failed("exceeded_max_steps")

            # 工具结果追加完毕（messages 末尾为 user）后检查压缩，仅在 run 继续时触发
            # continue_in_loop=True 确保压缩后以 user 消息结尾，满足下一轮 LLM 请求约束
            if (
                not context.is_done()
                and response.stop_reason == "tool_use"
                and self._compactor is not None
                and self._compact_threshold > 0
                and response.usage is not None
                and response.usage.context_pct >= self._compact_threshold
            ):
                try:
                    compact_res = await self._compactor.compact(
                        context, self._provider, continue_in_loop=True
                    )
                except asyncio.CancelledError:
                    if not context.is_done():
                        context.mark_failed("cancelled")
                    raise
                if compact_res is not None:
                    masked_upto_idx = 0

            await self._bus.publish(
                StepFinishedEvent(run_id=context.run_id, step=context.step, ts=_now())
            )
