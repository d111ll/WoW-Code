from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

from kama_claude.core.agents.loader import AgentProfile, AgentProfileLoader
from kama_claude.core.bus.events import SubagentFinishedEvent, SubagentStartedEvent
from kama_claude.core.compact.budget import (
    OBS_MASK_KEEP_RECENT,
    OBS_MASK_THRESHOLD,
    TOOL_RESULT_KEEP,
    TOOL_RESULT_LIMIT,
)
from kama_claude.core.compact.compactor import Compactor
from kama_claude.core.context import ExecutionContext
from kama_claude.core.events.bus import EventBus
from kama_claude.core.events.writer import EventWriter
from kama_claude.core.loop import AgentLoop
from kama_claude.core.mcp.meta_tools import McpSearchToolsTool, summarize_deferred_mcp
from kama_claude.core.runs import new_run_id
from kama_claude.core.subagent.registry import BackgroundTaskRegistry
from kama_claude.core.tools.base import BaseTool, ToolResult
from kama_claude.core.tools.builtin.bash import BashTool
from kama_claude.core.tools.builtin.edit_file import EditFileTool
from kama_claude.core.tools.builtin.glob_files import GlobFilesTool
from kama_claude.core.tools.builtin.grep_search import GrepSearchTool
from kama_claude.core.tools.builtin.list_dir import ListDirTool
from kama_claude.core.tools.builtin.read_file import ReadFileTool
from kama_claude.core.tools.builtin.task_create import TaskCreateTool
from kama_claude.core.tools.builtin.task_get import TaskGetTool
from kama_claude.core.tools.builtin.task_list import TaskListTool
from kama_claude.core.tools.builtin.task_update import TaskUpdateTool
from kama_claude.core.tools.builtin.write_file import WriteFileTool
from kama_claude.core.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from kama_claude.core.hooks.runner import HookRunner
    from kama_claude.core.llm.base import LLMProvider
    from kama_claude.core.permissions.manager import PermissionManager
    from kama_claude.core.task.manager import TaskManager

_profile_loader = AgentProfileLoader()


def _now() -> str:
    return datetime.now(UTC).isoformat()


class SpawnAgentParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    description: str
    prompt: str
    run_in_background: bool = False
    subagent_type: str = ""


# 在隔离的冷启动上下文中派生子 agent，支持前台阻塞和后台并行两种模式
class SpawnAgentTool(BaseTool):
    name = "spawn_agent"
    description = (
        "Spawn an isolated sub-agent to handle a self-contained sub-task. "
        "The sub-agent starts with a clean context containing only the provided prompt — "
        "it does not inherit the current conversation history. "
        "Use run_in_background=true to run in parallel; wait for results with wait_agents "
        "or check status with agent_result."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "description": {
                "type": "string",
                "description": "3-5 word task description shown in progress display",
            },
            "prompt": {
                "type": "string",
                "description": (
                    "Complete task description including all context the sub-agent needs. "
                    "The sub-agent cannot see the parent conversation, so be explicit."
                ),
            },
            "run_in_background": {
                "type": "boolean",
                "description": "When true, returns immediately with a run_id; use agent_result to poll.",  # noqa: E501
            },
            "subagent_type": {
                "type": "string",
                "description": "Agent role profile (planner/executor/reviewer). Leave empty for default.",  # noqa: E501
            },
        },
        "required": ["description", "prompt"],
    }
    params_model = SpawnAgentParams

    # 构造 SpawnAgentTool；depth=0 表示根 agent，最大允许嵌套深度为 2
    def __init__(
        self,
        provider: LLMProvider,
        parent_bus: EventBus,
        parent_run_id: str,
        permission_manager: PermissionManager | None,
        max_steps: int,
        task_registry: BackgroundTaskRegistry,
        runs_dir: Path,
        session_id: str,
        depth: int = 0,
        task_manager: TaskManager | None = None,
        on_before_write: Callable[[Path], None] | None = None,
        on_after_edit: Callable[[Path], Awaitable[str]] | None = None,
        provider_factory: Callable[[str], LLMProvider] | None = None,
        global_context: str = "",
        project_context: str = "",
        mcp_tools: Sequence[BaseTool] | None = None,
        codeintel_tools: Sequence[BaseTool] | None = None,
        mcp_tool_search_threshold: int = 15,
        compact_threshold: float = 0.80,
        tool_result_limit: int = TOOL_RESULT_LIMIT,
        tool_result_keep: int = TOOL_RESULT_KEEP,
        mask_keep_recent: int = OBS_MASK_KEEP_RECENT,
        mask_threshold: int = OBS_MASK_THRESHOLD,
        hook_runner: HookRunner | None = None,
    ) -> None:
        self._provider = provider
        self._parent_bus = parent_bus
        self._parent_run_id = parent_run_id
        self._permission_manager = permission_manager
        self._max_steps = max_steps
        self._task_registry = task_registry
        self._runs_dir = runs_dir
        self._session_id = session_id
        self._depth = depth
        self._task_manager = task_manager
        self._on_before_write = on_before_write
        self._on_after_edit = on_after_edit
        self._provider_factory = provider_factory
        self._global_context = global_context
        self._project_context = project_context
        self._mcp_tools: list[BaseTool] = list(mcp_tools) if mcp_tools else []
        self._codeintel_tools: list[BaseTool] = (
            list(codeintel_tools) if codeintel_tools else []
        )
        self._mcp_tool_search_threshold = max(0, mcp_tool_search_threshold)
        self._compact_threshold = compact_threshold
        self._tool_result_limit = tool_result_limit
        self._tool_result_keep = tool_result_keep
        self._mask_keep_recent = mask_keep_recent
        self._mask_threshold = mask_threshold
        self._hook_runner = hook_runner

    # 派生子 agent，前台时阻塞直到完成并返回结果，后台时立即返回 run_id
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        p = SpawnAgentParams.model_validate(params)

        if self._depth >= 2:
            return ToolResult(
                content="Subagent nesting limit (2) reached; cannot spawn further subagents.",
                is_error=True,
                error_type="runtime_error",
            )

        profile: AgentProfile | None = None
        if p.subagent_type:
            profile = _profile_loader.load(p.subagent_type)

        child_run_id = new_run_id()
        child_context = ExecutionContext(
            run_id=child_run_id,
            goal=p.prompt,
            max_steps=self._max_steps,
            global_context=self._global_context,
            project_context=self._project_context,
            system_prompt_override=profile.system_prompt if profile else None,
        )

        child_bus = EventBus()

        # 将子 bus 所有事件桥接到父 bus，TUI 据此渲染嵌套进度
        async def _bridge(event: BaseModel) -> None:
            await self._parent_bus.publish(event)

        child_bus.subscribe(_bridge)

        child_provider: LLMProvider = self._provider
        if profile is not None and profile.model and self._provider_factory is not None:
            try:
                child_provider = self._provider_factory(profile.model)
            except (SystemExit, Exception) as exc:
                return ToolResult(
                    content=f"Failed to initialize subagent model '{profile.model}': {exc}",
                    is_error=True,
                    error_type="subagent_failed",
                )

        # 子 agent 运行目录与独立压缩器
        child_run_path = self._runs_dir / child_run_id
        child_run_path.mkdir(parents=True, exist_ok=True)
        child_compactor = Compactor(
            child_bus,
            child_run_path,
            self._session_id,
            tool_result_limit=self._tool_result_limit,
            tool_result_keep=self._tool_result_keep,
        )

        child_registry = self._build_child_registry(
            child_bus, child_run_id, profile, child_provider=child_provider
        )
        child_context.deferred_mcp_servers = summarize_deferred_mcp(child_registry)
        child_loop = AgentLoop(
            child_provider,
            child_registry,
            child_bus,
            permission_manager=self._permission_manager,
            compactor=child_compactor,
            compact_threshold=self._compact_threshold,
            session_id=self._session_id,
            tool_result_limit=self._tool_result_limit,
            tool_result_keep=self._tool_result_keep,
            mask_keep_recent=self._mask_keep_recent,
            mask_threshold=self._mask_threshold,
            artifacts_dir=child_run_path / "artifacts",
            hook_runner=self._hook_runner,
        )

        await self._parent_bus.publish(
            SubagentStartedEvent(
                run_id=child_run_id,
                parent_run_id=self._parent_run_id,
                description=p.description,
                ts=_now(),
            )
        )
        # 如果 run_in_background 为 True，则创建后台任务并注册到 task_registry，立即返回 run_id
        if p.run_in_background:
            finished_emitted = False

            # 确保即使任务尚未获得首个事件循环调度即被取消，也必发布配对的 SubagentFinishedEvent
            async def _ensure_finished() -> None:
                nonlocal finished_emitted
                if finished_emitted:
                    return
                finished_emitted = True
                if not child_context.is_done():
                    child_context.mark_failed("cancelled")
                await self._parent_bus.publish(
                    SubagentFinishedEvent(
                        run_id=child_run_id,
                        parent_run_id=self._parent_run_id,
                        status=child_context.status,
                        ts=_now(),
                    )
                )

            task: asyncio.Task[None] = asyncio.create_task(
                self._run_background(
                    child_loop,
                    child_context,
                    child_bus,
                    child_run_path,
                    child_run_id,
                    ensure_finished=_ensure_finished,
                )
            )
            self._task_registry.register(
                child_run_id,
                task,
                child_context,
                on_cancel_cleanup=_ensure_finished,
            )
            return ToolResult(
                content=(
                    f"Subagent started in background. run_id={child_run_id}. "
                    f"Use wait_agents(run_ids=['{child_run_id}']) or "
                    f"agent_result(run_id='{child_run_id}') to retrieve result."
                )
            )

        try:
            async with EventWriter(child_run_path / "events.jsonl", run_id=child_run_id) as writer:
                writer.subscribe(child_bus)
                await child_loop.run(child_context)
        except asyncio.CancelledError:
            if not child_context.is_done():
                child_context.mark_failed("cancelled")
            raise
        except Exception:
            if not child_context.is_done():
                child_context.mark_failed("error")
            raise
        finally:
            if not child_context.is_done():
                child_context.mark_failed("error")
            await self._parent_bus.publish(
                SubagentFinishedEvent(
                    run_id=child_run_id,
                    parent_run_id=self._parent_run_id,
                    status=child_context.status,
                    ts=_now(),
                )
            )

        if child_context.status == "success":
            return ToolResult(
                content=child_context.result or "Subagent completed with no text output."
            )
        return ToolResult(
            content=(
                child_context.result
                or f"Subagent failed (status={child_context.status}, reason={child_context.reason})"
            ),
            is_error=True,
            error_type="runtime_error",
        )

    # 后台任务协程：写事件文件，运行 loop，确保异常或取消时终态准确并发布完成事件
    async def _run_background(
        self,
        loop: AgentLoop,
        context: ExecutionContext,
        bus: EventBus,
        run_path: Path,
        run_id: str,
        *,
        ensure_finished: Callable[[], Any] | None = None,
    ) -> None:
        try:
            async with EventWriter(run_path / "events.jsonl", run_id=run_id) as writer:
                writer.subscribe(bus)
                await loop.run(context)
        except asyncio.CancelledError:
            if not context.is_done():
                context.mark_failed("cancelled")
            raise
        except Exception:
            if not context.is_done():
                context.mark_failed("error")
            raise
        finally:
            if not context.is_done():
                context.mark_failed("error")
            if ensure_finished is not None:
                await ensure_finished()
            else:
                await self._parent_bus.publish(
                    SubagentFinishedEvent(
                        run_id=run_id,
                        parent_run_id=self._parent_run_id,
                        status=context.status,
                        ts=_now(),
                    )
                )

    # 构造子 registry；基于角色配置过滤工具，深度允许时注册嵌套 SpawnAgentTool
    def _build_child_registry(
        self,
        child_bus: EventBus,
        child_run_id: str,
        profile: AgentProfile | None,
        *,
        child_provider: LLMProvider | None = None,
    ) -> ToolRegistry:
        from kama_claude.core.task.manager import TaskManager

        allowed: set[str] | None = (
            set(profile.allowed_tools) if profile and profile.allowed_tools else None
        )

        def _allowed(name: str) -> bool:
            return allowed is None or name in allowed

        registry = ToolRegistry()
        _all_tools = [
            ReadFileTool(),
            EditFileTool(
                on_before_write=self._on_before_write,
                on_after_edit=self._on_after_edit,
            ),
            WriteFileTool(on_before_write=self._on_before_write),
            ListDirTool(),
            GrepSearchTool(),
            GlobFilesTool(),
            BashTool(),
        ]
        # 根据角色配置过滤工具，注册到子 registry
        for t in _all_tools:
            if _allowed(t.name):
                registry.register(t)
        allowed_codeintel_tools = [t for t in self._codeintel_tools if _allowed(t.name)]
        for t in allowed_codeintel_tools:
            registry.register(t)
        # 优先复用父/会话级共享 TaskManager，使 planner/executor/reviewer 协同同一任务板
        child_task_manager = self._task_manager or TaskManager(
            self._runs_dir / child_run_id / ".tasks"
        )
        for t in [
            TaskCreateTool(child_task_manager),
            TaskUpdateTool(child_task_manager),
            TaskListTool(child_task_manager),
            TaskGetTool(child_task_manager),
        ]:
            if _allowed(t.name):
                registry.register(t)

        allowed_mcp_tools = [t for t in self._mcp_tools if _allowed(t.name)]

        if self._depth < 1:
            nested = SpawnAgentTool(
                provider=child_provider or self._provider,
                parent_bus=child_bus,
                parent_run_id=child_run_id,
                permission_manager=self._permission_manager,
                max_steps=self._max_steps,
                task_registry=self._task_registry,
                runs_dir=self._runs_dir,
                session_id=self._session_id,
                depth=self._depth + 1,
                task_manager=child_task_manager,
                on_before_write=self._on_before_write,
                on_after_edit=self._on_after_edit,
                provider_factory=self._provider_factory,
                global_context=self._global_context,
                project_context=self._project_context,
                mcp_tools=allowed_mcp_tools,
                codeintel_tools=allowed_codeintel_tools,
                mcp_tool_search_threshold=self._mcp_tool_search_threshold,
                compact_threshold=self._compact_threshold,
                tool_result_limit=self._tool_result_limit,
                tool_result_keep=self._tool_result_keep,
                mask_keep_recent=self._mask_keep_recent,
                mask_threshold=self._mask_threshold,
                hook_runner=self._hook_runner,
            )
            if _allowed("spawn_agent"):
                registry.register(nested)
            if _allowed("agent_result"):
                registry.register(AgentResultTool(self._task_registry))
            if _allowed("wait_agents"):
                registry.register(WaitAgentsTool(self._task_registry))

        use_deferred_mcp = (
            self._mcp_tool_search_threshold > 0
            and len(allowed_mcp_tools) > self._mcp_tool_search_threshold
            and _allowed("mcp_search_tools")
        )
        for mcp_tool in allowed_mcp_tools:
            registry.register(mcp_tool, deferred=use_deferred_mcp)
        if use_deferred_mcp:
            registry.register(McpSearchToolsTool(registry))

        return registry


class AgentResultParams(BaseModel):
    run_id: str


# 查询后台 subagent 的执行状态和最终结果
class AgentResultTool(BaseTool):
    idempotent = True
    read_only = True
    name = "agent_result"
    description = (
        "Retrieve the result of a background sub-agent previously started with spawn_agent. "
        "Returns 'still running' if the sub-agent has not yet completed."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "run_id": {
                "type": "string",
                "description": "The run_id returned by spawn_agent(run_in_background=true)",
            },
        },
        "required": ["run_id"],
    }
    params_model = AgentResultParams

    # 初始化，持有共享的后台任务注册表
    def __init__(self, task_registry: BackgroundTaskRegistry) -> None:
        self._task_registry = task_registry

    # 查询指定 run_id 的后台任务状态，返回结果或错误
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        p = AgentResultParams.model_validate(params)
        # 查询后台任务注册表，获取对应的 (task, context)；不存在时返回错误
        entry = self._task_registry.get(p.run_id)
        if entry is None:
            return ToolResult(
                content=f"Unknown run_id: {p.run_id}. Only background subagents can be queried.",
                is_error=True,
                error_type="not_found",
            )
        task, context = entry
        if not task.done():
            return ToolResult(content="still running")
        if task.cancelled():
            return ToolResult(
                content="Subagent was cancelled.", is_error=True, error_type="subagent_failed"
            )
        # 任务完成后，检查是否有异常；如果有，返回异常信息；否则返回子 agent 的最终结果
        exc = task.exception()
        if exc is not None:
            return ToolResult(
                content=f"Subagent raised an exception: {exc}",
                is_error=True,
                error_type="subagent_failed",
            )
        return ToolResult(content=context.result or "Subagent completed with no text result.")


class WaitAgentsParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    run_ids: list[str]
    mode: Literal["all", "any"] = "all"
    timeout_s: float = 120.0

    # 拒绝 Pydantic v2 将布尔值 True/False 隐式转换为 float 1.0/0.0
    @field_validator("timeout_s", mode="before")
    @classmethod
    def _reject_bool_timeout(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("timeout_s must be a number, not boolean")
        return value


# 事件驱动等待一个或多个后台 subagent 完成，替代反复轮询 agent_result 浪费步数
class WaitAgentsTool(BaseTool):
    idempotent = True
    read_only = True
    name = "wait_agents"
    description = (
        "Wait for background sub-agents started with spawn_agent(run_in_background=true) "
        "to finish using event-driven waiting instead of polling. "
        "Use mode='all' to wait for every listed run_id or mode='any' to wake as soon as "
        "the first sub-agent finishes."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "run_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of background sub-agent run_ids to wait on",
            },
            "mode": {
                "type": "string",
                "enum": ["all", "any"],
                "description": "Wait until all finish ('all') or the first finishes ('any')",
            },
            "timeout_s": {
                "type": "number",
                "description": "Maximum seconds to wait (0 < timeout_s <= 600, default 120)",
            },
        },
        "required": ["run_ids"],
    }
    params_model = WaitAgentsParams

    # 初始化，持有共享的后台任务注册表
    def __init__(self, task_registry: BackgroundTaskRegistry) -> None:
        self._task_registry = task_registry

    # 为外层 invoke_tool 提供足够宽裕的超时上限，确保内部 asyncio.wait 能正常返回结构化结果
    def effective_timeout(self, params: dict[str, object], default_timeout: float) -> float:
        raw = params.get("timeout_s", 120.0)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return default_timeout
        val = float(raw)
        if not math.isfinite(val) or not (0.0 < val <= 600.0):
            return default_timeout
        return min(610.0, max(default_timeout, val + 5.0))

    # 按模式与超时事件等待后台子代理，并按传入顺序汇总每个子代理状态与输出
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        if isinstance(params.get("timeout_s"), bool):
            return ToolResult(
                content="timeout_s must be a number, not boolean.",
                is_error=True,
                error_type="validation_error",
            )
        p = WaitAgentsParams.model_validate(params)
        cleaned_ids = [rid.strip() for rid in p.run_ids if isinstance(rid, str) and rid.strip()]
        unique_ids = list(dict.fromkeys(cleaned_ids))
        if not unique_ids:
            return ToolResult(
                content="run_ids must contain at least one non-empty run_id.",
                is_error=True,
                error_type="validation_error",
            )
        if not math.isfinite(p.timeout_s) or not (0.0 < p.timeout_s <= 600.0):
            return ToolResult(
                content="timeout_s must be a finite number in (0, 600].",
                is_error=True,
                error_type="validation_error",
            )

        done_ids, pending_ids, unknown_ids = await self._task_registry.wait(
            unique_ids,
            mode=p.mode,
            timeout_s=p.timeout_s,
        )
        if len(unknown_ids) == len(unique_ids):
            return ToolResult(
                content=f"Unknown run_ids: {', '.join(unknown_ids)}",
                is_error=True,
                error_type="not_found",
            )

        done_set = set(done_ids)
        unknown_set = set(unknown_ids)
        sections: list[str] = [
            f"wait_agents(mode={p.mode}): completed={len(done_ids)} "
            f"running={len(pending_ids)} unknown={len(unknown_ids)}"
        ]
        for rid in unique_ids:
            if rid in unknown_set:
                sections.append(f"\n[unknown] {rid}: not registered")
                continue
            entry = self._task_registry.get(rid)
            if entry is None:
                sections.append(f"\n[unknown] {rid}: not registered")
                continue
            task, context = entry
            if rid not in done_set or not task.done():
                sections.append(f"\n[running] {rid}: still running")
                continue
            if task.cancelled():
                sections.append(f"\n[cancelled] {rid}: Subagent was cancelled.")
                continue
            exc = task.exception()
            if exc is not None:
                sections.append(f"\n[failed] {rid}: Subagent raised an exception: {exc}")
                continue
            if context.status == "success":
                body = context.result or "Subagent completed with no text output."
                sections.append(f"\n[completed] {rid}:\n{body}")
            else:
                body = (
                    context.result
                    or f"Subagent failed (status={context.status}, reason={context.reason})"
                )
                sections.append(f"\n[failed] {rid}:\n{body}")

        return ToolResult(content="\n".join(sections))
