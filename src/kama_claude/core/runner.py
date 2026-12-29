from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from kama_claude.core.bus.events import RunFinishedEvent, RunStartedEvent
from kama_claude.core.codeintel import (
    CodeIntelManager,
    FindReferencesTool,
    GetDiagnosticsTool,
    GoToDefinitionTool,
    RepoMapTool,
)
from kama_claude.core.compact.compactor import COMPACT_CONTINUE_PROMPT, Compactor
from kama_claude.core.config import KamaConfig
from kama_claude.core.context import ExecutionContext
from kama_claude.core.events.bus import EventBus, EventHandler
from kama_claude.core.events.writer import EventWriter
from kama_claude.core.hooks import HookRunner, load_hooks
from kama_claude.core.llm.base import LLMProvider
from kama_claude.core.llm.router import (
    CostTracker,
    ModelRouter,
    create_provider,
    resolve_model_name,
)
from kama_claude.core.loop import STOP_HOOK_PROMPT_PREFIX, AgentLoop
from kama_claude.core.mcp.meta_tools import (
    McpGetPromptTool,
    McpReadResourceTool,
    McpSearchToolsTool,
    summarize_deferred_mcp,
)
from kama_claude.core.mcp.server import McpServerManager
from kama_claude.core.memory.loader import load_context_file
from kama_claude.core.permissions.manager import PermissionManager
from kama_claude.core.runs import RUNS_DIR, new_run_id
from kama_claude.core.session.model import Session
from kama_claude.core.session.store import SessionStore
from kama_claude.core.skills.loader import SkillLoader
from kama_claude.core.subagent.registry import BackgroundTaskRegistry
from kama_claude.core.subagent.tool import AgentResultTool, SpawnAgentTool, WaitAgentsTool
from kama_claude.core.task.manager import TaskManager
from kama_claude.core.tools.base import BaseTool
from kama_claude.core.tools.builtin import (
    BashTool,
    EditFileTool,
    GlobFilesTool,
    GrepSearchTool,
    ListDirTool,
    LoadSkillTool,
    NoteSaveTool,
    ReadFileTool,
    TaskCreateTool,
    TaskGetTool,
    TaskListTool,
    TaskUpdateTool,
    WriteFileTool,
)
from kama_claude.core.tools.registry import ToolRegistry
from kama_claude.core.trace.provider import TracingProvider
from kama_claude.core.trace.writer import TraceWriter


def _now() -> str:
    return datetime.now(UTC).isoformat()


# 判断消息是否为内部合成的续跑 user 提示（自动压缩续跑或 Stop 钩子修复反馈）
def _is_synthetic_continue_user(msg: dict[str, object]) -> bool:
    if msg.get("role") != "user":
        return False
    content = msg.get("content")
    if not isinstance(content, str):
        return False
    return content == COMPACT_CONTINUE_PROMPT or content.startswith(STOP_HOOK_PROMPT_PREFIX)


@dataclass
class RunOutcome:
    status: str
    result: str
    reason: str | None


class AgentRunner:
    # 组装所有运行时依赖，准备执行一次完整的 agent run
    def __init__(
        self,
        config: KamaConfig,
        *,
        bus: EventBus | None = None,
        provider: LLMProvider | None = None,
        provider_factory: Callable[[str], LLMProvider] | None = None,
        cost_tracker: CostTracker | None = None,
        extra_handlers: list[EventHandler] | None = None,
        runs_dir: Path | None = None,
        trace: TraceWriter | None = None,
        permission_manager: PermissionManager | None = None,
        mcp_manager: McpServerManager | None = None,
        hook_runner: HookRunner | None = None,
        codeintel_manager: CodeIntelManager | None = None,
    ) -> None:
        self._config = config
        self._bus = bus
        self._provider = provider
        self._provider_factory = provider_factory
        self._cost_tracker = cost_tracker
        self._extra_handlers: list[EventHandler] = extra_handlers or []
        self._runs_dir = runs_dir or RUNS_DIR
        self._trace = trace
        self._permission_manager = permission_manager
        self._mcp_manager = mcp_manager
        self._hook_runner = hook_runner
        self._codeintel_manager = codeintel_manager
        # 跨 run 共享的后台 subagent 任务注册表
        self._task_registry = BackgroundTaskRegistry()
        self._codeintel_cleanup_tasks: set[asyncio.Task[None]] = set()
        self._before_write_hook: Callable[[Path], None] | None = None

    # 绑定文件写/改前的快照回调（用于 Checkpoint 自动记录修改前文件内容）
    def set_before_write_hook(self, hook: Callable[[Path], None] | None) -> None:
        self._before_write_hook = hook

    # 绑定会话级共享成本追踪器，确保多轮对话与子代理共享同一预算池
    def set_cost_tracker(self, tracker: CostTracker | None) -> None:
        self._cost_tracker = tracker

    # 构建工具注册表，注入 TaskManager（任务工具共享同一实例）；可选注入 SpawnAgentTool
    def _build_registry(
        self,
        task_manager: TaskManager,
        *,
        session: Session | None = None,
        store: SessionStore | None = None,
        run_id: str | None = None,
        provider: LLMProvider | None = None,
        subagent_provider_factory: Callable[[str], LLMProvider] | None = None,
        bus: EventBus | None = None,
        child_runs_dir: Path | None = None,
        session_id: str = "",
        tool_whitelist: list[str] | None = None,
        global_context: str = "",
        project_context: str = "",
        hook_runner: HookRunner | None = None,
        codeintel_manager: CodeIntelManager | None = None,
    ) -> ToolRegistry:
        allowed: set[str] | None = set(tool_whitelist) if tool_whitelist else None

        def _ok(name: str) -> bool:
            return allowed is None or name in allowed

        after_edit_hook = (
            codeintel_manager.post_edit_diagnostics
            if (
                codeintel_manager is not None
                and self._config.lsp.enabled
                and self._config.lsp.auto_diagnostics_on_edit
            )
            else None
        )

        registry = ToolRegistry()
        for t in [
            ReadFileTool(),
            EditFileTool(
                on_before_write=self._before_write_hook,
                on_after_edit=after_edit_hook,
            ),
            WriteFileTool(on_before_write=self._before_write_hook),
            ListDirTool(),
            GrepSearchTool(),
            GlobFilesTool(),
            LoadSkillTool(),
            BashTool(),
        ]:
            if _ok(t.name):
                registry.register(t)
        all_codeintel_tools: list[BaseTool] = (
            [
                GoToDefinitionTool(codeintel_manager),
                FindReferencesTool(codeintel_manager),
                GetDiagnosticsTool(codeintel_manager),
                RepoMapTool(codeintel_manager),
            ]
            if codeintel_manager is not None
            else []
        )
        allowed_codeintel_tools = [t for t in all_codeintel_tools if _ok(t.name)]
        for t in allowed_codeintel_tools:
            registry.register(t)
        for t in [
            TaskCreateTool(task_manager),
            TaskUpdateTool(task_manager),
            TaskListTool(task_manager),
            TaskGetTool(task_manager),
        ]:
            if _ok(t.name):
                registry.register(t)
        if session is not None and store is not None and run_id is not None:
            note_tool = NoteSaveTool(store, session.id, run_id)
            if _ok(note_tool.name):
                registry.register(note_tool)
        mcp_tools = self._mcp_manager.get_tools() if self._mcp_manager is not None else []
        allowed_mcp_tools = [t for t in mcp_tools if _ok(t.name)]
        if provider is not None and bus is not None and run_id is not None:
            runs_dir = child_runs_dir or self._runs_dir
            if _ok("spawn_agent"):
                registry.register(
                    SpawnAgentTool(
                        provider=provider,
                        parent_bus=bus,
                        parent_run_id=run_id,
                        permission_manager=self._permission_manager,
                        max_steps=self._config.agent.max_steps,
                        task_registry=self._task_registry,
                        runs_dir=runs_dir,
                        session_id=session_id,
                        depth=0,
                        task_manager=task_manager,
                        on_before_write=self._before_write_hook,
                        on_after_edit=after_edit_hook,
                        provider_factory=subagent_provider_factory,
                        global_context=global_context,
                        project_context=project_context,
                        mcp_tools=allowed_mcp_tools,
                        codeintel_tools=allowed_codeintel_tools,
                        mcp_tool_search_threshold=self._config.mcp.tool_search_threshold,
                        compact_threshold=self._config.compaction.auto_threshold,
                        tool_result_limit=self._config.compaction.tool_result_limit,
                        tool_result_keep=self._config.compaction.tool_result_keep,
                        mask_keep_recent=self._config.compaction.mask_keep_recent,
                        mask_threshold=self._config.compaction.mask_threshold,
                        hook_runner=hook_runner.tool_hooks_only() if hook_runner else None,
                    )
                )
            if _ok("agent_result"):
                registry.register(AgentResultTool(self._task_registry))
            if _ok("wait_agents"):
                registry.register(WaitAgentsTool(self._task_registry))
        search_threshold = self._config.mcp.tool_search_threshold
        use_deferred_mcp = (
            search_threshold > 0
            and len(allowed_mcp_tools) > search_threshold
            and _ok("mcp_search_tools")
        )
        for mcp_tool in allowed_mcp_tools:
            registry.register(mcp_tool, deferred=use_deferred_mcp)
        if use_deferred_mcp:
            registry.register(McpSearchToolsTool(registry))
        if self._mcp_manager is not None:
            if self._mcp_manager.has_resources() and _ok("mcp_read_resource"):
                registry.register(McpReadResourceTool(self._mcp_manager))
            if self._mcp_manager.has_prompts() and _ok("mcp_get_prompt"):
                registry.register(McpGetPromptTool(self._mcp_manager))
        return registry

    # 执行一次完整的 agent run（委托给 run_and_capture，忽略返回值）
    async def run(self, goal: str, *, run_id: str | None = None) -> None:
        await self.run_and_capture(goal, run_id=run_id)

    # 执行 agent run 并返回 RunOutcome（含最终文字结果）
    async def run_and_capture(
        self,
        goal: str,
        *,
        run_id: str | None = None,
        session: Session | None = None,
        store: SessionStore | None = None,
        system_prompt_override: str | None = None,
        tool_whitelist: list[str] | None = None,
    ) -> RunOutcome:
        run_id = run_id or new_run_id()
        if session is not None and store is not None:
            run_path = store.runs_dir(session.id) / run_id
            history = store.read_messages(session.id)
            notes = store.read_notes(session.id)
        else:
            run_path = self._runs_dir / run_id
            history = [{"role": "user", "content": goal}]
            notes = ""
        run_path.mkdir(parents=True, exist_ok=True)

        global_ctx = load_context_file(Path("~/.kama/context.md").expanduser())
        project_ctx = load_context_file(Path(".kama/context.md"))

        # Session 模式下任务板挂载到 session 目录以跨轮次持久化，否则挂在单次 run 目录
        tasks_dir = (
            store.session_dir(session.id) / ".tasks"
            if session is not None and store is not None
            else run_path / ".tasks"
        )
        task_manager = TaskManager(tasks_dir)

        bus = self._bus if self._bus is not None else EventBus()
        owned_codeintel: CodeIntelManager | None = None
        active_codeintel = self._codeintel_manager
        if active_codeintel is None:
            owned_codeintel = CodeIntelManager(
                workspace_root=Path.cwd(),
                config=self._config.lsp,
            )
            active_codeintel = owned_codeintel
        cancelled = False
        try:
            for h in self._extra_handlers:
                bus.subscribe(h)

            available_skills: list[tuple[str, str]] = []
            if system_prompt_override is None and (
                tool_whitelist is None or "load_skill" in tool_whitelist
            ):
                try:
                    for sk in sorted(SkillLoader().list_all_skills(), key=lambda s: s.name):
                        first_line = (
                            sk.description.splitlines()[0].strip() if sk.description else ""
                        )
                        if len(first_line) > 120:
                            first_line = first_line[:117] + "..."
                        available_skills.append((sk.name, first_line))
                except Exception:
                    available_skills = []

            context = ExecutionContext(
                run_id=run_id,
                goal=goal,
                max_steps=self._config.agent.max_steps,
                prefill_messages=history,
                session_notes=notes,
                global_context=global_ctx,
                project_context=project_ctx,
                system_prompt_override=system_prompt_override,
                available_skills=available_skills,
            )
            prefill_len = len(history)

            async with EventWriter(run_path / "events.jsonl", run_id=run_id) as writer:
                writer.subscribe(bus)
                await bus.publish(
                    RunStartedEvent(
                        run_id=run_id,
                        goal=goal,
                        session_id=session.id if session is not None else "",
                        ts=_now(),
                    )
                )

                try:
                    raw_provider: LLMProvider = self._provider or create_provider(
                        self._config.llm,
                        cost_tracker=self._cost_tracker,
                    )
                    provider: LLMProvider = raw_provider
                    if self._trace is not None:
                        provider = TracingProvider(
                            provider,
                            self._trace,
                            include_payload=self._config.trace.include_llm_payload,
                        )
                    subagent_factory: Callable[[str], LLMProvider] | None = None
                    if self._provider_factory is not None:
                        base_factory = self._provider_factory

                        # 用自定义工厂按子代理模型创建 provider，必要时包裹 Trace
                        def _wrap_custom_factory(model_name: str) -> LLMProvider:
                            sub_p = base_factory(model_name)
                            if self._trace is not None:
                                return TracingProvider(
                                    sub_p,
                                    self._trace,
                                    include_payload=self._config.trace.include_llm_payload,
                                )
                            return sub_p

                        subagent_factory = _wrap_custom_factory
                    elif self._provider is None:
                        shared_tracker = (
                            raw_provider.cost_tracker
                            if isinstance(raw_provider, ModelRouter)
                            else self._cost_tracker
                        )

                        # 为子代理按 profile.model 构建专属 provider 并共享父级成本预算池
                        def _build_subagent_provider(model_name: str) -> LLMProvider:
                            sub_p = create_provider(
                                self._config.llm,
                                model_override=model_name,
                                cost_tracker=shared_tracker,
                            )
                            if self._trace is not None:
                                return TracingProvider(
                                    sub_p,
                                    self._trace,
                                    include_payload=self._config.trace.include_llm_payload,
                                )
                            return sub_p

                        subagent_factory = _build_subagent_provider
                    elif isinstance(raw_provider, ModelRouter):
                        router_ref = raw_provider

                        # 显式注入 ModelRouter 时，子代理仍通过 for_model 遵循 profile.model
                        def _build_router_subagent(model_name: str) -> LLMProvider:
                            resolved = resolve_model_name(self._config.llm, model_name)
                            sub_p: LLMProvider = router_ref.for_model(resolved)
                            if self._trace is not None:
                                return TracingProvider(
                                    sub_p,
                                    self._trace,
                                    include_payload=self._config.trace.include_llm_payload,
                                )
                            return sub_p

                        subagent_factory = _build_router_subagent

                    active_hooks = self._hook_runner
                    if active_hooks is None:
                        ws_root = Path.cwd()
                        loaded_rules = load_hooks(ws_root)
                        active_hooks = (
                            HookRunner(loaded_rules, workspace_root=ws_root)
                            if loaded_rules
                            else None
                        )

                    session_id_str = session.id if session is not None else ""
                    child_runs_dir = (
                        store.runs_dir(session.id)
                        if session is not None and store is not None
                        else self._runs_dir
                    )
                    registry = self._build_registry(
                        task_manager,
                        session=session,
                        store=store,
                        run_id=run_id,
                        provider=provider,
                        subagent_provider_factory=subagent_factory,
                        bus=bus,
                        child_runs_dir=child_runs_dir,
                        session_id=session_id_str,
                        tool_whitelist=tool_whitelist,
                        global_context=global_ctx,
                        project_context=project_ctx,
                        hook_runner=active_hooks,
                        codeintel_manager=active_codeintel,
                    )
                    context.deferred_mcp_servers = summarize_deferred_mcp(registry)
                    session_dir = (
                        store.session_dir(session.id)
                        if session is not None and store is not None
                        else run_path
                    )
                    compactor = Compactor(
                        bus,
                        session_dir,
                        session_id_str,
                        tool_result_limit=self._config.compaction.tool_result_limit,
                        tool_result_keep=self._config.compaction.tool_result_keep,
                    )
                    loop = AgentLoop(
                        provider,
                        registry,
                        bus,
                        permission_manager=self._permission_manager,
                        compactor=compactor,
                        compact_threshold=self._config.compaction.auto_threshold,
                        session_id=session_id_str,
                        tool_result_limit=self._config.compaction.tool_result_limit,
                        tool_result_keep=self._config.compaction.tool_result_keep,
                        mask_keep_recent=self._config.compaction.mask_keep_recent,
                        mask_threshold=self._config.compaction.mask_threshold,
                        artifacts_dir=run_path / "artifacts",
                        hook_runner=active_hooks,
                    )
                    await loop.run(context)
                except asyncio.CancelledError:
                    cancelled = True
                    await self._task_registry.cancel_all()
                    if not context.is_done():
                        context.mark_failed("cancelled")
                except (Exception, SystemExit):
                    logging.getLogger(__name__).exception(
                        "agent run failed run_id=%s step=%d", run_id, context.step
                    )
                    if not context.is_done():
                        context.mark_failed("llm_error")

                await bus.publish(
                    RunFinishedEvent(
                        run_id=run_id,
                        status=context.status,
                        reason=context.reason,
                        steps=context.step,
                        ts=_now(),
                    )
                )
        finally:
            for h in self._extra_handlers:
                bus.unsubscribe(h)
            if owned_codeintel is not None:
                pending_bg = [t for t, _ in self._task_registry.all() if not t.done()]
                if not pending_bg:
                    await owned_codeintel.stop_all()
                else:
                    mgr_to_stop = owned_codeintel

                    # 独立 AgentRunner 存在未结束后台子代理时，延后至全部子任务完成后再关闭 LSP
                    async def _deferred_stop_codeintel() -> None:
                        try:
                            while True:
                                still = [
                                    t for t, _ in self._task_registry.all() if not t.done()
                                ]
                                if not still:
                                    break
                                await asyncio.gather(*still, return_exceptions=True)
                        finally:
                            await mgr_to_stop.stop_all()

                    cleanup_task = asyncio.create_task(_deferred_stop_codeintel())
                    self._codeintel_cleanup_tasks.add(cleanup_task)
                    cleanup_task.add_done_callback(self._codeintel_cleanup_tasks.discard)

        if session is not None and store is not None:
            if context.compacted:
                to_persist = list(context.messages)
                while (
                    context.status != "success"
                    and to_persist
                    and _is_synthetic_continue_user(to_persist[-1])
                ):
                    to_persist.pop()
                store.write_compacted(session.id, to_persist)
            else:
                new_msgs = list(context.messages[prefill_len:])
                while (
                    context.status != "success"
                    and new_msgs
                    and _is_synthetic_continue_user(new_msgs[-1])
                ):
                    new_msgs.pop()
                store.append_messages(session.id, new_msgs, run_id=run_id)

        if cancelled:
            raise asyncio.CancelledError()

        return RunOutcome(
            status=context.status,
            result=context.result,
            reason=context.reason,
        )
