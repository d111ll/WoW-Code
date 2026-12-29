from __future__ import annotations

import asyncio
import datetime
import fnmatch
import json
import logging
import signal
import time
from datetime import UTC
from pathlib import Path
from typing import Any

from pydantic import BaseModel

import kama_claude
from kama_claude.core.bus.commands import (
    AgentRunCommand,
    AgentRunResult,
    CheckpointListCommand,
    CheckpointListResult,
    CheckpointRewindCommand,
    CheckpointRewindResult,
    EventSubscribeCommand,
    EventSubscribeResult,
    PermissionRespondCommand,
    PermissionRespondResult,
    PongResult,
    RunCancelCommand,
    RunCancelResult,
    SessionCloseCommand,
    SessionCloseResult,
    SessionCompactCommand,
    SessionCompactResult,
    SessionCreateCommand,
    SessionCreateResult,
    SessionGetHistoryCommand,
    SessionGetHistoryResult,
    SessionListCommand,
    SessionListResult,
    SessionResumeCommand,
    SessionResumeResult,
    SessionSendMessageCommand,
    SessionSendMessageResult,
)
from kama_claude.core.bus.envelope import EventPushEnvelope
from kama_claude.core.codeintel import CodeIntelManager
from kama_claude.core.config import KamaConfig, get_config
from kama_claude.core.events.bus import EventBus
from kama_claude.core.llm.router import create_provider
from kama_claude.core.logging_setup import setup_logging
from kama_claude.core.mcp.server import McpServerManager
from kama_claude.core.permissions.manager import PermissionManager
from kama_claude.core.permissions.storage import load_policy_file
from kama_claude.core.runner import AgentRunner
from kama_claude.core.runs import events_file, new_run_id
from kama_claude.core.session import SessionManager, SessionStore
from kama_claude.core.trace.record import TraceRecord
from kama_claude.core.trace.writer import TraceWriter
from kama_claude.core.transport._writer_lock import get_writer_lock
from kama_claude.core.transport.ipc_broadcaster import IpcEventBroadcaster
from kama_claude.core.transport.socket_server import SocketServer, get_connection_writer
from kama_claude.core.web import InProcessCoreBackend, WebObservabilityServer

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.datetime.now(UTC).isoformat()


class CoreApp:
    def __init__(self) -> None:
        self._start_time = time.monotonic()
        self._bus = EventBus()
        self._broadcaster: IpcEventBroadcaster | None = None
        self._trace: TraceWriter | None = None
        self._config: KamaConfig | None = None
        self._running_runs: set[asyncio.Task[Any]] = set()
        self._sessions: SessionManager | None = None
        self._permission_manager: PermissionManager | None = None
        self._mcp_manager: McpServerManager | None = None
        self._codeintel: CodeIntelManager | None = None
        self._web_backend: InProcessCoreBackend | None = None
        self._web_server: WebObservabilityServer | None = None
        # 客户端连接 → 关联的 session_id 集合，用于断连时立即拒绝挂起的权限审批
        self._writer_sessions: dict[asyncio.StreamWriter, set[str]] = {}

    # 记录当前连接关联的 session，用于断连时清理挂起审批
    def _bind_writer_session(self, session_id: str) -> None:
        try:
            writer = get_connection_writer()
        except LookupError:
            return
        self._writer_sessions.setdefault(writer, set()).add(session_id)

    # 客户端断连时取消其独占 session 的挂起权限审批请求
    def _on_client_disconnect(self, writer: asyncio.StreamWriter) -> None:
        session_ids = self._writer_sessions.pop(writer, set())
        if not session_ids or self._permission_manager is None:
            return
        still_bound = {sid for sids in self._writer_sessions.values() for sid in sids}
        for sid in session_ids:
            if sid not in still_bound:
                self._permission_manager.cancel_session(sid, reason="client_disconnected")

    # 处理 core.ping 请求，返回服务版本、运行时长和接收时间
    async def _ping_handler(self, params: dict[str, Any]) -> PongResult:
        client = params.get("client", "unknown")
        logger.debug("ping from %s", client)
        return PongResult(
            server_version=kama_claude.__version__,
            uptime_ms=int((time.monotonic() - self._start_time) * 1000),
            received_at=datetime.datetime.now(datetime.UTC).isoformat(),
        )

    # 将 EventBus 事件写入 trace（复用事件内时间戳与步号，保证与内存实时缓冲指纹一致）
    async def _trace_event_handler(self, event: BaseModel) -> None:
        assert self._trace is not None
        event_dict = event.model_dump()
        raw_step = event_dict.get("step")
        step_val = (
            raw_step if isinstance(raw_step, int) and not isinstance(raw_step, bool) else None
        )
        self._trace.emit(
            TraceRecord(
                ts=str(event_dict.get("ts") or _now()),
                direction="CORE",
                layer="event",
                kind="event",
                run_id=event_dict.get("run_id"),
                step=step_val,
                data=event_dict,
            )
        )

    # 启动一次 agent run：异步创建 AgentRunner 并立即返回 run_id
    async def _agent_run_handler(self, params: dict[str, Any]) -> AgentRunResult:
        assert self._sessions is not None
        cmd = AgentRunCommand.model_validate(params)
        session = await self._sessions.create(mode="one_shot", title=cmd.goal[:40])
        self._bind_writer_session(session.id)
        run_id = new_run_id()
        run_task = asyncio.create_task(
            self._sessions.send_message(session.id, cmd.goal, run_id=run_id)
        )
        self._running_runs.add(run_task)

        # one_shot 结束后回收任务引用并解绑连接-会话映射，避免长连接累积过期 session_id
        def _cleanup_one_shot(task: asyncio.Task[Any], sid: str = session.id) -> None:
            self._running_runs.discard(task)
            for sids in self._writer_sessions.values():
                sids.discard(sid)

        run_task.add_done_callback(_cleanup_one_shot)
        return AgentRunResult(run_id=run_id)

    # 创建 chat 或 one_shot session，并返回 session_id
    async def _session_create_handler(self, params: dict[str, Any]) -> SessionCreateResult:
        assert self._sessions is not None
        cmd = SessionCreateCommand.model_validate(params)
        session = await self._sessions.create(mode=cmd.mode, title=cmd.title)
        self._bind_writer_session(session.id)
        return SessionCreateResult(session_id=session.id, status=session.status)

    # 向 session 发送一条用户消息并同步等待对应 run 完成
    async def _session_send_handler(self, params: dict[str, Any]) -> SessionSendMessageResult:
        assert self._sessions is not None
        cmd = SessionSendMessageCommand.model_validate(params)
        self._bind_writer_session(cmd.session_id)
        run_id = await self._sessions.send_message(cmd.session_id, cmd.content)
        return SessionSendMessageResult(run_id=run_id)

    # 返回 session 的完整 Anthropic messages 历史
    async def _session_history_handler(self, params: dict[str, Any]) -> SessionGetHistoryResult:
        assert self._sessions is not None
        cmd = SessionGetHistoryCommand.model_validate(params)
        messages = await self._sessions.get_history(cmd.session_id)
        return SessionGetHistoryResult(messages=messages)

    # 接收客户端权限审批响应，resolve 对应挂起的 Future
    async def _permission_respond_handler(self, params: dict[str, Any]) -> PermissionRespondResult:
        cmd = PermissionRespondCommand.model_validate(params)
        logger.info(
            "permission.respond received tool_use_id=%s decision=%s",
            cmd.tool_use_id, cmd.decision,
        )
        if self._permission_manager is None:
            logger.error("permission.respond: PermissionManager not initialized")
            return PermissionRespondResult()
        self._permission_manager.respond(cmd.tool_use_id, cmd.decision)
        return PermissionRespondResult()

    # 手动压缩 session thread，将摘要持久化写入 thread.jsonl
    async def _session_compact_handler(self, params: dict[str, Any]) -> SessionCompactResult:
        assert self._sessions is not None
        cmd = SessionCompactCommand.model_validate(params)
        result = await self._sessions.compact(cmd.session_id, cmd.focus)
        return result  # type: ignore[no-any-return]

    # 关闭 session 并返回 closed 状态，成功后清理连接映射与残余挂起审批
    async def _session_close_handler(self, params: dict[str, Any]) -> SessionCloseResult:
        assert self._sessions is not None
        cmd = SessionCloseCommand.model_validate(params)
        await self._sessions.close(cmd.session_id)
        if self._permission_manager is not None:
            self._permission_manager.cancel_session(cmd.session_id, reason="session_closed")
        for sids in self._writer_sessions.values():
            sids.discard(cmd.session_id)
        return SessionCloseResult(status="closed")

    # 列出守护进程已知的持久化 session 列表（按最近更新时间降序）
    async def _session_list_handler(self, params: dict[str, Any]) -> SessionListResult:
        assert self._sessions is not None
        cmd = SessionListCommand.model_validate(params)
        return SessionListResult(
            sessions=self._sessions.list_sessions(include_closed=cmd.include_closed)
        )

    # 恢复历史 session 并将其绑定到当前连接，返回会话元数据与消息条数
    async def _session_resume_handler(self, params: dict[str, Any]) -> SessionResumeResult:
        assert self._sessions is not None
        cmd = SessionResumeCommand.model_validate(params)
        session = await self._sessions.resume(cmd.session_id)
        self._bind_writer_session(session.id)
        history = await self._sessions.get_history(session.id)
        return SessionResumeResult(
            session_id=session.id,
            status=session.status,
            title=session.title,
            message_count=len(history),
        )

    # 取消运行中的 run（支持按 run_id 或 session_id 定位），同时解除挂起的权限审批
    async def _run_cancel_handler(self, params: dict[str, Any]) -> RunCancelResult:
        assert self._sessions is not None
        cmd = RunCancelCommand.model_validate(params)
        target_sid = cmd.session_id
        if not target_sid and cmd.run_id:
            target_sid = self._sessions.session_id_for_run(cmd.run_id)
        if target_sid and self._permission_manager is not None:
            self._permission_manager.cancel_session(target_sid, reason="run_cancelled")
        cancelled, target_run_id = self._sessions.cancel_run(
            run_id=cmd.run_id,
            session_id=cmd.session_id,
        )
        return RunCancelResult(cancelled=cancelled, run_id=target_run_id)

    # 列出指定会话的可回滚检查点列表
    async def _checkpoint_list_handler(self, params: dict[str, Any]) -> CheckpointListResult:
        assert self._sessions is not None
        cmd = CheckpointListCommand.model_validate(params)
        checkpoints = await self._sessions.list_checkpoints(cmd.session_id)
        return CheckpointListResult(checkpoints=checkpoints)

    # 将指定会话的代码与/或对话回滚至指定检查点
    async def _checkpoint_rewind_handler(self, params: dict[str, Any]) -> CheckpointRewindResult:
        assert self._sessions is not None
        cmd = CheckpointRewindCommand.model_validate(params)
        res = await self._sessions.rewind(cmd.session_id, cmd.checkpoint_id, mode=cmd.mode)
        return CheckpointRewindResult(
            checkpoint_id=res.checkpoint_id,
            mode=res.mode,
            restored_files=res.restored_files,
            deleted_files=res.deleted_files,
            conversation_restored=res.conversation_restored,
        )

    # 注册客户端事件订阅，可选先回放 events.jsonl 历史再接收实时流
    async def _subscribe_handler(self, params: dict[str, Any]) -> EventSubscribeResult:
        cmd = EventSubscribeCommand.model_validate(params)
        writer = get_connection_writer()

        replayed_count = 0
        if cmd.replay_from_run is not None:
            replayed_count = await self._replay_events(
                cmd.replay_from_run, writer, cmd.topics
            )

        assert self._broadcaster is not None
        sub_id = self._broadcaster.subscribe(writer, cmd.topics, cmd.scope)
        return EventSubscribeResult(subscription_id=sub_id, replayed_count=replayed_count)

    # 从 events.jsonl 向 writer 回放匹配 topic 的历史事件，返回已回放条数
    async def _replay_events(
        self,
        run_id: str,
        writer: asyncio.StreamWriter,
        topics: list[str],
    ) -> int:
        path = events_file(run_id)
        if not path.exists():
            for candidate in Path("~/.kama/sessions").expanduser().glob(
                f"*/runs/{run_id}/events.jsonl"
            ):
                path = candidate
                break
        if not path.exists():
            return 0

        count = 0
        async with get_writer_lock(writer):
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                event_type: str = event.get("type", "")
                if not any(fnmatch.fnmatch(event_type, p) for p in topics):
                    continue
                envelope = EventPushEnvelope(event=event)
                writer.write(envelope.model_dump_json().encode() + b"\n")
                count += 1

            if count:
                await writer.drain()
        return count

    # 启动守护进程：加载配置、初始化日志、启动 trace、启动 TCP 服务器，并等待退出信号
    async def run(self) -> None:
        self._start_time = time.monotonic()
        self._config = get_config()
        setup_logging(self._config)

        if self._config.trace.enabled:
            trace_path = Path(self._config.trace.file).expanduser()
            self._trace = TraceWriter(trace_path)
            await self._trace.start()
            self._bus.subscribe(self._trace_event_handler)

        policy_file = Path("~/.kama/policy.toml").expanduser()
        project_policy_file = Path(".kama/policy.toml")
        self._permission_manager = PermissionManager(
            policy_file=policy_file,
            project_policy_file=project_policy_file,
            timeout_s=self._config.permission.timeout_s,
            workspace_root=Path.cwd(),
        )
        logger.info(
            "permission manager: timeout_s=%.1f  persistent=%d entries",
            self._config.permission.timeout_s,
            len(load_policy_file(policy_file)),
        )

        self._broadcaster = IpcEventBroadcaster(trace=self._trace)
        self._bus.subscribe(self._broadcaster.handle)
        assert self._config is not None
        sessions_root = Path("~/.kama/sessions").expanduser()
        store = SessionStore(
            sessions_root,
            tool_result_limit=self._config.compaction.tool_result_limit,
            tool_result_keep=self._config.compaction.tool_result_keep,
        )
        llm_cfg = self._config.llm

        self._mcp_manager = McpServerManager()
        if self._config.mcp.servers:
            logger.info("mcp: starting %d server(s)", len(self._config.mcp.servers))
            await self._mcp_manager.start_all(self._config.mcp.servers)

        self._codeintel = CodeIntelManager(
            workspace_root=Path.cwd(),
            config=self._config.lsp,
        )

        self._sessions = SessionManager(
            store,
            runner_factory=lambda: AgentRunner(
                self._config,  # type: ignore[arg-type]
                bus=self._bus,
                trace=self._trace,
                permission_manager=self._permission_manager,
                mcp_manager=self._mcp_manager,
                codeintel_manager=self._codeintel,
            ),
            bus=self._bus,
            session_provider_factory=lambda tracker: create_provider(
                llm_cfg, cost_tracker=tracker
            ),
        )

        server = SocketServer(
            self._config.host,
            self._config.port,
            self._broadcaster,
            trace=self._trace,
            on_disconnect=self._on_client_disconnect,
        )
        server.register("core.ping", self._ping_handler)
        server.register("agent.run", self._agent_run_handler)
        server.register("event.subscribe", self._subscribe_handler)
        server.register("session.create", self._session_create_handler)
        server.register("session.send_message", self._session_send_handler)
        server.register("session.get_history", self._session_history_handler)
        server.register("session.close", self._session_close_handler)
        server.register("session.list", self._session_list_handler)
        server.register("session.resume", self._session_resume_handler)
        server.register("run.cancel", self._run_cancel_handler)
        server.register("checkpoint.list", self._checkpoint_list_handler)
        server.register("checkpoint.rewind", self._checkpoint_rewind_handler)
        server.register("permission.respond", self._permission_respond_handler)
        server.register("session.compact", self._session_compact_handler)

        addr = await server.start()
        logger.info("kama-core %s listening addr=%s", kama_claude.__version__, addr)
        if self._config.web.enabled:
            self._web_backend = InProcessCoreBackend(
                bus=self._bus,
                sessions=self._sessions,
                permission_manager=self._permission_manager,
            )
            self._web_server = WebObservabilityServer(
                host=self._config.web.host,
                port=self._config.web.port,
                trace_path=Path(self._config.trace.file).expanduser(),
                backend=self._web_backend,
                read_only=self._config.web.read_only,
                auth_token=self._config.web.auth_token,
            )
            web_url = await self._web_server.start()
            logger.info(
                "web observability console listening url=%s read_only=%s",
                web_url,
                self._web_server.read_only,
            )
        logger.info("config: %s", self._config)

        loop = asyncio.get_running_loop()
        shutdown = asyncio.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, shutdown.set)
            except (NotImplementedError, ValueError):
                # Windows ProactorEventLoop 不支持 add_signal_handler，回退到 signal.signal
                signal.signal(sig, lambda _s, _f: loop.call_soon_threadsafe(shutdown.set))

        await shutdown.wait()

        logger.info("shutting down")
        for run_task in list(self._running_runs):
            run_task.cancel()
        if self._running_runs:
            await asyncio.gather(*self._running_runs, return_exceptions=True)
        if self._web_server is not None:
            await self._web_server.stop()
        if self._web_backend is not None:
            await self._web_backend.close()
        if self._mcp_manager is not None:
            await self._mcp_manager.stop_all()
        if self._codeintel is not None:
            await self._codeintel.stop_all()
        await server.stop()
        if self._trace is not None:
            await self._trace.stop()


# 同步入口：启动 CoreApp 事件循环
def run() -> None:
    asyncio.run(CoreApp().run())
