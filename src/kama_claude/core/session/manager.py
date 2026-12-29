from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kama_claude.core.bus.envelope import HandlerError
from kama_claude.core.bus.events import (
    CheckpointRewoundEvent,
    SessionClosedEvent,
    SessionCreatedEvent,
    SessionMessageReceivedEvent,
    SessionResumedEvent,
    SessionWaitingForInputEvent,
    SkillInvokedEvent,
)
from kama_claude.core.events.bus import EventBus
from kama_claude.core.runs import new_run_id
from kama_claude.core.session.model import Session, SessionMode
from kama_claude.core.session.store import SessionStore
from kama_claude.core.skills.loader import SkillLoader

if TYPE_CHECKING:
    from kama_claude.core.checkpoint import RewindMode, RewindResult
    from kama_claude.core.llm.base import LLMProvider
    from kama_claude.core.llm.router import CostTracker
    from kama_claude.core.runner import AgentRunner

SESSION_NOT_FOUND = -32010
SESSION_CLOSED = -32011
SESSION_BUSY = -32012


# 返回当前 UTC 时间的 ISO 8601 字符串
def _now() -> str:
    return datetime.now(UTC).isoformat()


class SessionManager:
    # 初始化会话管理器，接入存储、runner 工厂、事件总线及可选的压缩用 LLM provider
    def __init__(
        self,
        store: SessionStore,
        runner_factory: Callable[[], AgentRunner],
        bus: EventBus,
        provider: LLMProvider | None = None,
        provider_factory: Callable[[], LLMProvider] | None = None,
        session_provider_factory: Callable[[CostTracker], LLMProvider] | None = None,
        workspace_root: Path | None = None,
    ) -> None:
        self._store = store
        self._runner_factory = runner_factory
        self._bus = bus
        self._provider = provider
        self._provider_factory = provider_factory
        self._session_provider_factory = session_provider_factory
        self._workspace_root = workspace_root
        self._sessions: dict[str, Session] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._cost_trackers: dict[str, CostTracker] = {}
        self._active_run_tasks: dict[str, asyncio.Task[Any]] = {}
        self._session_active_run: dict[str, str] = {}
        self._cancel_requested: set[str] = set()
        self._skill_loader = SkillLoader()
        self._load_existing_sessions()

    # 获取或创建指定 session 的跨轮共享成本追踪器，确保 chat 多轮与压缩共用预算池
    def _get_cost_tracker(self, sid: str) -> CostTracker:
        tracker = self._cost_trackers.get(sid)
        if tracker is None:
            from kama_claude.core.llm.router import CostTracker

            tracker = CostTracker()
            self._cost_trackers[sid] = tracker
        return tracker

    # 启动时从磁盘恢复历史 session 索引，将异常中断残留的 active 会话归一为可恢复状态
    def _load_existing_sessions(self) -> None:
        for session in self._store.list_sessions():
            if session.status == "active":
                session.status = "waiting_for_input" if session.mode == "chat" else "closed"
                self._store.write_meta(session)
            self._sessions[session.id] = session
            self._locks[session.id] = asyncio.Lock()

    # 列出全部或未关闭的 session 摘要（按 updated_at 降序）
    def list_sessions(self, *, include_closed: bool = False) -> list[dict[str, Any]]:
        items = [
            s
            for s in self._sessions.values()
            if include_closed or s.status != "closed"
        ]
        items.sort(key=lambda s: s.updated_at, reverse=True)
        return [
            {
                "session_id": s.id,
                "mode": s.mode,
                "status": s.status,
                "title": s.title,
                "created_at": s.created_at,
                "updated_at": s.updated_at,
                "run_count": len(s.run_ids),
            }
            for s in items
        ]

    # 恢复指定 session（校验 sid 防止路径逃逸，支持从磁盘按需加载及重开已关闭 chat 会话）
    async def resume(self, sid: str) -> Session:
        if (
            not sid
            or sid in (".", "..")
            or any(ch in sid for ch in ("/", "\\", ":", "\x00"))
        ):
            raise HandlerError(SESSION_NOT_FOUND, "session not found")
        try:
            root = self._store.root.resolve()
            sess_dir = self._store.session_dir(sid).resolve()
            if not sess_dir.is_relative_to(root) or sess_dir == root:
                raise HandlerError(SESSION_NOT_FOUND, "session not found")
        except HandlerError:
            raise
        except (OSError, RuntimeError) as exc:
            raise HandlerError(SESSION_NOT_FOUND, "session not found") from exc
        session = self._sessions.get(sid)
        if session is None:
            meta_path = self._store.session_dir(sid) / "meta.json"
            if not meta_path.exists():
                raise HandlerError(SESSION_NOT_FOUND, "session not found")
            try:
                session = self._store.read_meta(sid)
            except (OSError, ValueError, KeyError) as exc:
                raise HandlerError(SESSION_NOT_FOUND, f"invalid session meta: {exc}") from exc
            self._sessions[sid] = session
            self._locks[sid] = asyncio.Lock()

        lock = self._locks[sid]
        if lock.locked():
            raise HandlerError(SESSION_BUSY, "session busy")
        async with lock:
            if session.status == "closed":
                if session.mode != "chat":
                    raise HandlerError(SESSION_CLOSED, "cannot resume closed one_shot session")
                session.status = "waiting_for_input"
                session.updated_at = _now()
                self._store.write_meta(session)
            await self._bus.publish(SessionResumedEvent(session_id=sid, ts=_now()))
            return session

    # 根据活跃 run_id 反查所属 session_id，便于仅传 run_id 取消时同步清理挂起审批
    def session_id_for_run(self, run_id: str) -> str | None:
        for sid, active_rid in self._session_active_run.items():
            if active_rid == run_id:
                return sid
        return None

    # 请求取消指定 run_id 或 session_id 当前运行中的 agent 任务，返回 (是否命中取消, target_run_id)
    def cancel_run(
        self,
        *,
        run_id: str | None = None,
        session_id: str | None = None,
    ) -> tuple[bool, str]:
        target_run_id = run_id
        if not target_run_id and session_id:
            target_run_id = self._session_active_run.get(session_id)
        if not target_run_id:
            return False, ""
        task = self._active_run_tasks.get(target_run_id)
        if task is None or task.done():
            return False, target_run_id
        self._cancel_requested.add(target_run_id)
        task.cancel()
        return True, target_run_id

    # 创建新 session 并写入 meta.json
    async def create(self, mode: SessionMode, title: str = "") -> Session:
        sid = f"sess-{uuid.uuid4().hex[:12]}"
        ts = _now()
        session = Session(
            id=sid,
            mode=mode,
            status="active",
            title=title,
            created_at=ts,
            updated_at=ts,
            run_ids=[],
        )
        self._sessions[sid] = session
        self._locks[sid] = asyncio.Lock()
        self._store.write_meta(session)
        await self._bus.publish(SessionCreatedEvent(session_id=sid, mode=mode, ts=ts))
        return session

    # 处理用户消息，追加 thread 并启动一次 agent run
    async def send_message(self, sid: str, content: str, *, run_id: str | None = None) -> str:
        session = self._get_session(sid)
        lock = self._locks[sid]
        if lock.locked():
            raise HandlerError(SESSION_BUSY, "session busy")

        async with lock:
            if session.status == "closed":
                raise HandlerError(SESSION_CLOSED, "session already closed")

            if session.status == "waiting_for_input":
                await self._bus.publish(SessionResumedEvent(session_id=sid, ts=_now()))

            run_id = run_id or new_run_id()
            # 在写入本轮 user 消息与执行工具前创建检查点，记录精确回滚基线
            from kama_claude.core.checkpoint import CheckpointStore

            cp_store = CheckpointStore(
                self._store.session_dir(sid),
                sid,
                workspace_root=self._workspace_root,
            )
            pre_turn_count = len(self._store.read_messages(sid))
            checkpoint = cp_store.create_checkpoint(
                run_id=run_id,
                label=content.strip(),
                message_count=pre_turn_count,
            )

            self._store.append_message(sid, "user", content)
            await self._bus.publish(
                SessionMessageReceivedEvent(
                    session_id=sid, content=content, run_id=run_id, ts=_now()
                )
            )

            if not session.title:
                session.title = content[:40]

            session.run_ids.append(run_id)
            session.updated_at = _now()
            self._store.write_meta(session)

            # Skill 解析：检测 "/" 前缀，将 $ARGUMENTS 渲染到系统提示词并提取工具白名单
            goal = content
            system_prompt_override: str | None = None
            tool_whitelist: list[str] | None = None
            if content.startswith("/"):
                # 解析 skill 名称和参数
                parts = content[1:].split(None, 1)
                skill_name = parts[0] if parts else ""
                arguments = parts[1] if len(parts) > 1 else ""
                skill = self._skill_loader.resolve(skill_name) if skill_name else None
                if skill is not None:
                    rendered = self._skill_loader.render_prompt(skill, arguments)
                    goal = rendered
                    system_prompt_override = rendered
                    tool_whitelist = skill.allowed_tools or None
                    await self._bus.publish(
                        SkillInvokedEvent(
                            skill_name=skill_name,
                            arguments=arguments,
                            run_id=run_id,
                            ts=_now(),
                        )
                    )

            runner = self._runner_factory()
            if hasattr(runner, "set_cost_tracker"):
                runner.set_cost_tracker(self._get_cost_tracker(sid))
            if hasattr(runner, "set_before_write_hook"):
                cp_id = checkpoint.id

                # 在写/改文件前记录该文件在本轮修改前的首次快照
                def _record_before_write(path: Path) -> None:
                    cp_store.record_file_before_mutation(cp_id, path)

                runner.set_before_write_hook(_record_before_write)
            run_task = asyncio.create_task(
                runner.run_and_capture(
                    goal,
                    run_id=run_id,
                    session=session,
                    store=self._store,
                    system_prompt_override=system_prompt_override,
                    tool_whitelist=tool_whitelist,
                )
            )
            self._active_run_tasks[run_id] = run_task
            self._session_active_run[sid] = run_id
            try:
                await run_task
            except asyncio.CancelledError:
                if run_id in self._cancel_requested:
                    # 用户显式发起 run.cancel：保留会话为可继续输入状态，正常返回 run_id
                    pass
                else:
                    # 外层协程（如 daemon 停机）被取消：级联取消内层 run_task 后继续上抛
                    if not run_task.done():
                        run_task.cancel()
                        await asyncio.gather(run_task, return_exceptions=True)
                    raise
            finally:
                self._active_run_tasks.pop(run_id, None)
                if self._session_active_run.get(sid) == run_id:
                    self._session_active_run.pop(sid, None)
                self._cancel_requested.discard(run_id)

            session.updated_at = _now()
            if session.mode == "one_shot":
                session.status = "closed"
                await self._bus.publish(SessionClosedEvent(session_id=sid, ts=session.updated_at))
            else:
                session.status = "waiting_for_input"
                await self._bus.publish(
                    SessionWaitingForInputEvent(
                        session_id=sid,
                        last_run_id=run_id,
                        ts=session.updated_at,
                    )
                )
            self._store.write_meta(session)
            return run_id

    # 关闭指定 session 并更新 meta.json
    async def close(self, sid: str) -> None:
        session = self._get_session(sid)
        lock = self._locks[sid]
        if lock.locked():
            raise HandlerError(SESSION_BUSY, "session busy")
        async with lock:
            session.status = "closed"
            session.updated_at = _now()
            self._store.write_meta(session)
            await self._bus.publish(SessionClosedEvent(session_id=sid, ts=session.updated_at))

    # 延迟获取用于手动压缩的 LLM provider，优先绑定会话级共享成本追踪器
    def _resolve_provider(self, sid: str) -> LLMProvider | None:
        if self._provider is not None:
            return self._provider
        if self._session_provider_factory is not None:
            try:
                return self._session_provider_factory(self._get_cost_tracker(sid))
            except (SystemExit, Exception) as exc:
                raise HandlerError(-32020, f"provider not available: {exc}") from exc
        if self._provider_factory is not None:
            try:
                self._provider = self._provider_factory()
            except (SystemExit, Exception) as exc:
                raise HandlerError(-32020, f"provider not available: {exc}") from exc
            return self._provider
        return None

    # 手动压缩指定 session 的 thread，写摘要文件、发布事件并持久化到 thread.jsonl
    async def compact(self, sid: str, focus: str = "") -> Any:
        self._get_session(sid)
        lock = self._locks[sid]
        if lock.locked():
            raise HandlerError(SESSION_BUSY, "session busy")
        provider = self._resolve_provider(sid)
        if provider is None:
            raise HandlerError(-32020, "provider not available for compaction")
        async with lock:
            from kama_claude.core.bus.commands import SessionCompactResult
            from kama_claude.core.bus.events import ContextCompactedEvent
            from kama_claude.core.compact.compactor import Compactor

            messages = self._store.read_messages(sid)
            if not messages:
                raise HandlerError(-32021, "nothing to compact: session history is empty")
            session_dir = self._store.session_dir(sid)
            compactor = Compactor(
                self._bus,
                session_dir,
                sid,
                tool_result_limit=self._store.tool_result_limit,
                tool_result_keep=self._store.tool_result_keep,
            )
            result = await compactor.compact_messages(messages, provider, focus=focus)
            if result is None:
                raise HandlerError(-32021, "compaction failed or not beneficial")
            compactor._write_summary(result.summary_text)
            self._store.write_compacted(
                sid,
                [
                    {"role": "user", "content": result.summary_text},
                    {
                        "role": "assistant",
                        "content": "Understood, I'll continue from this summary.",
                    },
                ],
            )
            await self._bus.publish(
                ContextCompactedEvent(
                    session_id=sid,
                    run_id="manual-compact",
                    original_tokens=result.original_token_estimate,
                    summary_tokens=result.summary_tokens,
                    ts=_now(),
                )
            )
            return SessionCompactResult(
                summary_tokens=result.summary_tokens,
                saved_tokens=max(0, result.original_token_estimate - result.summary_tokens),
            )

    # 列出指定会话的所有可回滚检查点（最新在前）
    async def list_checkpoints(self, sid: str) -> list[dict[str, Any]]:
        from kama_claude.core.checkpoint import CheckpointStore

        self._get_session(sid)
        cp_store = CheckpointStore(
            self._store.session_dir(sid),
            sid,
            workspace_root=self._workspace_root,
        )
        return cp_store.list_checkpoints()

    # 将指定会话的代码与/或对话回滚至目标检查点，并发布 checkpoint.rewound 事件
    async def rewind(
        self,
        sid: str,
        checkpoint_id: str = "last",
        mode: RewindMode = "both",
    ) -> RewindResult:
        from kama_claude.core.checkpoint import CheckpointStore

        self._get_session(sid)
        lock = self._locks[sid]
        if lock.locked():
            raise HandlerError(SESSION_BUSY, "session busy")
        async with lock:
            cp_store = CheckpointStore(
                self._store.session_dir(sid),
                sid,
                workspace_root=self._workspace_root,
            )
            try:
                result = cp_store.rewind(checkpoint_id, mode=mode)
            except (ValueError, PermissionError, OSError) as exc:
                raise HandlerError(-32030, str(exc)) from exc
            await self._bus.publish(
                CheckpointRewoundEvent(
                    session_id=sid,
                    checkpoint_id=result.checkpoint_id,
                    mode=result.mode,
                    restored_files=result.restored_files,
                    deleted_files=result.deleted_files,
                    conversation_restored=result.conversation_restored,
                    ts=_now(),
                )
            )
            return result

    # 读取指定 session 的完整 thread 历史
    async def get_history(self, sid: str) -> list[dict[str, Any]]:
        self._get_session(sid)
        return self._store.read_messages(sid)

    # 从内存索引取 session，不存在时抛 JSON-RPC 结构化错误
    def _get_session(self, sid: str) -> Session:
        session = self._sessions.get(sid)
        if session is None:
            raise HandlerError(SESSION_NOT_FOUND, "session not found")
        return session
