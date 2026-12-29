from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Protocol

import kama_claude
from kama_claude.core.acp.protocol import (
    ACP_PROTOCOL_VERSION,
    ERR_INTERNAL,
    ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    ERR_PARSE,
    ERR_SESSION_BUSY,
    build_acp_permission_options,
    classify_tool_kind,
    extract_acp_prompt_text,
    map_acp_permission_outcome,
    translate_history_to_acp_updates,
    translate_kama_event_to_acp,
)
from kama_claude.core.transport.socket_client import IpcError

logger = logging.getLogger(__name__)

_MAX_LINE_BYTES = 64 * 1024 * 1024  # 64 MB 帧上限，与 SocketClient 一致
_PERMISSION_RPC_TIMEOUT_S = 300.0
_MAX_TRACKED_RUNS = 2000


# 抽象 KamaClaude 守护进程客户端契约（生产为 SocketClient，单测可注入内存替身）
class DaemonClientProtocol(Protocol):
    # 注册守护进程事件回调
    def on_event(self, handler: Callable[[dict[str, Any]], Awaitable[None]]) -> None: ...

    # 向守护进程发送 JSON-RPC 命令并等待结果字典
    async def send_command(self, method: str, params: dict[str, Any]) -> dict[str, Any]: ...


# 将 ACP stdio JSON-RPC 2.0 双向协议桥接到本地 kama-core TCP 守护进程
class AcpBridge:
    # 初始化 ACP 桥接器，绑定守护进程客户端与线程/协程安全的行输出回调
    def __init__(
        self,
        daemon: DaemonClientProtocol,
        send_line: Callable[[str], Awaitable[None]],
        *,
        permission_timeout_s: float = _PERMISSION_RPC_TIMEOUT_S,
    ) -> None:
        if (
            isinstance(permission_timeout_s, bool)
            or not isinstance(permission_timeout_s, (int, float))
            or not math.isfinite(permission_timeout_s)
            or permission_timeout_s <= 0
        ):
            raise ValueError(
                "permission_timeout_s must be a positive finite number, "
                f"got {permission_timeout_s!r}"
            )
        self._daemon = daemon
        self._send_line = send_line
        self._permission_timeout_s = max(1.0, float(permission_timeout_s))
        self._write_lock = asyncio.Lock()
        self._initialized = False
        self._closing = False
        self._next_client_rpc_id = 1

        # 本桥接实例托管的 session 集合、并发运行中的 prompt 任务与取消标记
        self._sessions: set[str] = set()
        self._prompt_tasks: dict[str, asyncio.Task[None]] = {}
        self._cancelled_sessions: set[str] = set()

        # run_id / 子代理 run_id 到 session_id 的路由表与运行终态记录
        self._run_to_session: dict[str, str] = {}
        self._pending_goal_sessions: list[tuple[str, str]] = []
        self._run_finish_info: dict[str, tuple[str, str | None]] = {}
        self._run_finished_events: dict[str, asyncio.Event] = {}

        # Agent→Client 双向 RPC（如 session/request_permission）的挂起 Future 表
        self._pending_client_rpcs: dict[str, asyncio.Future[Any]] = {}
        self._pending_perm_rpcs_by_session: dict[str, set[str]] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()

        self._daemon.on_event(self._on_daemon_event)

    # 向 kama-core 订阅实时事件流，为接入编辑器做好准备
    async def start(self) -> None:
        await self._daemon.send_command(
            "event.subscribe", {"topics": ["*"], "scope": "global"}
        )

    # 取消全部运行中的 prompt、挂起权限请求与后台任务，干净释放桥接资源
    async def close(self) -> None:
        self._closing = True
        for rpc_id, fut in list(self._pending_client_rpcs.items()):
            if not fut.done():
                fut.set_result({"outcome": {"outcome": "cancelled"}})
            self._pending_client_rpcs.pop(rpc_id, None)
        self._pending_perm_rpcs_by_session.clear()

        tasks = list(self._prompt_tasks.values()) + list(self._bg_tasks)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._prompt_tasks.clear()
        self._bg_tasks.clear()

    # 串行向 stdout 发送单行 JSON-RPC 2.0 消息，避免并发通知与响应字节交错
    async def _send_json(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        async with self._write_lock:
            await self._send_line(line)

    # 向编辑器发送 JSON-RPC 成功响应
    async def _send_result(self, req_id: Any, result: dict[str, Any]) -> None:
        await self._send_json({"jsonrpc": "2.0", "id": req_id, "result": result})

    # 向编辑器发送 JSON-RPC 错误响应
    async def _send_error(self, req_id: Any, code: int, message: str) -> None:
        await self._send_json(
            {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}
        )

    # 向编辑器发送 JSON-RPC 通知（无 id）
    async def _send_notification(self, method: str, params: dict[str, Any]) -> None:
        await self._send_json({"jsonrpc": "2.0", "method": method, "params": params})

    # 向编辑器发起 Agent→Client 双向 JSON-RPC 请求并等待其响应
    async def _call_client(
        self,
        method: str,
        params: dict[str, Any],
        *,
        session_id: str | None = None,
    ) -> Any:
        rpc_id = f"kama-acp-{self._next_client_rpc_id}"
        self._next_client_rpc_id += 1
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending_client_rpcs[rpc_id] = fut
        if session_id is not None:
            self._pending_perm_rpcs_by_session.setdefault(session_id, set()).add(rpc_id)
        try:
            await self._send_json(
                {"jsonrpc": "2.0", "id": rpc_id, "method": method, "params": params}
            )
            return await asyncio.wait_for(fut, timeout=self._permission_timeout_s)
        finally:
            self._pending_client_rpcs.pop(rpc_id, None)
            if session_id is not None:
                bucket = self._pending_perm_rpcs_by_session.get(session_id)
                if bucket is not None:
                    bucket.discard(rpc_id)

    # 当底层流读到超过上限的帧时返回标准 JSON-RPC Invalid Request 错误
    async def handle_oversized_frame(self) -> None:
        await self._send_error(None, ERR_INVALID_REQUEST, "JSON-RPC frame exceeds size limit")

    # 处理来自编辑器 stdin 的单行 NDJSON 消息（请求、通知或双向 RPC 响应）
    async def handle_line(self, raw_line: str) -> None:
        if len(raw_line.encode("utf-8", errors="replace")) > _MAX_LINE_BYTES:
            await self.handle_oversized_frame()
            return
        line = raw_line.strip()
        if not line:
            return
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            await self._send_error(None, ERR_PARSE, f"Parse error: {exc}")
            return
        if not isinstance(msg, dict):
            await self._send_error(None, ERR_INVALID_REQUEST, "JSON-RPC message must be an object")
            return

        # 编辑器对 Agent→Client 双向请求的响应（必须含 result 或 error）
        if (
            "method" not in msg
            and "id" in msg
            and ("result" in msg or "error" in msg)
        ):
            raw_resp_id = msg["id"]
            if isinstance(raw_resp_id, bool) or not isinstance(raw_resp_id, (str, int)):
                return
            resp_id = str(raw_resp_id)
            fut = self._pending_client_rpcs.get(resp_id)
            if fut is not None and not fut.done():
                if "error" in msg and msg["error"] is not None:
                    fut.set_result({"outcome": {"outcome": "cancelled"}})
                else:
                    fut.set_result(msg.get("result"))
            return

        req_id = msg.get("id")
        if req_id is not None and (isinstance(req_id, bool) or not isinstance(req_id, (str, int))):
            await self._send_error(None, ERR_INVALID_REQUEST, "Invalid JSON-RPC id type")
            return
        has_id = req_id is not None

        method = msg.get("method")
        if not isinstance(method, str) or not method:
            if has_id:
                await self._send_error(req_id, ERR_INVALID_REQUEST, "Missing method")
            return

        raw_params = msg.get("params")
        if raw_params is not None and not isinstance(raw_params, dict):
            if has_id:
                await self._send_error(req_id, ERR_INVALID_PARAMS, "params must be an object")
            return
        params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}

        if not self._initialized and method != "initialize":
            if has_id:
                await self._send_error(
                    req_id,
                    ERR_INVALID_REQUEST,
                    "ACP bridge not initialized; call initialize first",
                )
            return

        if method == "initialize":
            await self._handle_initialize(req_id, has_id, params)
        elif method == "authenticate":
            if has_id:
                await self._send_result(req_id, {})
        elif method == "session/new":
            await self._handle_session_new(req_id, has_id, params)
        elif method == "session/load":
            await self._handle_session_load(req_id, has_id, params)
        elif method == "session/prompt":
            await self._handle_session_prompt(req_id, has_id, params)
        elif method == "session/cancel":
            await self._handle_session_cancel(req_id, has_id, params)
        elif method == "session/close":
            await self._handle_session_close(req_id, has_id, params)
        else:
            if has_id:
                await self._send_error(req_id, ERR_METHOD_NOT_FOUND, f"Unknown method: {method}")

    # 处理 ACP initialize 握手，协商协议版本并声明 Agent 能力
    async def _handle_initialize(
        self, req_id: Any, has_id: bool, params: dict[str, Any]
    ) -> None:
        self._initialized = True
        raw_ver = params.get("protocolVersion")
        negotiated = ACP_PROTOCOL_VERSION
        if isinstance(raw_ver, int) and not isinstance(raw_ver, bool) and raw_ver >= 1:
            negotiated = min(raw_ver, ACP_PROTOCOL_VERSION)
        if has_id:
            await self._send_result(
                req_id,
                {
                    "protocolVersion": negotiated,
                    "agentInfo": {"name": "kama-claude", "version": kama_claude.__version__},
                    "agentCapabilities": {
                        "loadSession": True,
                        "promptCapabilities": {
                            "embeddedContext": True,
                            "image": False,
                            "audio": False,
                        },
                    },
                    "authMethods": [],
                },
            )

    # 处理 ACP session/new，校验并清洗 cwd 后向 kama-core 创建 chat 会话
    async def _handle_session_new(
        self, req_id: Any, has_id: bool, params: dict[str, Any]
    ) -> None:
        cwd = params.get("cwd")
        title = "acp"
        if cwd is not None:
            if not isinstance(cwd, str) or any(ch in cwd for ch in ("\x00", "\r", "\n")):
                if has_id:
                    await self._send_error(
                        req_id, ERR_INVALID_PARAMS, "cwd must be a valid path without control chars"
                    )
                return
            cleaned_cwd = "".join(c for c in cwd.strip() if ord(c) >= 32)
            base = Path(cleaned_cwd).name if cleaned_cwd else ""
            if base:
                title = f"acp:{base[:32]}"
        try:
            res = await self._daemon.send_command(
                "session.create", {"mode": "chat", "title": title}
            )
            sid = str(res["session_id"])
        except Exception as exc:
            if has_id:
                await self._send_error(req_id, ERR_INTERNAL, f"session.create failed: {exc}")
            return
        self._sessions.add(sid)
        if has_id:
            await self._send_result(req_id, {"sessionId": sid})

    # 处理 ACP session/load，恢复历史会话并将历史消息以 session/update 回放给编辑器
    async def _handle_session_load(
        self, req_id: Any, has_id: bool, params: dict[str, Any]
    ) -> None:
        sid = params.get("sessionId")
        if not isinstance(sid, str) or not sid.strip():
            if has_id:
                await self._send_error(req_id, ERR_INVALID_PARAMS, "sessionId is required")
            return
        sid = sid.strip()
        try:
            await self._daemon.send_command("session.resume", {"session_id": sid})
            hist = await self._daemon.send_command("session.get_history", {"session_id": sid})
        except IpcError as exc:
            if has_id:
                await self._send_error(req_id, exc.code, str(exc))
            return
        except Exception as exc:
            if has_id:
                await self._send_error(req_id, ERR_INTERNAL, f"session.load failed: {exc}")
            return

        self._sessions.add(sid)
        messages = hist.get("messages")
        if isinstance(messages, list):
            for update in translate_history_to_acp_updates(messages):
                await self._send_notification(
                    "session/update", {"sessionId": sid, "update": update}
                )
        if has_id:
            await self._send_result(req_id, {})

    # 处理 ACP session/prompt：在独立 Task 中执行，确保 stdin 循环可并发接收 cancel 与权限响应
    async def _handle_session_prompt(
        self, req_id: Any, has_id: bool, params: dict[str, Any]
    ) -> None:
        sid = params.get("sessionId")
        if not isinstance(sid, str) or not sid.strip():
            if has_id:
                await self._send_error(req_id, ERR_INVALID_PARAMS, "sessionId is required")
            return
        sid = sid.strip()
        if sid not in self._sessions:
            if has_id:
                await self._send_error(req_id, ERR_INVALID_PARAMS, f"Unknown sessionId: {sid}")
            return

        existing = self._prompt_tasks.get(sid)
        if existing is not None and not existing.done():
            if has_id:
                await self._send_error(
                    req_id, ERR_SESSION_BUSY, f"Session {sid} already has an active prompt"
                )
            return

        try:
            content = extract_acp_prompt_text(params.get("prompt"))
        except ValueError as exc:
            if has_id:
                await self._send_error(req_id, ERR_INVALID_PARAMS, str(exc))
            return
        if not content.strip():
            if has_id:
                await self._send_error(req_id, ERR_INVALID_PARAMS, "prompt text must not be empty")
            return

        self._cancelled_sessions.discard(sid)
        task = asyncio.create_task(self._run_prompt_task(req_id, has_id, sid, content))
        self._prompt_tasks[sid] = task

    # 后台执行单个 session/prompt：转发消息至 kama-core 并在完成后准确回传 stopReason 或错误
    async def _run_prompt_task(
        self,
        req_id: Any,
        has_id: bool,
        sid: str,
        content: str,
    ) -> None:
        run_id = ""
        try:
            res = await self._daemon.send_command(
                "session.send_message", {"session_id": sid, "content": content}
            )
            run_id = str(res.get("run_id", ""))
            if run_id:
                self._bind_run_session(run_id, sid)
                # 若广播队列中的 run.finished 晚于 RPC 响应 1 个 tick，短暂等待对齐状态
                if run_id not in self._run_finish_info:
                    ev = self._run_finished_events.setdefault(run_id, asyncio.Event())
                    try:
                        await asyncio.wait_for(ev.wait(), timeout=0.05)
                    except TimeoutError:
                        pass
        except asyncio.CancelledError:
            if has_id and not self._closing:
                try:
                    await self._send_result(req_id, {"stopReason": "cancelled"})
                except Exception:
                    pass
            raise
        except IpcError as exc:
            if has_id:
                await self._send_error(req_id, exc.code, str(exc))
            return
        except Exception as exc:
            if has_id:
                await self._send_error(req_id, ERR_INTERNAL, f"session.send_message failed: {exc}")
            return
        finally:
            self._pending_goal_sessions = [
                pair for pair in self._pending_goal_sessions if pair != (sid, content)
            ]
            if run_id:
                self._run_finished_events.pop(run_id, None)
            if self._prompt_tasks.get(sid) is asyncio.current_task():
                self._prompt_tasks.pop(sid, None)

        finish_info = self._run_finish_info.pop(run_id, None) if run_id else None
        if sid in self._cancelled_sessions:
            if has_id:
                await self._send_result(req_id, {"stopReason": "cancelled"})
            return

        if finish_info is not None:
            status, reason = finish_info
            if reason == "cancelled":
                if has_id:
                    await self._send_result(req_id, {"stopReason": "cancelled"})
                return
            if reason == "exceeded_max_steps":
                if has_id:
                    await self._send_result(req_id, {"stopReason": "max_turn_requests"})
                return
            if status == "failed" and reason == "budget_exceeded":
                if has_id:
                    await self._send_result(req_id, {"stopReason": "max_tokens"})
                return
            if status == "failed":
                if has_id:
                    await self._send_error(
                        req_id,
                        ERR_INTERNAL,
                        f"Agent run failed (reason={reason or 'unknown'})",
                    )
                return

        if has_id:
            await self._send_result(req_id, {"stopReason": "end_turn"})

    # 解除指定会话所有挂起权限审批的 Future（fail-closed 为 cancelled）
    def _cancel_session_permissions(self, sid: str) -> None:
        for rpc_id in list(self._pending_perm_rpcs_by_session.pop(sid, set())):
            fut = self._pending_client_rpcs.get(rpc_id)
            if fut is not None and not fut.done():
                fut.set_result({"outcome": {"outcome": "cancelled"}})

    # 处理 ACP session/cancel：仅允许取消本桥接托管会话，解除挂起权限并转发 run.cancel
    async def _handle_session_cancel(
        self, req_id: Any, has_id: bool, params: dict[str, Any]
    ) -> None:
        sid = params.get("sessionId")
        if not isinstance(sid, str) or not sid.strip():
            if has_id:
                await self._send_error(req_id, ERR_INVALID_PARAMS, "sessionId is required")
            return
        sid = sid.strip()
        if sid not in self._sessions:
            if has_id:
                await self._send_error(req_id, ERR_INVALID_PARAMS, f"Unknown sessionId: {sid}")
            return
        self._cancelled_sessions.add(sid)
        self._cancel_session_permissions(sid)
        try:
            await self._daemon.send_command("run.cancel", {"session_id": sid})
        except Exception:
            logger.debug("acp: run.cancel failed for session %s", sid, exc_info=True)
        if has_id:
            await self._send_result(req_id, {})

    # 处理可选的 session/close：校验归属、释放挂起审批与任务、关闭 kama-core 会话并透传错误码
    async def _handle_session_close(
        self, req_id: Any, has_id: bool, params: dict[str, Any]
    ) -> None:
        sid = params.get("sessionId")
        if not isinstance(sid, str) or not sid.strip():
            if has_id:
                await self._send_error(req_id, ERR_INVALID_PARAMS, "sessionId is required")
            return
        sid = sid.strip()
        if sid not in self._sessions:
            if has_id:
                await self._send_error(req_id, ERR_INVALID_PARAMS, f"Unknown sessionId: {sid}")
            return
        self._cancelled_sessions.add(sid)
        self._cancel_session_permissions(sid)
        active_task = self._prompt_tasks.pop(sid, None)
        if active_task is not None and not active_task.done():
            active_task.cancel()
        try:
            await self._daemon.send_command("session.close", {"session_id": sid})
        except IpcError as exc:
            if has_id:
                await self._send_error(req_id, exc.code, str(exc))
            return
        except Exception as exc:
            if has_id:
                await self._send_error(req_id, ERR_INTERNAL, f"session.close failed: {exc}")
            return
        self._sessions.discard(sid)
        self._cancelled_sessions.discard(sid)
        self._pending_goal_sessions = [
            pair for pair in self._pending_goal_sessions if pair[0] != sid
        ]
        for rid in [r for r, s in self._run_to_session.items() if s == sid]:
            self._run_to_session.pop(rid, None)
            self._run_finish_info.pop(rid, None)
            self._run_finished_events.pop(rid, None)
        if has_id:
            await self._send_result(req_id, {})

    # 登记 run_id 与 session_id 的映射并限制缓存上限，防止长驻桥接进程内存膨胀
    def _bind_run_session(self, run_id: str, session_id: str) -> None:
        self._run_to_session[run_id] = session_id
        while len(self._run_to_session) > _MAX_TRACKED_RUNS:
            oldest = next(iter(self._run_to_session))
            self._run_to_session.pop(oldest, None)
            self._run_finish_info.pop(oldest, None)
            self._run_finished_events.pop(oldest, None)

    # 解析事件所属 ACP session_id（优先显式 session_id/run_id 与父子链，不抢占外部客户端）
    def _resolve_event_session(self, event: dict[str, Any]) -> str | None:
        etype = event.get("type")
        explicit_sid = event.get("session_id")
        if isinstance(explicit_sid, str) and explicit_sid in self._sessions:
            rid = event.get("run_id")
            if isinstance(rid, str) and rid:
                self._bind_run_session(rid, explicit_sid)
            elif etype == "session.message_received":
                # 仅兼容未携带 run_id 的旧守护进程事件
                content = str(event.get("content", ""))
                self._pending_goal_sessions.append((explicit_sid, content))
            return explicit_sid

        rid = event.get("run_id")
        if isinstance(rid, str) and rid:
            if rid in self._run_to_session:
                return self._run_to_session[rid]
            parent_rid = event.get("parent_run_id")
            if isinstance(parent_rid, str) and parent_rid in self._run_to_session:
                sid = self._run_to_session[parent_rid]
                self._bind_run_session(rid, sid)
                return sid
            if etype == "run.started" and self._pending_goal_sessions:
                goal = str(event.get("goal", ""))
                for idx, (cand_sid, cand_content) in enumerate(self._pending_goal_sessions):
                    if cand_content == goal:
                        self._pending_goal_sessions.pop(idx)
                        self._bind_run_session(rid, cand_sid)
                        return cand_sid
                if len(self._pending_goal_sessions) == 1:
                    cand_sid, _ = self._pending_goal_sessions.pop(0)
                    self._bind_run_session(rid, cand_sid)
                    return cand_sid
        return None

    # 消费 kama-core 推送事件：仅处理本桥接托管会话事件，转发 session/update 与双向权限审批
    async def _on_daemon_event(self, event: dict[str, Any]) -> None:
        if not isinstance(event, dict):
            return
        etype = event.get("type")
        sid = self._resolve_event_session(event)
        if sid is None:
            return

        if etype == "run.finished":
            rid = str(event.get("run_id", ""))
            if rid:
                raw_reason = event.get("reason")
                self._run_finish_info[rid] = (
                    str(event.get("status", "success")),
                    str(raw_reason) if raw_reason is not None else None,
                )
                while len(self._run_finish_info) > _MAX_TRACKED_RUNS:
                    oldest = next(iter(self._run_finish_info))
                    self._run_finish_info.pop(oldest, None)
                ev = self._run_finished_events.get(rid)
                if ev is not None:
                    ev.set()
            return

        if etype == "permission.requested":
            task = asyncio.create_task(self._handle_permission_request(sid, event))
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)
            return

        update = translate_kama_event_to_acp(event)
        if update is not None:
            await self._send_notification(
                "session/update", {"sessionId": sid, "update": update}
            )

    # 将 kama-core 的权限审批事件桥接为 ACP session/request_permission，并把决策回传守护进程
    async def _handle_permission_request(self, sid: str, event: dict[str, Any]) -> None:
        tool_use_id = str(event.get("tool_use_id", "")).strip()
        if not tool_use_id:
            return
        tool_name = str(event.get("tool_name", ""))
        params = event.get("params")
        preview = str(event.get("param_preview", ""))
        title = f"{tool_name}({preview})" if preview else (tool_name or "tool")

        decision = "deny_once"
        try:
            resp = await self._call_client(
                "session/request_permission",
                {
                    "sessionId": sid,
                    "toolCall": {
                        "toolCallId": tool_use_id,
                        "title": title,
                        "kind": classify_tool_kind(tool_name),
                        "status": "pending",
                        "rawInput": dict(params) if isinstance(params, dict) else {},
                    },
                    "options": build_acp_permission_options(),
                },
                session_id=sid,
            )
            decision = map_acp_permission_outcome(resp)
        except (TimeoutError, asyncio.CancelledError):
            decision = "deny_once"
        except Exception:
            logger.debug("acp: session/request_permission failed", exc_info=True)
            decision = "deny_once"

        if self._closing:
            return
        try:
            await self._daemon.send_command(
                "permission.respond",
                {"tool_use_id": tool_use_id, "decision": decision},
            )
        except Exception:
            logger.debug("acp: failed to forward permission.respond", exc_info=True)
