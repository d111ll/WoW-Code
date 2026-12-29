from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import struct
from collections import deque
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import parse_qs, unquote, urlparse

from pydantic import BaseModel

import kama_claude
from kama_claude.core.events.bus import EventBus
from kama_claude.core.permissions.manager import PermissionManager
from kama_claude.core.session.manager import SessionManager
from kama_claude.core.transport.socket_client import IpcError, SocketClient
from kama_claude.core.web.analytics import (
    TraceAnalytics,
    event_to_trace_record,
    load_trace_records,
    merge_trace_records,
)
from kama_claude.core.web.ui import render_dashboard_html

logger = logging.getLogger(__name__)

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_MAX_HEADER_BYTES = 16 * 1024
_MAX_HEADERS = 64
_MAX_BODY_BYTES = 256 * 1024
_MAX_HTTP_CONNS = 256
_MAX_WS_CLIENTS = 64
_MAX_WS_FRAME_BYTES = 64 * 1024
_WS_QUEUE_SIZE = 256
_LIVE_BUFFER_MAX = 4096
_HTTP_IO_TIMEOUT_S = 10.0
_RPC_TIMEOUT_S = 10.0

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_VALID_DECISIONS: frozenset[str] = frozenset(
    {"allow_once", "always_allow", "deny_once", "always_deny"}
)
_SINGLE_VALUE_HEADERS: frozenset[str] = frozenset(
    {
        "host",
        "content-length",
        "origin",
        "sec-fetch-site",
        "authorization",
        "transfer-encoding",
        "upgrade",
        "sec-websocket-key",
        "sec-websocket-version",
    }
)


class DaemonUnavailableError(RuntimeError):
    """守护进程断连、超时或不可达时抛出，由 HTTP 层统一转换为 503"""


# 去除 IPv6 方括号并规范化为小写主机名
def _strip_host_brackets(host: str) -> str:
    raw = host.strip().lower()
    if raw.startswith("[") and raw.endswith("]") and len(raw) >= 3:
        return raw[1:-1]
    return raw


# 判断主机字符串是否为本机回环地址（兼容带/不带方括号的 IPv6 ::1）
def is_loopback_host(host: str) -> bool:
    return _strip_host_brackets(host) in _LOOPBACK_HOSTS


# 严格解析 HTTP Host 头为 (无方括号小写主机名, 可选整数端口)；畸形值返回 None
def _parse_host_header(host_header: str) -> tuple[str, int | None] | None:
    raw = host_header.strip()
    if not raw or any(ch.isspace() or ord(ch) < 32 for ch in raw):
        return None
    if raw.startswith("["):
        end = raw.find("]")
        if end <= 1:
            return None
        host_part = raw[1:end].lower()
        rest = raw[end + 1 :]
        if not rest:
            return host_part, None
        if not rest.startswith(":"):
            return None
        port_str = rest[1:]
        if not port_str or not port_str.isascii() or not port_str.isdigit():
            return None
        port_val = int(port_str)
        if not (1 <= port_val <= 65535):
            return None
        return host_part, port_val
    if ":" in raw:
        host_part, port_str = raw.rsplit(":", 1)
        if not host_part or ":" in host_part:
            return None
        if not port_str or not port_str.isascii() or not port_str.isdigit():
            return None
        port_val = int(port_str)
        if not (1 <= port_val <= 65535):
            return None
        return host_part.lower(), port_val
    return raw.lower(), None


# 校验路径参数段安全（禁止空值、斜杠、反斜杠、.. 与控制字符）
def _is_safe_path_segment(seg: str) -> bool:
    if not seg or seg in (".", ".."):
        return False
    return not any(ch in ("/", "\\") or ord(ch) < 32 for ch in seg)


# 计算 RFC 6455 Sec-WebSocket-Accept 握手校验值
def compute_ws_accept(key: str) -> str:
    digest = hashlib.sha1((key.strip() + _WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


# 将控制帧或文本载荷编码为 RFC 6455 服务端帧（服务端帧不加掩码）
def encode_ws_frame(opcode: int, payload: bytes) -> bytes:
    header = bytearray([0x80 | (opcode & 0x0F)])
    length = len(payload)
    if length < 126:
        header.append(length)
    elif length <= 0xFFFF:
        header.append(126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", length))
    return bytes(header) + payload


# 从 StreamReader 读取一帧 RFC 6455 客户端帧；覆盖半包断连、MSB 校验、控制帧优先规则与载荷上限
async def read_ws_frame(reader: asyncio.StreamReader) -> tuple[bool, int, bytes] | None:
    try:
        head = await reader.readexactly(2)
        b0, b1 = head[0], head[1]
        fin = bool(b0 & 0x80)
        rsv = b0 & 0x70
        if rsv != 0:
            raise ValueError("protocol_error: non-zero RSV bits")
        opcode = b0 & 0x0F
        masked = bool(b1 & 0x80)
        if not masked:
            raise ValueError("protocol_error: client frame must be masked")
        length = b1 & 0x7F
        if length == 126:
            ext = await reader.readexactly(2)
            length = struct.unpack("!H", ext)[0]
        elif length == 127:
            ext = await reader.readexactly(8)
            length = struct.unpack("!Q", ext)[0]
            if length & (1 << 63):
                raise ValueError("protocol_error: 64-bit length MSB must be 0")
        # RFC 6455 §5.5：控制帧规则（禁分片且 <= 125B）必须优先于通用载荷大小限制返回 1002
        if opcode >= 0x8 and (not fin or length > 125):
            raise ValueError("protocol_error: control frame must not be fragmented or > 125 bytes")
        if length > _MAX_WS_FRAME_BYTES:
            raise OverflowError("message_too_big")
        mask_key = await reader.readexactly(4)
        raw = await reader.readexactly(length) if length > 0 else b""
    except (asyncio.IncompleteReadError, ConnectionError, OSError):
        return None
    unmasked = bytes(raw[i] ^ mask_key[i & 3] for i in range(length))
    return fin, opcode, unmasked


class LiveDaemonBackend(Protocol):
    # 返回是否已连接到活跃守护进程
    @property
    def connected(self) -> bool: ...

    # 注册实时事件回调
    def subscribe_events(self, handler: Callable[[dict[str, Any]], Awaitable[None]]) -> None: ...

    # 取消实时事件回调
    def unsubscribe_events(self, handler: Callable[[dict[str, Any]], Awaitable[None]]) -> None: ...

    # 列出会话列表
    async def list_sessions(self, *, include_closed: bool = True) -> list[dict[str, Any]]: ...

    # 获取指定会话历史消息
    async def get_session_history(self, session_id: str) -> list[dict[str, Any]]: ...

    # 创建新会话
    async def create_session(self, *, mode: str = "chat", title: str = "") -> dict[str, Any]: ...

    # 向会话发送消息（异步启动，不阻塞 HTTP）
    async def send_message(self, session_id: str, content: str) -> dict[str, Any]: ...

    # 取消运行中的 run
    async def cancel_run(self, run_id: str) -> dict[str, Any]: ...

    # 响应权限审批请求
    async def respond_permission(self, tool_use_id: str, decision: str) -> dict[str, Any]: ...

    # 释放后端资源
    async def close(self) -> None: ...


class InProcessCoreBackend:
    # 将 Web 可观测控制台直接绑定到进程内 CoreApp 的 EventBus、SessionManager 与 PermissionManager
    def __init__(
        self,
        *,
        bus: EventBus,
        sessions: SessionManager | None,
        permission_manager: PermissionManager | None,
    ) -> None:
        self._bus = bus
        self._sessions = sessions
        self._permission_manager = permission_manager
        self._handlers: dict[
            Callable[[dict[str, Any]], Awaitable[None]],
            Callable[[BaseModel], Awaitable[None]],
        ] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    # 返回进程内守护进程是否就绪
    @property
    def connected(self) -> bool:
        return self._sessions is not None

    # 订阅进程内 EventBus 并将 Pydantic 事件转为字典推送给 Web 服务
    def subscribe_events(self, handler: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        if handler in self._handlers:
            return

        # 将 EventBus 事件对象序列化为 dict 后交给 Web 回调
        async def _adapter(event: BaseModel) -> None:
            await handler(event.model_dump())

        self._handlers[handler] = _adapter
        self._bus.subscribe(_adapter)

    # 从进程内 EventBus 解除事件回调
    def unsubscribe_events(self, handler: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        adapter = self._handlers.pop(handler, None)
        if adapter is not None:
            self._bus.unsubscribe(adapter)

    # 列出所有已知会话
    async def list_sessions(self, *, include_closed: bool = True) -> list[dict[str, Any]]:
        if self._sessions is None:
            return []
        return list(self._sessions.list_sessions(include_closed=include_closed))

    # 读取指定会话的消息历史
    async def get_session_history(self, session_id: str) -> list[dict[str, Any]]:
        if self._sessions is None:
            return []
        return await self._sessions.get_history(session_id)

    # 在进程内创建新会话
    async def create_session(self, *, mode: str = "chat", title: str = "") -> dict[str, Any]:
        if self._sessions is None:
            raise DaemonUnavailableError("SessionManager not initialized")
        session_mode: Literal["chat", "one_shot"] = (
            "one_shot" if mode == "one_shot" else "chat"
        )
        sess = await self._sessions.create(mode=session_mode, title=title)
        return {"session_id": sess.id, "status": sess.status}

    # 在后台任务中投递用户消息，前置校验会话存在并吞掉后台异常日志避免未捕获 Task 异常
    async def send_message(self, session_id: str, content: str) -> dict[str, Any]:
        if self._sessions is None:
            raise DaemonUnavailableError("SessionManager not initialized")
        await self._sessions.get_history(session_id)
        sessions = self._sessions

        # 后台执行 send_message，避免阻塞 HTTP 请求
        async def _run_bg() -> None:
            try:
                await sessions.send_message(session_id, content)
            except Exception as exc:
                logger.debug("web in-process send_message failed: %s", exc)

        task = asyncio.create_task(_run_bg())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return {"accepted": True, "session_id": session_id}

    # 取消指定 run_id 并解除该会话挂起的权限审批
    async def cancel_run(self, run_id: str) -> dict[str, Any]:
        if self._sessions is None:
            return {"cancelled": False, "run_id": run_id}
        sid = self._sessions.session_id_for_run(run_id)
        if sid and self._permission_manager is not None:
            self._permission_manager.cancel_session(sid, reason="run_cancelled")
        cancelled, target_id = self._sessions.cancel_run(run_id=run_id)
        return {"cancelled": cancelled, "run_id": target_id}

    # 将网页端审批结果投递给 PermissionManager
    async def respond_permission(self, tool_use_id: str, decision: str) -> dict[str, Any]:
        if self._permission_manager is None:
            raise DaemonUnavailableError("PermissionManager not initialized")
        self._permission_manager.respond(tool_use_id, decision)
        return {"ok": True}

    # 解除所有 EventBus 订阅并取消未完成后台发送任务
    async def close(self) -> None:
        for handler in list(self._handlers):
            self.unsubscribe_events(handler)
        for task in list(self._bg_tasks):
            task.cancel()
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        self._bg_tasks.clear()


class DaemonRpcBackend:
    # 独立 kama web 模式下复用 kama-core TCP JSON-RPC 2.0 协议连接守护进程
    def __init__(self, host: str, port: int) -> None:
        self._host = host
        self._port = port
        self._client: SocketClient | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._handlers: list[Callable[[dict[str, Any]], Awaitable[None]]] = []
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._connected = False

    # 返回当前是否成功连接到 kama-core TCP 守护进程
    @property
    def connected(self) -> bool:
        return (
            self._connected
            and self._client is not None
            and (self._reader_task is None or not self._reader_task.done())
        )

    # 尝试连接 kama-core 并订阅全局实时事件（守护进程未启动时静默降级为离线 trace 模式）
    async def connect(self) -> bool:
        client = SocketClient(self._host, self._port)
        reader_task: asyncio.Task[None] | None = None
        try:
            await asyncio.wait_for(client.connect(), timeout=3.0)
            client.on_event(self._dispatch_event)

            # 驱动 SocketClient 读取循环并在断连时及时更新连接状态
            async def _read_loop() -> None:
                try:
                    await client.run_event_loop()
                finally:
                    self._connected = False

            reader_task = asyncio.create_task(_read_loop())
            await asyncio.wait_for(
                client.send_command("event.subscribe", {"topics": ["*"], "scope": "global"}),
                timeout=3.0,
            )
            self._client = client
            self._reader_task = reader_task
            self._connected = True
            return True
        except Exception as exc:
            logger.info(
                "kama-core unreachable at %s:%d (%s); running trace-only mode",
                self._host,
                self._port,
                exc,
            )
            if reader_task is not None and not reader_task.done():
                reader_task.cancel()
                await asyncio.gather(reader_task, return_exceptions=True)
            try:
                await client.close()
            except Exception:
                pass
            self._connected = False
            return False

    # 执行带超时与断连保护的 RPC 调用，将守护进程掉线引起的 Future 取消转为 DaemonUnavailableError
    async def _rpc_call(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout_s: float = _RPC_TIMEOUT_S,
    ) -> dict[str, Any]:
        if not self.connected or self._client is None:
            raise DaemonUnavailableError("Daemon not connected")
        try:
            res = await asyncio.wait_for(
                self._client.send_command(method, params),
                timeout=timeout_s,
            )
            return dict(res) if isinstance(res, dict) else {}
        except IpcError:
            raise
        except asyncio.CancelledError:
            cur = asyncio.current_task()
            if cur is not None and cur.cancelling() > 0:
                raise
            self._connected = False
            raise DaemonUnavailableError("Daemon disconnected during RPC call") from None
        except (TimeoutError, ConnectionError, OSError, RuntimeError) as exc:
            self._connected = False
            raise DaemonUnavailableError(f"Daemon RPC failed: {exc}") from exc

    # 将从 SocketClient 收到的实时事件广播到所有已注册 Web 回调
    async def _dispatch_event(self, event: dict[str, Any]) -> None:
        for handler in list(self._handlers):
            try:
                await handler(event)
            except Exception:
                pass

    # 注册实时事件回调
    def subscribe_events(self, handler: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        if handler not in self._handlers:
            self._handlers.append(handler)

    # 移除实时事件回调
    def unsubscribe_events(self, handler: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        if handler in self._handlers:
            self._handlers.remove(handler)

    # 通过 RPC 列出守护进程会话
    async def list_sessions(self, *, include_closed: bool = True) -> list[dict[str, Any]]:
        res = await self._rpc_call("session.list", {"include_closed": include_closed})
        sessions = res.get("sessions", [])
        return list(sessions) if isinstance(sessions, list) else []

    # 通过 RPC 获取指定会话消息历史
    async def get_session_history(self, session_id: str) -> list[dict[str, Any]]:
        res = await self._rpc_call("session.get_history", {"session_id": session_id})
        msgs = res.get("messages", [])
        return list(msgs) if isinstance(msgs, list) else []

    # 通过 RPC 创建会话
    async def create_session(self, *, mode: str = "chat", title: str = "") -> dict[str, Any]:
        return await self._rpc_call("session.create", {"mode": mode, "title": title})

    # 前置校验会话存在后通过后台 RPC 投递用户消息，立即返回 accepted
    async def send_message(self, session_id: str, content: str) -> dict[str, Any]:
        await self.get_session_history(session_id)
        if not self.connected or self._client is None:
            raise DaemonUnavailableError("Daemon not connected")
        client = self._client

        # 后台发送 session.send_message 避免阻塞 HTTP 响应
        async def _send() -> None:
            try:
                await client.send_command(
                    "session.send_message",
                    {"session_id": session_id, "content": content},
                )
            except Exception as exc:
                logger.debug("web rpc send_message failed: %s", exc)

        task = asyncio.create_task(_send())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return {"accepted": True, "session_id": session_id}

    # 通过 RPC 取消运行中的 run
    async def cancel_run(self, run_id: str) -> dict[str, Any]:
        return await self._rpc_call("run.cancel", {"run_id": run_id})

    # 通过 RPC 回传权限审批决定
    async def respond_permission(self, tool_use_id: str, decision: str) -> dict[str, Any]:
        await self._rpc_call(
            "permission.respond",
            {"tool_use_id": tool_use_id, "decision": decision},
        )
        return {"ok": True}

    # 关闭 TCP 客户端连接、读循环并取消挂起的后台任务
    async def close(self) -> None:
        self._connected = False
        for task in list(self._bg_tasks):
            task.cancel()
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        self._bg_tasks.clear()
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            await asyncio.gather(self._reader_task, return_exceptions=True)
        self._reader_task = None
        if self._client is not None:
            try:
                await self._client.close()
            except Exception:
                pass
            self._client = None


class _WsClientState:
    # 维护单个 WebSocket 连接的有界发送队列与订阅过滤条件
    def __init__(self, writer: asyncio.StreamWriter) -> None:
        self.writer = writer
        self.queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=_WS_QUEUE_SIZE)
        self.run_filter: str | None = None
        self.writer_task: asyncio.Task[None] | None = None


class WebObservabilityServer:
    # 初始化零外部依赖的本地 HTTP/1.1 + RFC 6455 WebSocket 可观测服务器
    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 7438,
        trace_path: Path | None = None,
        backend: LiveDaemonBackend | None = None,
        read_only: bool = False,
        auth_token: str = "",
    ) -> None:
        self._host = host
        self._port = port
        self._trace_path = trace_path
        self._backend = backend
        self._auth_token = auth_token
        self._loopback_only = is_loopback_host(host)
        # 安全兜底：非回环监听且未设置 auth_token 时强制降级为只读模式，防止局域网未授权交互
        if not self._loopback_only and not self._auth_token and not read_only:
            logger.warning(
                "Web server binding non-loopback host '%s' without auth_token; "
                "forcing read_only=True",
                host,
            )
            read_only = True
        self._read_only = read_only

        self._server: asyncio.AbstractServer | None = None
        self._bound_port: int = port
        self._ws_clients: set[_WsClientState] = set()
        self._conn_tasks: set[asyncio.Task[None]] = set()
        self._active_writers: set[asyncio.StreamWriter] = set()
        self._live_buffer: deque[dict[str, Any]] = deque(maxlen=_LIVE_BUFFER_MAX)
        self._html_bytes = render_dashboard_html().encode("utf-8")

    # 返回实际监听端口号（支持 port=0 动态分配端口）
    @property
    def port(self) -> int:
        return self._bound_port

    # 返回当前监听的根 URL
    @property
    def url(self) -> str:
        needs_bracket = ":" in self._host and not self._host.startswith("[")
        host_fmt = f"[{self._host}]" if needs_bracket else self._host
        return f"http://{host_fmt}:{self._bound_port}"

    # 返回只读模式状态
    @property
    def read_only(self) -> bool:
        return self._read_only

    # 启动 HTTP/WebSocket 服务器并订阅实时事件流
    async def start(self) -> str:
        if self._backend is not None:
            self._backend.subscribe_events(self._on_live_event)
        try:
            self._server = await asyncio.start_server(
                self._on_connection,
                self._host,
                self._port,
                limit=_MAX_HEADER_BYTES,
            )
        except BaseException:
            if self._backend is not None:
                self._backend.unsubscribe_events(self._on_live_event)
            raise
        sockets = self._server.sockets
        if sockets:
            self._bound_port = int(sockets[0].getsockname()[1])
        return self.url

    # 停止服务器：先停止接收新连接 -> 立即关闭活跃 WS/HTTP 连接与任务 -> 再等待 wait_closed() 防死锁
    async def stop(self) -> None:
        if self._backend is not None:
            self._backend.unsubscribe_events(self._on_live_event)

        server = self._server
        self._server = None
        if server is not None:
            server.close()

        for ws in list(self._ws_clients):
            self._enqueue_ws(ws, encode_ws_frame(0x8, struct.pack("!H", 1001)))
            self._enqueue_ws_sentinel(ws)
            if ws.writer_task is not None and not ws.writer_task.done():
                ws.writer_task.cancel()
            try:
                ws.writer.close()
            except Exception:
                pass
        self._ws_clients.clear()

        for w in list(self._active_writers):
            try:
                w.close()
            except Exception:
                pass

        for task in list(self._conn_tasks):
            if not task.done():
                task.cancel()
        if self._conn_tasks:
            await asyncio.gather(*self._conn_tasks, return_exceptions=True)
        self._conn_tasks.clear()
        self._active_writers.clear()

        if server is not None:
            try:
                await asyncio.wait_for(server.wait_closed(), timeout=2.0)
            except TimeoutError:
                pass

    # 接收实时事件：写入有界内存环并向匹配的 WebSocket 客户端非阻塞广播
    async def _on_live_event(self, event: dict[str, Any]) -> None:
        if not isinstance(event, dict):
            return
        self._live_buffer.append(event_to_trace_record(event))
        if not self._ws_clients:
            return
        run_id = str(event.get("run_id", "")).strip()
        parent_run_id = str(event.get("parent_run_id", "")).strip()
        try:
            payload = json.dumps(
                {"type": "event", "event": event}, ensure_ascii=False, allow_nan=False
            ).encode("utf-8")
        except ValueError:
            return
        frame = encode_ws_frame(0x1, payload)
        for ws in list(self._ws_clients):
            if ws.run_filter and ws.run_filter not in (run_id, parent_run_id):
                continue
            self._enqueue_ws(ws, frame)

    # 非阻塞向单个 WebSocket 发送队列入队，队列满时淘汰最旧帧防反压
    def _enqueue_ws(self, ws: _WsClientState, frame: bytes) -> None:
        if ws.queue.full():
            try:
                ws.queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            ws.queue.put_nowait(frame)
        except asyncio.QueueFull:
            pass

    # 强制入队 None 退出哨兵（队列满时先丢弃最旧帧），保证写协程必退出不卡等
    def _enqueue_ws_sentinel(self, ws: _WsClientState) -> None:
        while ws.queue.full():
            try:
                ws.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        try:
            ws.queue.put_nowait(None)
        except asyncio.QueueFull:
            pass

    # 为每个入站 TCP 连接创建托管任务（受最大并发连接上限保护），退出时自动清理
    def _on_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        if len(self._conn_tasks) >= _MAX_HTTP_CONNS:
            try:
                writer.close()
            except Exception:
                pass
            return
        self._active_writers.add(writer)
        task = asyncio.create_task(self._handle_connection(reader, writer))
        self._conn_tasks.add(task)
        task.add_done_callback(self._conn_tasks.discard)

    # 解析 HTTP 请求行与头部并按路由分派到静态 UI、REST API 或 WebSocket 升级
    async def _handle_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        upgraded = False
        try:
            req = await asyncio.wait_for(
                self._read_http_request(reader), timeout=_HTTP_IO_TIMEOUT_S
            )
            if req is None:
                return
            method, target, headers, body = req
            parsed = urlparse(target)
            path = unquote(parsed.path)
            query = parse_qs(parsed.query)

            if not self._check_host_header(headers):
                await self._send_json(writer, 403, {"error": "Forbidden Host header"})
                return

            if not self._check_auth(headers, query):
                await self._send_json(writer, 401, {"error": "Unauthorized"})
                return

            # WebSocket 升级路由：必须为 GET /ws 且携带 Upgrade: websocket 与 Connection: upgrade
            conn_tokens = {
                tok.strip().lower()
                for tok in headers.get("connection", "").split(",")
                if tok.strip()
            }
            if (
                method == "GET"
                and path == "/ws"
                and headers.get("upgrade", "").strip().lower() == "websocket"
                and "upgrade" in conn_tokens
            ):
                if not self._check_origin_header(headers):
                    await self._send_json(writer, 403, {"error": "Cross-origin WebSocket rejected"})
                    return
                upgraded = await self._handle_websocket(reader, writer, headers)
                return

            if method == "POST" and not self._check_origin_header(headers):
                await self._send_json(writer, 403, {"error": "Cross-origin POST rejected"})
                return

            await self._dispatch_http(writer, method, path, query, body)
        except TimeoutError:
            await self._safe_send_error(writer, 408, "Request Timeout")
        except OverflowError:
            await self._safe_send_error(writer, 413, "Payload Too Large")
        except DaemonUnavailableError as exc:
            await self._safe_send_error(writer, 503, str(exc))
        except ValueError as exc:
            await self._safe_send_error(writer, 400, str(exc))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("web connection error: %s", exc)
            if not upgraded:
                await self._safe_send_error(writer, 500, "Internal Server Error")
        finally:
            self._active_writers.discard(writer)
            if not upgraded:
                try:
                    writer.close()
                    await writer.wait_closed()
                except Exception:
                    pass

    # 读取单条 HTTP/1.1 请求（拒绝重复关键头、空白头名、非纯数字 Content-Length 与畸形路径）
    async def _read_http_request(
        self, reader: asyncio.StreamReader
    ) -> tuple[str, str, dict[str, str], bytes] | None:
        try:
            raw_head = await reader.readuntil(b"\r\n\r\n")
        except asyncio.IncompleteReadError:
            return None
        except asyncio.LimitOverrunError as exc:
            raise OverflowError("headers too large") from exc

        if len(raw_head) > _MAX_HEADER_BYTES:
            raise OverflowError("headers too large")
        lines = raw_head.decode("iso-8859-1").split("\r\n")
        if not lines or not lines[0].strip():
            return None
        parts = lines[0].split(" ")
        if len(parts) != 3:
            raise ValueError("malformed HTTP request line")
        method, target, version = parts[0].upper(), parts[1], parts[2]
        if version not in ("HTTP/1.0", "HTTP/1.1"):
            raise ValueError("unsupported HTTP version")
        if not target.startswith("/") or target.startswith("//"):
            raise ValueError("invalid HTTP request target")

        headers: dict[str, str] = {}
        header_lines = lines[1:-2]
        if len(header_lines) > _MAX_HEADERS:
            raise ValueError("too many HTTP headers")
        for line in header_lines:
            if ":" not in line:
                raise ValueError("malformed HTTP header")
            raw_name, raw_val = line.split(":", 1)
            if not raw_name or any(ch.isspace() or ord(ch) < 32 for ch in raw_name):
                raise ValueError("invalid HTTP header name")
            if any(ord(ch) < 32 and ch != "\t" for ch in raw_val):
                raise ValueError("invalid HTTP header value")
            key = raw_name.lower()
            if key in _SINGLE_VALUE_HEADERS and key in headers:
                raise ValueError(f"duplicate HTTP header: {key}")
            headers[key] = raw_val.strip()

        if version == "HTTP/1.1" and "host" not in headers:
            raise ValueError("missing Host header")

        if "transfer-encoding" in headers:
            raise ValueError("chunked transfer-encoding not supported")

        body = b""
        if "content-length" in headers:
            cl_raw = headers["content-length"]
            if not cl_raw or not cl_raw.isascii() or not cl_raw.isdigit():
                raise ValueError("invalid Content-Length")
            content_len = int(cl_raw)
            if content_len > _MAX_BODY_BYTES:
                raise OverflowError("body too large")
            if content_len > 0:
                try:
                    body = await reader.readexactly(content_len)
                except asyncio.IncompleteReadError as exc:
                    raise ValueError("incomplete request body") from exc

        return method, target, headers, body

    # 防御 DNS Rebinding：严格解析 Host 格式，回环监听时仅放行合法回环主机与端口
    def _check_host_header(self, headers: dict[str, str]) -> bool:
        host_hdr = headers.get("host")
        if host_hdr is None:
            return True
        parsed = _parse_host_header(host_hdr)
        if parsed is None:
            return False
        host_name, _port = parsed
        if not self._loopback_only:
            return True
        return host_name in _LOOPBACK_HOSTS

    # 防御跨端口本地 CSRF/CSWSH：拦截 cross-site 与空/恶意 Origin，并强校验主机与监听端口一致
    def _check_origin_header(self, headers: dict[str, str]) -> bool:
        if headers.get("sec-fetch-site", "").strip().lower() == "cross-site":
            return False
        if "origin" not in headers:
            return True
        origin = headers["origin"]
        if not origin:
            return False
        parsed = urlparse(origin)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        try:
            origin_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        except ValueError:
            return False
        if self._bound_port and origin_port != self._bound_port:
            return False
        origin_host = _strip_host_brackets(parsed.hostname)
        if self._loopback_only:
            return origin_host in _LOOPBACK_HOSTS
        parsed_host = _parse_host_header(headers.get("host", ""))
        expected_host = parsed_host[0] if parsed_host is not None else ""
        return origin_host == expected_host or origin_host in _LOOPBACK_HOSTS

    # 校验可选 auth_token（支持 Bearer 头与查询参数 token，常时间比对）
    def _check_auth(self, headers: dict[str, str], query: dict[str, list[str]]) -> bool:
        if not self._auth_token:
            return True
        auth = headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            cand = auth[7:].strip()
            if hmac.compare_digest(cand, self._auth_token):
                return True
        q_tokens = query.get("token")
        if q_tokens and hmac.compare_digest(q_tokens[0], self._auth_token):
            return True
        return False

    # 在线程池中合并磁盘 trace 与内存实时缓冲并构造 TraceAnalytics 视图
    async def _build_analytics(self) -> TraceAnalytics:
        live_snapshot = list(self._live_buffer)
        disk_records = await asyncio.to_thread(load_trace_records, self._trace_path)
        merged = merge_trace_records(disk_records, live_snapshot)
        return TraceAnalytics(merged)

    # 按路径和方法路由 REST API 与首页 HTML
    async def _dispatch_http(
        self,
        writer: asyncio.StreamWriter,
        method: str,
        path: str,
        query: dict[str, list[str]],
        body: bytes,
    ) -> None:
        if method == "GET" and path in ("/", "/index.html"):
            await self._send_response(
                writer,
                200,
                "OK",
                "text/html; charset=utf-8",
                self._html_bytes,
            )
            return

        if method == "GET" and path == "/api/health":
            await self._send_json(
                writer,
                200,
                {
                    "status": "ok",
                    "version": kama_claude.__version__,
                    "read_only": self._read_only,
                    "live_connected": bool(self._backend and self._backend.connected),
                    "ws_clients": len(self._ws_clients),
                    "trace_file": str(self._trace_path) if self._trace_path else "",
                },
            )
            return

        if method == "GET" and path == "/api/runs":
            raw_limit = (query.get("limit") or ["50"])[0]
            try:
                limit = int(raw_limit)
            except ValueError:
                await self._send_json(writer, 400, {"error": "limit must be a positive integer"})
                return
            if limit <= 0:
                await self._send_json(writer, 400, {"error": "limit must be a positive integer"})
                return
            inc_sub = (query.get("include_subagents") or ["false"])[0].lower() in (
                "1",
                "true",
                "yes",
            )
            analytics = await self._build_analytics()
            await self._send_json(
                writer,
                200,
                {"runs": analytics.list_runs(limit=limit, include_subagents=inc_sub)},
            )
            return

        if method == "GET" and path.startswith("/api/runs/"):
            run_id = path[len("/api/runs/") :].strip("/")
            if not _is_safe_path_segment(run_id):
                await self._send_json(writer, 404, {"error": "run not found"})
                return
            analytics = await self._build_analytics()
            detail = analytics.get_run_detail(run_id)
            if detail is None:
                await self._send_json(writer, 404, {"error": f"run not found: {run_id}"})
                return
            await self._send_json(writer, 200, detail)
            return

        if method == "GET" and path == "/api/sessions":
            if self._backend is None or not self._backend.connected:
                await self._send_json(writer, 200, {"sessions": []})
                return
            sessions = await self._backend.list_sessions(include_closed=True)
            await self._send_json(writer, 200, {"sessions": sessions})
            return

        if method == "GET" and path.startswith("/api/sessions/") and path.endswith("/history"):
            sid = path[len("/api/sessions/") : -len("/history")].strip("/")
            if not _is_safe_path_segment(sid):
                await self._send_json(writer, 404, {"error": "session not found"})
                return
            if self._backend is None or not self._backend.connected:
                await self._send_json(writer, 503, {"error": "daemon not connected"})
                return
            try:
                msgs = await self._backend.get_session_history(sid)
            except DaemonUnavailableError:
                raise
            except Exception as exc:
                await self._send_json(writer, 404, {"error": str(exc)})
                return
            await self._send_json(writer, 200, {"session_id": sid, "messages": msgs})
            return

        # 以下为交互写操作端点：只读模式或未连接守护进程一律拦截
        if method == "POST":
            if self._read_only:
                await self._send_json(writer, 403, {"error": "server is in read-only mode"})
                return
            if self._backend is None or not self._backend.connected:
                await self._send_json(writer, 503, {"error": "live daemon not connected"})
                return
            payload = self._parse_json_body(body)

            if path == "/api/sessions":
                mode = str(payload.get("mode", "chat"))
                if mode not in ("chat", "one_shot"):
                    await self._send_json(writer, 400, {"error": "invalid session mode"})
                    return
                title = str(payload.get("title", ""))[:120]
                res = await self._backend.create_session(mode=mode, title=title)
                await self._send_json(writer, 201, res)
                return

            if path.startswith("/api/sessions/") and path.endswith("/messages"):
                sid = path[len("/api/sessions/") : -len("/messages")].strip("/")
                content = payload.get("content")
                if (
                    not _is_safe_path_segment(sid)
                    or not isinstance(content, str)
                    or not content.strip()
                ):
                    await self._send_json(
                        writer, 400, {"error": "valid session_id and content required"}
                    )
                    return
                try:
                    res = await self._backend.send_message(sid, content)
                except DaemonUnavailableError:
                    raise
                except Exception as exc:
                    await self._send_json(writer, 404, {"error": str(exc)})
                    return
                await self._send_json(writer, 202, res)
                return

            if path.startswith("/api/runs/") and path.endswith("/cancel"):
                rid = path[len("/api/runs/") : -len("/cancel")].strip("/")
                if not _is_safe_path_segment(rid):
                    await self._send_json(writer, 400, {"error": "valid run_id required"})
                    return
                res = await self._backend.cancel_run(rid)
                await self._send_json(writer, 200, res)
                return

            if path.startswith("/api/permissions/"):
                tid = path[len("/api/permissions/") :].strip("/")
                decision = payload.get("decision")
                if (
                    not _is_safe_path_segment(tid)
                    or not isinstance(decision, str)
                    or decision not in _VALID_DECISIONS
                ):
                    await self._send_json(writer, 400, {"error": "invalid tool_use_id or decision"})
                    return
                res = await self._backend.respond_permission(tid, decision)
                await self._send_json(writer, 200, res)
                return

        await self._send_json(writer, 404, {"error": "not found"})

    # 解析可选 POST JSON 请求体（空体返回空字典，非法 JSON 抛 ValueError）
    def _parse_json_body(self, body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        try:
            obj = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid JSON body") from exc
        if not isinstance(obj, dict):
            raise ValueError("JSON body must be an object")
        return obj

    # 执行 RFC 6455 WebSocket 握手并运行独立写协程与入站帧循环
    async def _handle_websocket(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        headers: dict[str, str],
    ) -> bool:
        if len(self._ws_clients) >= _MAX_WS_CLIENTS:
            await self._send_json(writer, 503, {"error": "too many WebSocket clients"})
            return False
        ws_key = headers.get("sec-websocket-key", "").strip()
        ws_ver = headers.get("sec-websocket-version", "").strip()
        if not ws_key or ws_ver != "13":
            await self._send_json(writer, 400, {"error": "invalid WebSocket upgrade headers"})
            return False
        try:
            decoded_key = base64.b64decode(ws_key.encode("ascii"), validate=True)
        except Exception:
            await self._send_json(writer, 400, {"error": "invalid Sec-WebSocket-Key"})
            return False
        if len(decoded_key) != 16:
            await self._send_json(writer, 400, {"error": "invalid Sec-WebSocket-Key length"})
            return False

        accept = compute_ws_accept(ws_key)
        handshake = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n"
            "\r\n"
        ).encode("ascii")
        writer.write(handshake)
        await asyncio.wait_for(writer.drain(), timeout=_HTTP_IO_TIMEOUT_S)

        ws = _WsClientState(writer)
        self._ws_clients.add(ws)

        # 独立有界发送循环，确保慢客户端不阻塞 EventBus；异常退出时关闭连接唤醒读循环
        async def _ws_writer() -> None:
            try:
                while True:
                    frame = await ws.queue.get()
                    if frame is None:
                        break
                    writer.write(frame)
                    await asyncio.wait_for(writer.drain(), timeout=_HTTP_IO_TIMEOUT_S)
            except (asyncio.CancelledError, ConnectionError, OSError, TimeoutError):
                try:
                    writer.close()
                except Exception:
                    pass

        ws.writer_task = asyncio.create_task(_ws_writer())
        self._enqueue_ws(
            ws,
            encode_ws_frame(
                0x1,
                json.dumps(
                    {
                        "type": "hello",
                        "version": kama_claude.__version__,
                        "read_only": self._read_only,
                    }
                ).encode("utf-8"),
            ),
        )

        fragments: list[bytes] = []
        frag_size = 0
        try:
            while True:
                try:
                    frame = await read_ws_frame(reader)
                except ValueError:
                    self._enqueue_ws(ws, encode_ws_frame(0x8, struct.pack("!H", 1002)))
                    break
                except OverflowError:
                    self._enqueue_ws(ws, encode_ws_frame(0x8, struct.pack("!H", 1009)))
                    break
                if frame is None:
                    break
                fin, opcode, payload = frame
                if opcode == 0x8:  # Close
                    self._enqueue_ws(ws, encode_ws_frame(0x8, struct.pack("!H", 1000)))
                    break
                if opcode == 0x9:  # Ping
                    self._enqueue_ws(ws, encode_ws_frame(0xA, payload[:125]))
                    continue
                if opcode == 0xA:  # Pong
                    continue
                if opcode in (0x1, 0x0):  # Text or continuation
                    if opcode == 0x1:
                        if fragments:
                            self._enqueue_ws(ws, encode_ws_frame(0x8, struct.pack("!H", 1002)))
                            break
                        frag_size = 0
                    elif not fragments:
                        self._enqueue_ws(ws, encode_ws_frame(0x8, struct.pack("!H", 1002)))
                        break
                    frag_size += len(payload)
                    if frag_size > _MAX_WS_FRAME_BYTES:
                        self._enqueue_ws(ws, encode_ws_frame(0x8, struct.pack("!H", 1009)))
                        break
                    fragments.append(payload)
                    if fin:
                        try:
                            full_text = b"".join(fragments).decode("utf-8")
                        except UnicodeDecodeError:
                            self._enqueue_ws(ws, encode_ws_frame(0x8, struct.pack("!H", 1007)))
                            break
                        fragments.clear()
                        frag_size = 0
                        self._handle_ws_text(ws, full_text)
                elif opcode == 0x2:  # Binary (unsupported data -> 1003)
                    self._enqueue_ws(ws, encode_ws_frame(0x8, struct.pack("!H", 1003)))
                    break
                else:  # Reserved opcodes (0x3..0x7, 0xB..0xF -> 1002)
                    self._enqueue_ws(ws, encode_ws_frame(0x8, struct.pack("!H", 1002)))
                    break
        finally:
            self._ws_clients.discard(ws)
            self._enqueue_ws_sentinel(ws)
            if ws.writer_task is not None:
                try:
                    await asyncio.wait_for(ws.writer_task, timeout=1.0)
                except (TimeoutError, asyncio.CancelledError):
                    ws.writer_task.cancel()
                    await asyncio.gather(ws.writer_task, return_exceptions=True)
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
        return True

    # 处理客户端发来的 WebSocket JSON 控制消息（心跳 ping 与按 run_id 过滤订阅）
    def _handle_ws_text(self, ws: _WsClientState, text: str) -> None:
        try:
            msg = json.loads(text)
        except json.JSONDecodeError:
            return
        if not isinstance(msg, dict):
            return
        mtype = msg.get("type")
        if mtype == "ping":
            self._enqueue_ws(ws, encode_ws_frame(0x1, b'{"type":"pong"}'))
        elif mtype == "subscribe":
            raw_rid = msg.get("run_id")
            ws.run_filter = (
                str(raw_rid).strip() if isinstance(raw_rid, str) and raw_rid.strip() else None
            )
            self._enqueue_ws(
                ws,
                encode_ws_frame(
                    0x1,
                    json.dumps({"type": "subscribed", "run_id": ws.run_filter}).encode("utf-8"),
                ),
            )

    # 写出带完整安全响应头（含严格 CSP）与写超时保护的 HTTP/1.1 响应
    async def _send_response(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        reason: str,
        content_type: str,
        body: bytes,
    ) -> None:
        headers = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n"
            "Cache-Control: no-store\r\n"
            "X-Content-Type-Options: nosniff\r\n"
            "X-Frame-Options: DENY\r\n"
            "Referrer-Policy: no-referrer\r\n"
            "Content-Security-Policy: default-src 'self'; "
            "script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "connect-src 'self' ws: wss:; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'\r\n"
            "\r\n"
        ).encode("ascii")
        writer.write(headers + body)
        await asyncio.wait_for(writer.drain(), timeout=_HTTP_IO_TIMEOUT_S)

    # 将对象序列化为严格 JSON（禁止 NaN/Infinity）并发送响应
    async def _send_json(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        payload: dict[str, Any],
    ) -> None:
        reasons = {
            200: "OK",
            201: "Created",
            202: "Accepted",
            400: "Bad Request",
            401: "Unauthorized",
            403: "Forbidden",
            404: "Not Found",
            408: "Request Timeout",
            413: "Payload Too Large",
            500: "Internal Server Error",
            503: "Service Unavailable",
        }
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        await self._send_response(
            writer,
            status,
            reasons.get(status, "OK"),
            "application/json; charset=utf-8",
            body,
        )

    # 容错发送 JSON 错误响应（连接已断开或超时时静默忽略）
    async def _safe_send_error(
        self, writer: asyncio.StreamWriter, status: int, message: str
    ) -> None:
        try:
            await self._send_json(writer, status, {"error": message})
        except Exception:
            pass
