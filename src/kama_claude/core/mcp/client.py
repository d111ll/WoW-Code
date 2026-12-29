from __future__ import annotations

import asyncio
import codecs
import json
import logging
import math
import os
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import httpx

log = logging.getLogger(__name__)

_DEFAULT_PROTOCOL_VERSION = "2025-03-26"
_DEFAULT_REQUEST_TIMEOUT_S = 30.0
_DEFAULT_MAX_RECONNECTS = 2
_DEFAULT_RECONNECT_BACKOFF_S = 0.2
_MAX_PAGINATION_PAGES = 100
_MAX_UNKNOWN_BLOCK_CHARS = 4_000


class McpServerUnavailableError(Exception):
    pass


class McpSessionExpiredError(McpServerUnavailableError):
    pass


class _PreSendUnavailableError(McpServerUnavailableError):
    pass


class McpToolError(Exception):
    """MCP server 返回的应用层错误（连接正常，但工具调用或协议请求失败）"""

    pass


@dataclass
class McpToolDef:
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    annotations: dict[str, Any] = field(default_factory=dict)


@dataclass
class McpResourceDef:
    uri: str
    name: str
    description: str = ""
    mime_type: str = ""


@dataclass
class McpPromptDef:
    name: str
    description: str = ""
    arguments: list[dict[str, Any]] = field(default_factory=list)


# 校验并规范化 MCP Streamable HTTP 端点 URL，拒绝非 http(s) 协议与控制字符
def _validate_http_url(url: str) -> str:
    cleaned = url.strip()
    if (
        not cleaned
        or any(ch in cleaned for ch in ("\r", "\n", "\x00"))
        or any(c.isspace() for c in cleaned)
    ):
        raise ValueError(f"Invalid MCP HTTP URL: {url!r}")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid MCP HTTP URL: {url!r}")
    return cleaned


# 校验自定义 HTTP 请求头字典，防止 CRLF / 空字符注入并按大小写不敏感去重
def _sanitize_headers(headers: dict[str, str] | None) -> dict[str, str]:
    if not headers:
        return {}
    clean: dict[str, str] = {}
    seen_lower: dict[str, str] = {}
    for k, v in headers.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError("MCP HTTP header names and values must be strings")
        if not k.strip() or any(ch in k or ch in v for ch in ("\r", "\n", "\x00")):
            raise ValueError(f"Invalid MCP HTTP header: {k!r}")
        lower_k = k.lower()
        if lower_k in seen_lower:
            clean.pop(seen_lower[lower_k], None)
        seen_lower[lower_k] = k
        clean[k] = v
    return clean


# 估算 base64 编码字符串对应的原始字节长度（不执行完整内存解码）
def _base64_byte_size(data: str) -> int:
    compact = "".join(data.split())
    if not compact:
        return 0
    padding = 2 if compact.endswith("==") else (1 if compact.endswith("=") else 0)
    return max(0, (len(compact) * 3) // 4 - padding)


# 将 MCP content 块数组（含文本、图片、音频、内嵌资源与资源链接）格式化为可读字符串
def format_mcp_content(items: Any, *, structured_content: Any = None) -> str:
    parts: list[str] = []
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                parts.append(str(item))
                continue
            ctype = item.get("type")
            if ctype == "text":
                parts.append(str(item.get("text", "")))
            elif ctype == "image":
                mime = str(item.get("mimeType") or "application/octet-stream")
                size = _base64_byte_size(str(item.get("data", "")))
                parts.append(f"[image: {mime}, {size} bytes]")
            elif ctype == "audio":
                mime = str(item.get("mimeType") or "application/octet-stream")
                size = _base64_byte_size(str(item.get("data", "")))
                parts.append(f"[audio: {mime}, {size} bytes]")
            elif ctype == "resource":
                res = item.get("resource")
                if isinstance(res, dict):
                    uri = str(res.get("uri", ""))
                    mime = str(res.get("mimeType", ""))
                    meta = f"{uri} ({mime})" if mime else uri
                    if "text" in res and res["text"] is not None:
                        parts.append(f"[resource: {meta}]\n{res['text']}")
                    elif "blob" in res and res["blob"] is not None:
                        size = _base64_byte_size(str(res["blob"]))
                        parts.append(f"[resource: {meta}, {size} bytes binary]")
                    else:
                        parts.append(f"[resource: {meta}]")
                else:
                    parts.append(f"[resource: {res}]")
            elif ctype == "resource_link":
                uri = str(item.get("uri", ""))
                name = str(item.get("name", ""))
                desc = str(item.get("description", ""))
                label = f"{name} ({uri})" if name else uri
                if desc:
                    label = f"{label} - {desc}"
                parts.append(f"[resource_link: {label}]")
            else:
                try:
                    raw = json.dumps(item, ensure_ascii=False)
                except TypeError:
                    raw = str(item)
                if len(raw) > _MAX_UNKNOWN_BLOCK_CHARS:
                    raw = raw[:_MAX_UNKNOWN_BLOCK_CHARS] + "...(truncated)"
                parts.append(raw)
    if not parts and structured_content is not None:
        try:
            return json.dumps(structured_content, ensure_ascii=False)
        except TypeError:
            return str(structured_content)
    return "\n".join(parts)


# 从单条 JSON-RPC 对象或批处理数组中提取与 req_id_str 匹配的响应结果，错误时抛 McpToolError
def _extract_jsonrpc_response(payload: Any, req_id_str: str) -> dict[str, Any] | None:
    candidates: list[Any]
    if isinstance(payload, dict):
        candidates = [payload]
    elif isinstance(payload, list):
        candidates = payload
    else:
        return None
    for msg in candidates:
        if not isinstance(msg, dict):
            continue
        # 含 method 字段的帧必为服务端请求或通知，绝不能按 id 误判为我方请求的响应
        if "method" in msg:
            log.debug("mcp: ignoring server message method=%s", msg.get("method"))
            continue
        msg_id = msg.get("id")
        # JSON-RPC 2.0 解析错误（如 -32700 Parse error）允许 id 为 null 且带 error
        if msg_id is None and msg.get("error") is not None:
            err = msg["error"]
            if isinstance(err, dict):
                raise McpToolError(
                    f"{err.get('message', str(err))} (code={err.get('code')})"
                )
            raise McpToolError(str(err))
        if msg_id is None or isinstance(msg_id, bool):
            continue
        if str(msg_id) != req_id_str:
            continue
        if "error" in msg and msg["error"] is not None:
            err = msg["error"]
            if isinstance(err, dict):
                raise McpToolError(
                    f"{err.get('message', str(err))} (code={err.get('code')})"
                )
            raise McpToolError(str(err))
        if "result" not in msg:
            continue
        raw_result = msg.get("result")
        return raw_result if isinstance(raw_result, dict) else {}
    return None


# 通过 stdio、TCP 或 Streamable HTTP 与 MCP server 通信的 JSON-RPC 2.0 客户端
class McpClient:
    # 初始化 MCP 客户端配置（超时、自动重连次数与退避基数）
    def __init__(
        self,
        *,
        request_timeout: float = _DEFAULT_REQUEST_TIMEOUT_S,
        max_reconnects: int = _DEFAULT_MAX_RECONNECTS,
        reconnect_backoff_base: float = _DEFAULT_RECONNECT_BACKOFF_S,
    ) -> None:
        if not math.isfinite(request_timeout) or request_timeout <= 0:
            raise ValueError(f"request_timeout must be positive and finite, got {request_timeout}")
        if max_reconnects < 0:
            raise ValueError(f"max_reconnects must be >= 0, got {max_reconnects}")
        self._id = 0
        self._proc: asyncio.subprocess.Process | None = None
        self._reader: asyncio.StreamReader | None = None
        self._tcp_writer: asyncio.StreamWriter | None = None
        self._http_client: httpx.AsyncClient | None = None
        self._http_transport: httpx.AsyncBaseTransport | None = None
        self._http_url: str = ""
        self._http_headers: dict[str, str] = {}
        self._session_id: str | None = None
        self._protocol_version: str = _DEFAULT_PROTOCOL_VERSION
        self._server_capabilities: dict[str, Any] = {}
        self._server_info: dict[str, Any] = {}
        self._transport = ""
        self._connect_spec: dict[str, Any] | None = None
        self._closed = False
        self._close_event = asyncio.Event()
        self._request_timeout = float(request_timeout)
        self._max_reconnects = max_reconnects
        self._reconnect_backoff_base = max(0.0, float(reconnect_backoff_base))
        # 异步锁，序列化传输层请求、握手与重连，防止竞态与响应错位
        self._lock = asyncio.Lock()
        self._stderr_task: asyncio.Task[None] | None = None

    _STREAM_LIMIT = 64 * 1024 * 1024  # 64 MB，防止大响应触发 OOM 或 LimitOverrunError

    # 返回当前传输协议名称（stdio / tcp / streamable_http / ""）
    @property
    def transport(self) -> str:
        return self._transport

    # 返回当前 Streamable HTTP 会话 ID（若服务端已分配）
    @property
    def session_id(self) -> str | None:
        return self._session_id

    # 返回握手协商后的 MCP 协议版本
    @property
    def protocol_version(self) -> str:
        return self._protocol_version

    # 返回服务端在 initialize 阶段声明的能力字典副本
    @property
    def server_capabilities(self) -> dict[str, Any]:
        return dict(self._server_capabilities)

    # 判断底层传输通道是否仍处于可用状态
    @property
    def is_connected(self) -> bool:
        if self._closed or not self._transport:
            return False
        if self._transport == "stdio":
            return (
                self._proc is not None
                and self._proc.returncode is None
                and self._proc.stdin is not None
                and not self._proc.stdin.is_closing()
            )
        if self._transport == "tcp":
            return self._tcp_writer is not None and not self._tcp_writer.is_closing()
        if self._transport == "streamable_http":
            return self._http_client is not None and not self._http_client.is_closed
        return False

    # 启动 stdio 子进程并完成 MCP initialize 握手；握手失败时自动回收子进程防止泄漏
    async def connect_stdio(
        self,
        command: str,
        args: list[str],
        env: dict[str, str] | None = None,
    ) -> None:
        async with self._lock:
            await self._close_transport_locked(send_delete=False)
            self._closed = False
            self._close_event.clear()
            self._connect_spec = {
                "transport": "stdio",
                "command": command,
                "args": list(args),
                "env": dict(env) if env else None,
            }
            try:
                await self._open_transport_locked()
                await self._initialize_locked()
            except BaseException:
                await self._close_transport_locked(send_delete=False)
                raise

    # 通过 TCP 连接到 MCP server 并完成 initialize 握手
    async def connect_tcp(self, host: str, port: int) -> None:
        async with self._lock:
            await self._close_transport_locked(send_delete=False)
            self._closed = False
            self._close_event.clear()
            self._connect_spec = {
                "transport": "tcp",
                "host": host,
                "port": port,
            }
            try:
                await self._open_transport_locked()
                await self._initialize_locked()
            except BaseException:
                await self._close_transport_locked(send_delete=False)
                raise

    # 通过 Streamable HTTP（MCP 2025-03-26）连接到远程 MCP server 并完成 initialize 握手
    async def connect_http(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        valid_url = _validate_http_url(url)
        clean_headers = _sanitize_headers(headers)
        async with self._lock:
            await self._close_transport_locked(send_delete=False)
            self._closed = False
            self._close_event.clear()
            self._http_transport = transport
            self._connect_spec = {
                "transport": "streamable_http",
                "url": valid_url,
                "headers": clean_headers,
            }
            try:
                await self._open_transport_locked()
                await self._initialize_locked()
            except BaseException:
                await self._close_transport_locked(send_delete=False)
                raise

    # 手动重建底层连接并重新完成 initialize 握手
    async def reconnect(self) -> None:
        async with self._lock:
            self._closed = False
            self._close_event.clear()
            await self._reconnect_locked()

    # 按已保存的连接规格打开底层传输通道（调用方必须已持有 self._lock）
    async def _open_transport_locked(self) -> None:
        spec = self._connect_spec
        if spec is None:
            raise McpServerUnavailableError("MCP connection specification not configured")
        kind = spec["transport"]
        if kind == "stdio":
            merged_env = {**os.environ, **(spec.get("env") or {})}
            self._proc = await asyncio.create_subprocess_exec(
                spec["command"],
                *spec["args"],
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=merged_env,
                limit=self._STREAM_LIMIT,
            )
            self._reader = self._proc.stdout
            self._transport = "stdio"
            self._stderr_task = asyncio.create_task(self._drain_stderr())
        elif kind == "tcp":
            try:
                reader, tcp_writer = await asyncio.wait_for(
                    asyncio.open_connection(
                        spec["host"], spec["port"], limit=self._STREAM_LIMIT
                    ),
                    timeout=self._request_timeout,
                )
            except (TimeoutError, OSError) as exc:
                raise _PreSendUnavailableError(f"MCP TCP connect failed: {exc}") from exc
            self._reader = reader
            self._tcp_writer = tcp_writer
            self._transport = "tcp"
        elif kind == "streamable_http":
            self._http_url = spec["url"]
            self._http_headers = dict(spec["headers"])
            self._session_id = None
            self._protocol_version = _DEFAULT_PROTOCOL_VERSION
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._request_timeout),
                follow_redirects=False,
                transport=self._http_transport,
            )
            self._transport = "streamable_http"
        else:
            raise ValueError(f"Unknown MCP transport: {kind!r}")

    # 发送 initialize 请求并记录服务端能力与协议版本，随后发送 initialized 通知
    async def _initialize_locked(self) -> None:
        result = await self._call_once_locked(
            "initialize",
            {
                "protocolVersion": _DEFAULT_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "kama-claude", "version": "0.1"},
            },
        )
        proto = result.get("protocolVersion")
        if isinstance(proto, str) and proto.strip():
            self._protocol_version = proto.strip()
        caps = result.get("capabilities")
        self._server_capabilities = dict(caps) if isinstance(caps, dict) else {}
        info = result.get("serverInfo")
        self._server_info = dict(info) if isinstance(info, dict) else {}
        await self._notify_locked("notifications/initialized", {})

    # 关闭旧连接并重新建立通道与握手（调用方必须已持有 self._lock）
    async def _reconnect_locked(self) -> None:
        if self._connect_spec is None:
            raise McpServerUnavailableError("MCP client has no connection configuration")
        await self._close_transport_locked(send_delete=False)
        try:
            await self._open_transport_locked()
            await self._initialize_locked()
        except BaseException:
            await self._close_transport_locked(send_delete=False)
            raise

    # 列出 MCP server 提供的全部工具定义（支持 nextCursor 自动分页与循环保护）
    async def list_tools(self) -> list[McpToolDef]:
        tools: list[McpToolDef] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        for _ in range(_MAX_PAGINATION_PAGES):
            params: dict[str, Any] = {"cursor": cursor} if cursor is not None else {}
            response = await self._call("tools/list", params, allow_post_send_retry=True)
            raw_tools = response.get("tools")
            if isinstance(raw_tools, list):
                for t in raw_tools:
                    if not isinstance(t, dict):
                        continue
                    raw_schema = t.get("inputSchema")
                    raw_ann = t.get("annotations")
                    tools.append(
                        McpToolDef(
                            name=str(t.get("name", "")),
                            description=str(t.get("description", "")),
                            input_schema=(
                                dict(raw_schema) if isinstance(raw_schema, dict) else {}
                            ),
                            annotations=dict(raw_ann) if isinstance(raw_ann, dict) else {},
                        )
                    )
            next_cursor = response.get("nextCursor")
            if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        return tools

    # 调用 MCP server 工具：格式化富内容并在 isError 为严格布尔 True 时抛出 McpToolError
    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        idempotent: bool = False,
    ) -> str:
        response = await self._call(
            "tools/call",
            {"name": name, "arguments": arguments},
            allow_post_send_retry=idempotent,
        )
        formatted = format_mcp_content(
            response.get("content", []),
            structured_content=response.get("structuredContent"),
        )
        if response.get("isError") is True:
            raise McpToolError(formatted or f"MCP tool '{name}' returned isError=true")
        return formatted

    # 列出 MCP server 提供的资源列表（支持分页）
    async def list_resources(self) -> list[McpResourceDef]:
        resources: list[McpResourceDef] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        for _ in range(_MAX_PAGINATION_PAGES):
            params: dict[str, Any] = {"cursor": cursor} if cursor is not None else {}
            response = await self._call("resources/list", params, allow_post_send_retry=True)
            raw_resources = response.get("resources")
            if isinstance(raw_resources, list):
                for r in raw_resources:
                    if not isinstance(r, dict):
                        continue
                    resources.append(
                        McpResourceDef(
                            uri=str(r.get("uri", "")),
                            name=str(r.get("name", "")),
                            description=str(r.get("description", "")),
                            mime_type=str(r.get("mimeType", "")),
                        )
                    )
            next_cursor = response.get("nextCursor")
            if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        return resources

    # 读取指定 URI 的 MCP 资源内容（兼容文本与二进制 blob 摘要）
    async def read_resource(self, uri: str) -> str:
        response = await self._call(
            "resources/read", {"uri": uri}, allow_post_send_retry=True
        )
        parts: list[str] = []
        raw_contents = response.get("contents")
        if isinstance(raw_contents, list):
            for item in raw_contents:
                if not isinstance(item, dict):
                    parts.append(str(item))
                    continue
                item_uri = str(item.get("uri") or uri)
                mime = str(item.get("mimeType", ""))
                meta = f"{item_uri} ({mime})" if mime else item_uri
                if "text" in item and item["text"] is not None:
                    parts.append(f"[resource: {meta}]\n{item['text']}")
                elif "blob" in item and item["blob"] is not None:
                    size = _base64_byte_size(str(item["blob"]))
                    parts.append(f"[resource: {meta}, {size} bytes binary]")
                else:
                    parts.append(f"[resource: {meta}]")
        return "\n".join(parts)

    # 列出 MCP server 提供的 Prompt 模板列表（支持分页）
    async def list_prompts(self) -> list[McpPromptDef]:
        prompts: list[McpPromptDef] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        for _ in range(_MAX_PAGINATION_PAGES):
            params: dict[str, Any] = {"cursor": cursor} if cursor is not None else {}
            response = await self._call("prompts/list", params, allow_post_send_retry=True)
            raw_prompts = response.get("prompts")
            if isinstance(raw_prompts, list):
                for p in raw_prompts:
                    if not isinstance(p, dict):
                        continue
                    raw_args = p.get("arguments")
                    args_list = (
                        [dict(a) for a in raw_args if isinstance(a, dict)]
                        if isinstance(raw_args, list)
                        else []
                    )
                    prompts.append(
                        McpPromptDef(
                            name=str(p.get("name", "")),
                            description=str(p.get("description", "")),
                            arguments=args_list,
                        )
                    )
            next_cursor = response.get("nextCursor")
            if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        return prompts

    # 获取并格式化 MCP server 上指定名称的 Prompt 内容
    async def get_prompt(
        self,
        name: str,
        arguments: dict[str, str] | None = None,
    ) -> str:
        params: dict[str, Any] = {"name": name}
        if arguments:
            params["arguments"] = dict(arguments)
        response = await self._call("prompts/get", params, allow_post_send_retry=True)
        lines: list[str] = []
        desc = response.get("description")
        if isinstance(desc, str) and desc.strip():
            lines.append(desc.strip())
        raw_messages = response.get("messages")
        if isinstance(raw_messages, list):
            for msg in raw_messages:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role", "user"))
                content = msg.get("content")
                if isinstance(content, dict):
                    body = format_mcp_content([content])
                elif isinstance(content, list):
                    body = format_mcp_content(content)
                else:
                    body = str(content or "")
                lines.append(f"[{role}]\n{body}")
        return "\n\n".join(lines)

    # 后台任务：持续读取 stdio 子进程 stderr 并记录调试日志，防止管道缓冲区满导致阻塞
    async def _drain_stderr(self) -> None:
        if self._proc is None or self._proc.stderr is None:
            return
        try:
            while True:
                line = await self._proc.stderr.readline()
                if not line:
                    break
                stderr_line = line.decode(errors="replace").rstrip()
                if stderr_line:
                    log.debug("mcp stderr: %s", stderr_line)
        except asyncio.CancelledError:
            pass
        except Exception:
            log.debug("mcp stderr drain stopped", exc_info=True)

    # 关闭底层连接并回收子进程/HTTP 会话资源（调用方必须已持有 self._lock）
    async def _close_transport_locked(self, *, send_delete: bool) -> None:
        if self._stderr_task is not None:
            self._stderr_task.cancel()
            try:
                await self._stderr_task
            except asyncio.CancelledError:
                pass
            self._stderr_task = None

        if self._proc is not None:
            proc = self._proc
            self._proc = None
            self._reader = None
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            if proc.returncode is None:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except Exception:
                    try:
                        proc.kill()
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                    except Exception:
                        pass

        if self._tcp_writer is not None:
            writer = self._tcp_writer
            self._tcp_writer = None
            self._reader = None
            try:
                writer.close()
                await asyncio.wait_for(writer.wait_closed(), timeout=2.0)
            except Exception:
                pass

        if self._http_client is not None:
            http_client = self._http_client
            session_id = self._session_id
            url = self._http_url
            self._http_client = None
            self._session_id = None
            if send_delete and session_id and url and not http_client.is_closed:
                reserved_del = {"mcp-session-id", "mcp-protocol-version"}
                del_headers = {
                    k: v
                    for k, v in self._http_headers.items()
                    if k.lower() not in reserved_del
                }
                del_headers["Mcp-Session-Id"] = session_id
                del_headers["MCP-Protocol-Version"] = self._protocol_version
                try:
                    await asyncio.wait_for(
                        http_client.delete(url, headers=del_headers), timeout=2.0
                    )
                except Exception:
                    log.debug("mcp: best-effort HTTP session DELETE failed", exc_info=True)
            try:
                await http_client.aclose()
            except Exception:
                pass

    # 显式关闭客户端连接、立即唤醒等待中的退避协程，并禁止后续自动重连
    async def close(self) -> None:
        self._closed = True
        self._close_event.set()
        async with self._lock:
            await self._close_transport_locked(send_delete=True)

    # 带断线检测与幂等安全重连策略的 JSON-RPC 请求调度入口
    async def _call(
        self,
        method: str,
        params: dict[str, Any],
        *,
        allow_post_send_retry: bool = False,
    ) -> dict[str, Any]:
        async with self._lock:
            if self._closed:
                raise McpServerUnavailableError("MCP client is closed")

            reconnects_used = 0
            # 发送前若检测到传输已死（如 stdio 子进程崩溃退出），先立即重连再发请求
            if not self.is_connected:
                reconnects_used = await self._ensure_reconnected_locked(
                    reconnects_used,
                    reason="transport disconnected before send",
                    skip_initial_backoff=True,
                )

            while True:
                if self._closed:
                    raise McpServerUnavailableError("MCP client is closed")
                try:
                    return await self._call_once_locked(method, params)
                except (McpSessionExpiredError, _PreSendUnavailableError) as exc:
                    # 请求未被服务端执行（会话过期 404 或发送前通道已断），安全重连并重发
                    if (
                        self._closed
                        or self._connect_spec is None
                        or reconnects_used >= self._max_reconnects
                    ):
                        if self._transport in ("stdio", "tcp"):
                            await self._close_transport_locked(send_delete=False)
                        raise
                    is_session_expired = isinstance(exc, McpSessionExpiredError)
                    reconnects_used = await self._ensure_reconnected_locked(
                        reconnects_used,
                        reason=str(exc),
                        skip_initial_backoff=is_session_expired,
                    )
                except McpServerUnavailableError as exc:
                    # 发送后中断：stdio/TCP 流已失步或断连，立即清理旧通道
                    if self._transport in ("stdio", "tcp"):
                        await self._close_transport_locked(send_delete=False)

                    if allow_post_send_retry:
                        if (
                            self._closed
                            or self._connect_spec is None
                            or reconnects_used >= self._max_reconnects
                        ):
                            raise
                        reconnects_used = await self._ensure_reconnected_locked(
                            reconnects_used, reason=str(exc)
                        )
                        continue

                    # 非幂等工具在发送后故障：绝不静默重放副作用；仅在底层通道失效时恢复连接
                    if (
                        not self._closed
                        and not self.is_connected
                        and self._connect_spec is not None
                        and self._max_reconnects > 0
                    ):
                        try:
                            await self._reconnect_locked()
                            log.warning(
                                "mcp: server reconnected after mid-call failure (%s); "
                                "not replaying non-idempotent call '%s'",
                                exc,
                                method,
                            )
                        except Exception:
                            log.debug("mcp: post-failure recovery reconnect failed", exc_info=True)
                            raise exc
                        raise McpServerUnavailableError(
                            f"{exc} (server reconnected; retry only if safe)"
                        ) from exc
                    raise

    # 在重连预算内带可中断指数退避地重连底层传输，耗尽预算或关闭时抛出 McpServerUnavailableError
    async def _ensure_reconnected_locked(
        self,
        reconnects_used: int,
        *,
        reason: str,
        skip_initial_backoff: bool = False,
    ) -> int:
        if self._closed or self._connect_spec is None or self._max_reconnects <= 0:
            raise McpServerUnavailableError(f"MCP server unavailable: {reason}")
        last_exc: Exception | None = None
        first = True
        while reconnects_used < self._max_reconnects:
            if self._closed:
                raise McpServerUnavailableError("MCP client is closed")
            reconnects_used += 1
            if not (first and skip_initial_backoff) and self._reconnect_backoff_base > 0:
                delay = self._reconnect_backoff_base * (2 ** (reconnects_used - 1))
                try:
                    await asyncio.wait_for(self._close_event.wait(), timeout=delay)
                except TimeoutError:
                    pass
                if self._closed:
                    raise McpServerUnavailableError("MCP client is closed")
            first = False
            try:
                log.warning(
                    "mcp: reconnecting (%d/%d) after: %s",
                    reconnects_used,
                    self._max_reconnects,
                    reason,
                )
                await self._reconnect_locked()
                return reconnects_used
            except Exception as exc:
                last_exc = exc
                log.warning(
                    "mcp: reconnect attempt %d/%d failed: %s",
                    reconnects_used,
                    self._max_reconnects,
                    exc,
                )
        raise McpServerUnavailableError(
            f"MCP reconnect failed after {self._max_reconnects} attempt(s): "
            f"{last_exc or reason}"
        ) from last_exc

    # 执行单次 JSON-RPC 请求（带整次请求总超时约束，调用方必须已持有 self._lock）
    async def _call_once_locked(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._id += 1
        req_id = self._id
        req_id_str = str(req_id)
        request: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params,
        }
        if self._transport == "streamable_http":
            return await self._http_post_locked(
                request, req_id_str=req_id_str, is_initialize=(method == "initialize")
            )

        deadline = asyncio.get_running_loop().time() + self._request_timeout
        await self._write_line_locked(json.dumps(request))
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise McpServerUnavailableError("MCP server read timeout")
            line = await self._read_line_locked(timeout=remaining)
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                log.debug("mcp: ignoring non-JSON line: %r", line[:200])
                continue
            extracted = _extract_jsonrpc_response(msg, req_id_str)
            if extracted is not None:
                return extracted

    # 发送 JSON-RPC 通知（无响应，调用方必须已持有 self._lock）
    async def _notify_locked(self, method: str, params: dict[str, Any]) -> None:
        notification: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "params": params}
        if self._transport == "streamable_http":
            await self._http_post_locked(notification, req_id_str=None, is_initialize=False)
            return
        await self._write_line_locked(json.dumps(notification))

    # 通过 Streamable HTTP 发送 JSON-RPC 请求或通知，同时支持 JSON 与 SSE 流式响应
    async def _http_post_locked(
        self,
        payload: dict[str, Any],
        *,
        req_id_str: str | None,
        is_initialize: bool,
    ) -> dict[str, Any]:
        if self._http_client is None or self._http_client.is_closed:
            raise _PreSendUnavailableError("MCP HTTP client unavailable")

        # 去除与协议保留头大小写冲突的自定义头，防止发送重复冲突头
        reserved = {"content-type", "accept", "mcp-protocol-version", "mcp-session-id"}
        req_headers = {
            k: v for k, v in self._http_headers.items() if k.lower() not in reserved
        }
        req_headers["Content-Type"] = "application/json"
        req_headers["Accept"] = "application/json, text/event-stream"
        req_headers["MCP-Protocol-Version"] = self._protocol_version
        sent_session_id = self._session_id
        if sent_session_id:
            req_headers["Mcp-Session-Id"] = sent_session_id

        # 整体超时保护，防止服务端持续发送 SSE 心跳注释导致读超时永不触发
        async def _execute() -> dict[str, Any]:
            assert self._http_client is not None
            try:
                async with self._http_client.stream(
                    "POST", self._http_url, json=payload, headers=req_headers
                ) as resp:
                    status = resp.status_code
                    if 200 <= status < 300:
                        new_sid = resp.headers.get("mcp-session-id")
                        if (
                            new_sid
                            and new_sid.strip()
                            and not any(ch in new_sid for ch in ("\r", "\n", "\x00"))
                        ):
                            self._session_id = new_sid.strip()

                    if 300 <= status < 400:
                        loc = resp.headers.get("location", "")
                        raise McpToolError(
                            f"MCP HTTP unexpected redirect ({status}) to {loc!r}; "
                            "redirects are disabled"
                        )
                    if status == 404 and sent_session_id and not is_initialize:
                        self._session_id = None
                        raise McpSessionExpiredError("MCP HTTP session expired (404)")
                    if status in (401, 403):
                        snippet = await self._read_http_error_snippet(resp)
                        raise McpToolError(f"MCP HTTP auth error ({status}): {snippet}")
                    if status == 429 or 500 <= status < 600:
                        snippet = await self._read_http_error_snippet(resp)
                        raise McpServerUnavailableError(
                            f"MCP HTTP server error ({status}): {snippet}"
                        )
                    if status >= 400:
                        snippet = await self._read_http_error_snippet(resp)
                        raise McpToolError(f"MCP HTTP error ({status}): {snippet}")

                    if req_id_str is None:
                        return {}

                    if status == 202 or status == 204:
                        raise McpServerUnavailableError(
                            f"MCP HTTP request received empty status {status}"
                        )

                    ctype = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                    if ctype == "text/event-stream":
                        return await self._read_sse_response_locked(resp, req_id_str)
                    return await self._read_json_response_locked(resp, req_id_str)
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                raise _PreSendUnavailableError(f"MCP HTTP connect failed: {exc}") from exc
            except httpx.TimeoutException as exc:
                raise McpServerUnavailableError(f"MCP HTTP request timeout: {exc}") from exc
            except httpx.HTTPError as exc:
                raise McpServerUnavailableError(f"MCP HTTP transport error: {exc}") from exc

        try:
            return await asyncio.wait_for(_execute(), timeout=self._request_timeout)
        except TimeoutError as exc:
            raise McpServerUnavailableError(
                f"MCP HTTP request timed out after {self._request_timeout}s"
            ) from exc

    # 从出错的 HTTP 响应中读取少量错误文本摘要，避免大错误体撑爆内存
    async def _read_http_error_snippet(self, resp: httpx.Response) -> str:
        buf = bytearray()
        async for chunk in resp.aiter_bytes():
            buf.extend(chunk)
            if len(buf) >= 1024:
                break
        return buf[:1024].decode(errors="replace").strip() or resp.reason_phrase

    # 读取并解析 application/json 响应体，强制限制最大响应体积
    async def _read_json_response_locked(
        self, resp: httpx.Response, req_id_str: str
    ) -> dict[str, Any]:
        buf = bytearray()
        async for chunk in resp.aiter_bytes():
            buf.extend(chunk)
            if len(buf) > self._STREAM_LIMIT:
                raise McpServerUnavailableError(
                    f"MCP HTTP response too large (>{self._STREAM_LIMIT // 1024 // 1024}MB)"
                )
        raw = buf.decode(errors="replace").strip()
        if not raw:
            raise McpServerUnavailableError("MCP HTTP returned empty response body")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise McpToolError(f"MCP HTTP returned invalid JSON: {exc}") from exc
        extracted = _extract_jsonrpc_response(parsed, req_id_str)
        if extracted is None:
            raise McpServerUnavailableError(
                f"MCP HTTP JSON response did not contain matching id={req_id_str}"
            )
        return extracted

    # 按字节上限逐块切分并解析 text/event-stream（SSE）响应，支持 BOM 剥离与跨块 CRLF
    async def _read_sse_response_locked(
        self, resp: httpx.Response, req_id_str: str
    ) -> dict[str, Any]:
        data_lines: list[str] = []
        total_bytes = 0
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending = ""
        first_text = True

        # 消费已收集的一帧 SSE data 负载，命中目标 req_id 时返回结果字典
        def _flush_event() -> dict[str, Any] | None:
            if not data_lines:
                return None
            payload_text = "\n".join(data_lines)
            data_lines.clear()
            try:
                parsed = json.loads(payload_text)
            except json.JSONDecodeError:
                log.debug("mcp sse: ignoring non-JSON event data: %r", payload_text[:200])
                return None
            return _extract_jsonrpc_response(parsed, req_id_str)

        # 处理单行 SSE 文本，空行触发事件派发
        def _handle_line(line: str) -> dict[str, Any] | None:
            if line == "":
                return _flush_event()
            if line.startswith(":"):
                return None
            field_name, sep, value = line.partition(":")
            if sep and value.startswith(" "):
                value = value[1:]
            if field_name == "data":
                data_lines.append(value)
            return None

        async for chunk in resp.aiter_bytes():
            total_bytes += len(chunk)
            if total_bytes > self._STREAM_LIMIT:
                raise McpServerUnavailableError(
                    f"MCP SSE stream too large (>{self._STREAM_LIMIT // 1024 // 1024}MB)"
                )
            decoded = decoder.decode(chunk, final=False)
            if first_text and decoded:
                first_text = False
                decoded = decoded.removeprefix("\ufeff")
            raw_text = pending + decoded
            carry_cr = raw_text.endswith("\r")
            if carry_cr:
                raw_text = raw_text[:-1]
            norm = raw_text.replace("\r\n", "\n").replace("\r", "\n")
            lines = norm.split("\n")
            pending = lines.pop() + ("\r" if carry_cr else "")
            for line in lines:
                matched = _handle_line(line)
                if matched is not None:
                    return matched

        tail_decoded = decoder.decode(b"", final=True)
        if first_text and tail_decoded:
            tail_decoded = tail_decoded.removeprefix("\ufeff")
        tail = pending + tail_decoded
        if tail:
            for line in tail.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
                matched = _handle_line(line)
                if matched is not None:
                    return matched

        matched = _flush_event()
        if matched is not None:
            return matched
        raise McpServerUnavailableError(
            "MCP HTTP SSE stream closed without matching JSON-RPC response"
        )

    # 向 stdio 或 TCP 通道写入一行 JSON-RPC 消息；通道已断时抛 _PreSendUnavailableError
    async def _write_line_locked(self, line: str) -> None:
        data = (line + "\n").encode()
        if self._transport == "stdio":
            if self._proc is None or self._proc.returncode is not None:
                raise _PreSendUnavailableError("MCP stdio subprocess has exited")
            w = self._proc.stdin
            if w is None or w.is_closing():
                raise _PreSendUnavailableError("stdio writer unavailable")
            try:
                w.write(data)
                await asyncio.wait_for(w.drain(), timeout=self._request_timeout)
            except (BrokenPipeError, ConnectionResetError, OSError, TimeoutError) as exc:
                raise _PreSendUnavailableError(f"MCP stdio write failed: {exc}") from exc
        elif self._transport == "tcp":
            w = self._tcp_writer
            if w is None or w.is_closing():
                raise _PreSendUnavailableError("tcp writer unavailable")
            try:
                w.write(data)
                await asyncio.wait_for(w.drain(), timeout=self._request_timeout)
            except (BrokenPipeError, ConnectionResetError, OSError, TimeoutError) as exc:
                raise _PreSendUnavailableError(f"MCP tcp write failed: {exc}") from exc
        else:
            raise _PreSendUnavailableError("MCP transport not connected")

    # 从 stdio 或 TCP 通道读取一行非空 JSON，在整次请求剩余超时内完成
    async def _read_line_locked(self, *, timeout: float | None = None) -> str:
        if self._reader is None:
            raise McpServerUnavailableError("reader unavailable")
        budget = self._request_timeout if timeout is None else timeout
        deadline = asyncio.get_running_loop().time() + budget
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise McpServerUnavailableError("MCP server read timeout")
            try:
                data = await asyncio.wait_for(self._reader.readline(), timeout=remaining)
            except TimeoutError:
                raise McpServerUnavailableError("MCP server read timeout")
            except asyncio.LimitOverrunError as exc:
                raise McpServerUnavailableError(
                    f"MCP response too large (>{self._STREAM_LIMIT // 1024 // 1024}MB): {exc}"
                ) from exc
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                raise McpServerUnavailableError(f"MCP read failed: {exc}") from exc
            if data == b"":
                raise McpServerUnavailableError("MCP server closed connection")
            line = data.decode(errors="replace").strip()
            if line:
                return line
