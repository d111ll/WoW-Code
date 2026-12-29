from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

logger = logging.getLogger(__name__)

_MAX_LSP_FRAME_BYTES = 16 * 1024 * 1024  # 16 MiB
_MAX_HEADER_LINES = 32
_MAX_HEADER_LINE_BYTES = 8 * 1024
_MAX_DOC_BYTES = 2 * 1024 * 1024  # 2 MiB
_MAX_OPEN_DOCS = 200
_MAX_DIAG_FILES = 256
_MAX_REPLY_TASKS = 64
_WRITE_TIMEOUT_S = 10.0

_SEVERITY_MAP: dict[int, str] = {
    1: "error",
    2: "warning",
    3: "info",
    4: "hint",
}

_WIN_DRIVE_URI_RE = re.compile(r"^/[A-Za-z]:")


class LspError(Exception):
    # 初始化 LSP JSON-RPC 错误异常
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"LSP error {code}: {message}")
        self.code = code
        self.message = message
        self.data = data


@dataclass(frozen=True)
class LspLocation:
    path: Path
    line: int        # 1-based
    column: int      # 1-based
    end_line: int    # 1-based
    end_column: int  # 1-based


@dataclass(frozen=True)
class LspDiagnostic:
    path: Path
    line: int        # 1-based
    column: int      # 1-based
    end_line: int    # 1-based
    end_column: int  # 1-based
    severity: str    # "error" | "warning" | "info" | "hint"
    message: str
    source: str = ""
    code: str = ""


# 校验超时参数必须为非布尔有限正数（或允许为 0）
def _validate_timeout(value: float, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    val = float(value)
    if allow_zero:
        if val < 0.0:
            raise ValueError(f"{name} must be >= 0")
    elif val <= 0.0:
        raise ValueError(f"{name} must be > 0")
    return val


# 在后台线程中安全读取受大小上限约束的 UTF-8 文件文本
def _read_text_bounded(path: Path, max_bytes: int) -> str:
    size = path.stat().st_size
    if size > max_bytes:
        raise LspError(-32002, f"file too large for LSP sync: {size} bytes")
    return path.read_bytes().decode("utf-8", errors="replace")


# 将本地绝对路径转换为标准 file:// URI
def path_to_uri(path: Path) -> str:
    return path.resolve().as_uri()


# 将 file:// URI 解析为本地 Path；拒绝非 file 协议、空字节与各类 Windows UNC 远程路径绕过
def uri_to_path(uri: str) -> Path | None:
    if not isinstance(uri, str) or not uri or "\x00" in uri:
        return None
    parsed = urlparse(uri)
    if parsed.scheme.lower() != "file":
        return None
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        return None
    raw_path = unquote(parsed.path)
    if not raw_path or "\x00" in raw_path:
        return None
    if raw_path.startswith(("//", "\\\\", "/\\", "\\/")):
        return None
    if _WIN_DRIVE_URI_RE.match(raw_path):
        raw_path = raw_path[1:]
    if raw_path.startswith(("//", "\\\\")):
        return None
    candidate = Path(raw_path)
    if candidate.drive.startswith("\\\\") or str(candidate).startswith(("\\\\", "//")):
        return None
    return candidate


# 规范化 URI 映射键，消除 Windows 盘符大小写与百分号编码差异
def normalize_uri_key(uri: str) -> str:
    path = uri_to_path(uri)
    if path is None:
        return uri
    try:
        return os.path.normcase(str(path.resolve()))
    except OSError:
        return os.path.normcase(str(path))


# 将 1-based 字符列号转换为 LSP 0-based UTF-16 代码单元偏移
def char_col_to_utf16(line_text: str, col_1based: int) -> int:
    col_idx = max(0, min(col_1based - 1, len(line_text)))
    return len(line_text[:col_idx].encode("utf-16-le")) // 2


# 将 LSP 0-based UTF-16 偏移转换为 1-based 字符列号
def utf16_to_char_col(line_text: str, utf16_offset: int) -> int:
    if utf16_offset <= 0:
        return 1
    units = 0
    for idx, ch in enumerate(line_text):
        if units >= utf16_offset:
            return idx + 1
        units += 2 if ord(ch) > 0xFFFF else 1
    return len(line_text) + 1


# 仅对位于工作区内且未超大小上限的文件加载并缓存行文本，用于 UTF-16 响应列号还原
def _load_workspace_lines_cached(
    path: Path,
    workspace_root: Path | None,
    cache: dict[str, list[str] | None],
) -> list[str] | None:
    try:
        resolved = path.resolve()
        if workspace_root is not None and not resolved.is_relative_to(workspace_root):
            return None
        key = os.path.normcase(str(resolved))
        if key in cache:
            return cache[key]
        if not resolved.is_file() or resolved.stat().st_size > _MAX_DOC_BYTES:
            cache[key] = None
            return None
        lines = resolved.read_bytes().decode("utf-8", errors="replace").splitlines()
        cache[key] = lines
        return lines
    except OSError:
        return None


# 将 LSP 0-based (line, utf16_char) 转换为 1-based 字符列号（若可读取行文本则还原非 BMP 代理对）
def _utf16_pos_to_1based_col(
    lines: list[str] | None,
    line_0based: int,
    utf16_char: int,
) -> int:
    if lines is not None and 0 <= line_0based < len(lines):
        return utf16_to_char_col(lines[line_0based], utf16_char)
    return max(1, utf16_char + 1)


# 解析单个 LSP Location 或 LocationLink 对象为统一 LspLocation，并在指定工作区时过滤越界路径
def _parse_location(
    item: Any,
    *,
    workspace_root: Path | None = None,
    line_cache: dict[str, list[str] | None] | None = None,
) -> LspLocation | None:
    if not isinstance(item, dict):
        return None
    raw_uri = item.get("uri")
    raw_range = item.get("range")
    if not isinstance(raw_uri, str) or not isinstance(raw_range, dict):
        raw_uri = item.get("targetUri")
        raw_range = item.get("targetSelectionRange") or item.get("targetRange")
    if not isinstance(raw_uri, str) or not isinstance(raw_range, dict):
        return None
    path = uri_to_path(raw_uri)
    if path is None:
        return None
    try:
        resolved = path.resolve()
    except OSError:
        return None
    if workspace_root is not None and not resolved.is_relative_to(workspace_root):
        return None
    start = raw_range.get("start")
    end = raw_range.get("end")
    if not isinstance(start, dict) or not isinstance(end, dict):
        return None
    s_line = start.get("line", 0)
    s_char = start.get("character", 0)
    e_line = end.get("line", s_line)
    e_char = end.get("character", s_char)
    if (
        isinstance(s_line, bool)
        or isinstance(s_char, bool)
        or isinstance(e_line, bool)
        or isinstance(e_char, bool)
        or not isinstance(s_line, int)
        or not isinstance(s_char, int)
        or not isinstance(e_line, int)
        or not isinstance(e_char, int)
    ):
        return None
    lines = (
        _load_workspace_lines_cached(resolved, workspace_root, line_cache)
        if line_cache is not None
        else None
    )
    return LspLocation(
        path=resolved,
        line=max(1, s_line + 1),
        column=_utf16_pos_to_1based_col(lines, s_line, s_char),
        end_line=max(1, e_line + 1),
        end_column=_utf16_pos_to_1based_col(lines, e_line, e_char),
    )


# 将 LSP Diagnostic 字典列表解析为 LspDiagnostic 列表，并还原 UTF-16 列号
def _parse_diagnostics(
    path: Path,
    raw_items: Any,
    *,
    workspace_root: Path | None = None,
) -> list[LspDiagnostic]:
    if not isinstance(raw_items, list):
        return []
    cache: dict[str, list[str] | None] = {}
    lines = _load_workspace_lines_cached(path, workspace_root, cache)
    out: list[LspDiagnostic] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        msg = item.get("message")
        if not isinstance(msg, str) or not msg.strip():
            continue
        rng = item.get("range")
        s_line = 0
        s_char = 0
        e_line = 0
        e_char = 0
        if isinstance(rng, dict):
            start = rng.get("start")
            end = rng.get("end")
            if isinstance(start, dict):
                raw_sl = start.get("line", 0)
                raw_sc = start.get("character", 0)
                if isinstance(raw_sl, int) and not isinstance(raw_sl, bool):
                    s_line = raw_sl
                if isinstance(raw_sc, int) and not isinstance(raw_sc, bool):
                    s_char = raw_sc
            if isinstance(end, dict):
                raw_el = end.get("line", s_line)
                raw_ec = end.get("character", s_char)
                if isinstance(raw_el, int) and not isinstance(raw_el, bool):
                    e_line = raw_el
                if isinstance(raw_ec, int) and not isinstance(raw_ec, bool):
                    e_char = raw_ec
        raw_sev = item.get("severity", 1)
        sev = (
            _SEVERITY_MAP.get(raw_sev, "info")
            if isinstance(raw_sev, int) and not isinstance(raw_sev, bool)
            else "info"
        )
        source = str(item.get("source", "")) if item.get("source") is not None else ""
        code_val = item.get("code")
        code = str(code_val) if code_val is not None else ""
        out.append(
            LspDiagnostic(
                path=path,
                line=max(1, s_line + 1),
                column=_utf16_pos_to_1based_col(lines, s_line, s_char),
                end_line=max(1, e_line + 1),
                end_column=_utf16_pos_to_1based_col(lines, e_line, e_char),
                severity=sev,
                message=msg.strip(),
                source=source,
                code=code,
            )
        )
    return out


class LspClient:
    # 初始化标准 stdio LSP 客户端实例
    def __init__(
        self,
        *,
        language: str,
        command: str,
        args: Sequence[str] = (),
        workspace_root: Path,
        env: dict[str, str] | None = None,
        request_timeout_s: float = 15.0,
        initialization_options: dict[str, Any] | None = None,
    ) -> None:
        self._language = language
        self._command = command
        self._args = list(args)
        self._workspace_root = workspace_root.resolve()
        self._env = dict(env) if env else {}
        self._request_timeout_s = max(
            0.1, _validate_timeout(request_timeout_s, "request_timeout_s")
        )
        self._initialization_options = (
            dict(initialization_options) if initialization_options else {}
        )

        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._reply_tasks: set[asyncio.Task[None]] = set()
        self._start_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self._doc_lock = asyncio.Lock()
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._next_id = 1

        # norm_key -> (uri, version, sha256)
        self._open_docs: OrderedDict[str, tuple[str, int, str]] = OrderedDict()
        # 有界 LRU 诊断缓存，防止长期运行字典无界增长
        self._diagnostics: OrderedDict[str, list[LspDiagnostic]] = OrderedDict()
        self._diag_seq: dict[str, int] = {}
        self._diag_cond = asyncio.Condition()

        self._supports_pull_diagnostics = False
        self._initialized = False
        self._closed = False

    # 返回 LSP 语言标识
    @property
    def language(self) -> str:
        return self._language

    # 返回客户端是否已初始化且底层语言服务器存活
    @property
    def is_alive(self) -> bool:
        return (
            self._initialized
            and not self._closed
            and self._proc is not None
            and self._proc.returncode is None
            and self._reader_task is not None
            and not self._reader_task.done()
        )

    # 判断目标路径是否严格位于工作区根目录内
    def _is_in_workspace(self, path: Path) -> bool:
        try:
            return path.resolve().is_relative_to(self._workspace_root)
        except OSError:
            return False

    # 写入有界诊断缓存并在超限时淘汰最久未更新条目
    def _store_diagnostics(self, key: str, items: list[LspDiagnostic]) -> None:
        if key in self._diagnostics:
            self._diagnostics.move_to_end(key)
        else:
            while len(self._diagnostics) >= _MAX_DIAG_FILES:
                evicted_key, _ = self._diagnostics.popitem(last=False)
                self._diag_seq.pop(evicted_key, None)
        self._diagnostics[key] = items

    # 串行启动语言服务器子进程并完成 LSP initialize/initialized 握手
    async def start(self) -> None:
        async with self._start_lock:
            if self._initialized and not self._closed:
                return
            self._closed = False
            merged_env = os.environ.copy()
            merged_env.update(self._env)
            try:
                self._proc = await asyncio.create_subprocess_exec(
                    self._command,
                    *self._args,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    cwd=str(self._workspace_root),
                    env=merged_env,
                    limit=1024 * 1024,
                )
                self._reader_task = asyncio.create_task(self._reader_loop())
                root_uri = path_to_uri(self._workspace_root)
                init_params: dict[str, Any] = {
                    "processId": os.getpid(),
                    "rootPath": str(self._workspace_root),
                    "rootUri": root_uri,
                    "workspaceFolders": [
                        {"uri": root_uri, "name": self._workspace_root.name or "workspace"}
                    ],
                    "clientInfo": {"name": "KamaClaude", "version": "0.1.0"},
                    "capabilities": {
                        "workspace": {
                            "workspaceFolders": True,
                            "configuration": True,
                        },
                        "textDocument": {
                            "synchronization": {
                                "dynamicRegistration": False,
                                "willSave": False,
                                "willSaveWaitUntil": False,
                                "didSave": True,
                            },
                            "definition": {
                                "dynamicRegistration": False,
                                "linkSupport": True,
                            },
                            "references": {
                                "dynamicRegistration": False,
                            },
                            "publishDiagnostics": {
                                "relatedInformation": False,
                            },
                            "diagnostic": {
                                "dynamicRegistration": False,
                            },
                        },
                    },
                }
                if self._initialization_options:
                    init_params["initializationOptions"] = self._initialization_options

                init_result = await self.request(
                    "initialize",
                    init_params,
                    timeout_s=self._request_timeout_s,
                )
                if isinstance(init_result, dict):
                    caps = init_result.get("capabilities")
                    if isinstance(caps, dict):
                        self._supports_pull_diagnostics = bool(caps.get("diagnosticProvider"))
                await self.notify("initialized", {})
                self._initialized = True
            except BaseException:
                await self.close()
                raise

    # 取消安全地优雅关闭语言服务器与子进程，确保即使遭遇 CancelledError 也必回收进程与缓存
    async def close(self) -> None:
        was_initialized = self._initialized
        was_closed = self._closed
        self._closed = True
        self._initialized = False

        proc = self._proc
        try:
            if was_initialized and not was_closed and proc is not None and proc.returncode is None:
                try:
                    await self.request("shutdown", None, timeout_s=1.5, allow_when_closing=True)
                except Exception:
                    pass
                try:
                    await self.notify("exit", None, allow_when_closing=True)
                except Exception:
                    pass

            if proc is not None and proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass

            for task in list(self._reply_tasks):
                task.cancel()
            if self._reply_tasks:
                await asyncio.gather(*self._reply_tasks, return_exceptions=True)

            reader = self._reader_task
            self._reader_task = None
            if reader is not None and not reader.done():
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)

            if proc is not None and proc.returncode is None:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=0.5)
                except TimeoutError:
                    try:
                        proc.terminate()
                    except ProcessLookupError:
                        pass
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=1.0)
                    except TimeoutError:
                        try:
                            proc.kill()
                        except ProcessLookupError:
                            pass
                        try:
                            await asyncio.wait_for(proc.wait(), timeout=1.0)
                        except TimeoutError:
                            pass
        finally:
            if proc is not None:
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
                if proc.returncode is None:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
            self._proc = None
            for task in list(self._reply_tasks):
                if not task.done():
                    task.cancel()
            self._reply_tasks.clear()
            if self._reader_task is not None and not self._reader_task.done():
                self._reader_task.cancel()
            self._reader_task = None
            self._fail_pending(LspError(-32000, "LSP client closed"))
            self._open_docs.clear()
            self._diagnostics.clear()
            self._diag_seq.clear()
        async with self._diag_cond:
            self._diag_cond.notify_all()

    # 发送带 Content-Length 帧头的原始 JSON-RPC 消息
    async def _send_raw(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            raise LspError(-32000, "LSP server process is not running")
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        frame = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
        async with self._write_lock:
            if proc.stdin.is_closing() or proc.returncode is not None:
                raise LspError(-32000, "LSP server stdin is closed")
            proc.stdin.write(frame)
            try:
                await asyncio.wait_for(proc.stdin.drain(), timeout=_WRITE_TIMEOUT_S)
            except (TimeoutError, OSError, BrokenPipeError, ConnectionResetError) as exc:
                raise LspError(-32000, f"LSP write failed: {exc}") from exc

    # 发送 JSON-RPC 请求并等待匹配 id 的响应
    async def request(
        self,
        method: str,
        params: Any,
        *,
        timeout_s: float | None = None,
        allow_when_closing: bool = False,
    ) -> Any:
        if self._closed and not allow_when_closing:
            raise LspError(-32000, "LSP client is closed")
        eff_timeout = (
            _validate_timeout(timeout_s, "timeout_s")
            if timeout_s is not None
            else self._request_timeout_s
        )
        req_id = self._next_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending[req_id] = fut
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        try:
            await self._send_raw(msg)
            return await asyncio.wait_for(fut, timeout=eff_timeout)
        except TimeoutError as exc:
            raise LspError(
                -32001, f"LSP request '{method}' timed out after {eff_timeout}s"
            ) from exc
        finally:
            self._pending.pop(req_id, None)

    # 发送 JSON-RPC 单向通知
    async def notify(
        self,
        method: str,
        params: Any,
        *,
        allow_when_closing: bool = False,
    ) -> None:
        if self._closed and not allow_when_closing:
            raise LspError(-32000, "LSP client is closed")
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        await self._send_raw(msg)

    # 在文档锁内读取并同步单个磁盘文件到语言服务器，返回 (uri, version, did_sync)
    async def sync_document(
        self,
        path: Path,
        *,
        language_id: str,
        force_change: bool = False,
    ) -> tuple[str, int, bool]:
        resolved = path.resolve()
        if not self._is_in_workspace(resolved):
            raise LspError(-32002, f"file escapes workspace boundary: {path}")
        uri = path_to_uri(resolved)
        key = normalize_uri_key(uri)

        async with self._doc_lock:
            text = await asyncio.to_thread(_read_text_bounded, resolved, _MAX_DOC_BYTES)
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            existing = self._open_docs.get(key)
            if existing is None:
                while len(self._open_docs) >= _MAX_OPEN_DOCS:
                    old_key, (old_uri, _, _) = self._open_docs.popitem(last=False)
                    self._diagnostics.pop(old_key, None)
                    self._diag_seq.pop(old_key, None)
                    try:
                        await self.notify(
                            "textDocument/didClose",
                            {"textDocument": {"uri": old_uri}},
                        )
                    except Exception:
                        pass
                version = 1
                await self.notify(
                    "textDocument/didOpen",
                    {
                        "textDocument": {
                            "uri": uri,
                            "languageId": language_id,
                            "version": version,
                            "text": text,
                        }
                    },
                )
                self._open_docs[key] = (uri, version, digest)
                return uri, version, True

            self._open_docs.move_to_end(key)
            old_uri, old_version, old_digest = existing
            if digest != old_digest or force_change:
                version = old_version + 1
                await self.notify(
                    "textDocument/didChange",
                    {
                        "textDocument": {"uri": old_uri, "version": version},
                        "contentChanges": [{"text": text}],
                    },
                )
                await self.notify(
                    "textDocument/didSave",
                    {
                        "textDocument": {"uri": old_uri},
                        "text": text,
                    },
                )
                self._open_docs[key] = (old_uri, version, digest)
                return old_uri, version, True
            return old_uri, old_version, False

    # 查询指定位置（1-based 行列）的符号定义位置列表
    async def definition(
        self,
        path: Path,
        line_1based: int,
        col_1based: int,
        *,
        language_id: str,
    ) -> list[LspLocation]:
        uri, _, _ = await self.sync_document(path, language_id=language_id)
        utf16_col = await asyncio.to_thread(self._compute_utf16_col, path, line_1based, col_1based)
        result = await self.request(
            "textDocument/definition",
            {
                "textDocument": {"uri": uri},
                "position": {"line": max(0, line_1based - 1), "character": utf16_col},
            },
        )
        return await asyncio.to_thread(self._extract_locations, result)

    # 查询指定位置（1-based 行列）的所有工作区引用位置列表
    async def references(
        self,
        path: Path,
        line_1based: int,
        col_1based: int,
        *,
        language_id: str,
        include_declaration: bool = True,
    ) -> list[LspLocation]:
        uri, _, _ = await self.sync_document(path, language_id=language_id)
        utf16_col = await asyncio.to_thread(self._compute_utf16_col, path, line_1based, col_1based)
        result = await self.request(
            "textDocument/references",
            {
                "textDocument": {"uri": uri},
                "position": {"line": max(0, line_1based - 1), "character": utf16_col},
                "context": {"includeDeclaration": include_declaration},
            },
        )
        return await asyncio.to_thread(self._extract_locations, result)

    # 获取指定文件的 LSP 诊断结果（优先 pull，崩溃/超时向外传播；push 仅在同步或首次时等待）
    async def get_diagnostics(
        self,
        path: Path,
        *,
        language_id: str,
        wait_s: float = 0.8,
        force_sync: bool = False,
    ) -> list[LspDiagnostic]:
        valid_wait = _validate_timeout(wait_s, "wait_s", allow_zero=True)
        resolved = path.resolve()
        key = normalize_uri_key(path_to_uri(resolved))
        seq_before = self._diag_seq.get(key, 0)
        uri, _, did_sync = await self.sync_document(
            resolved,
            language_id=language_id,
            force_change=force_sync,
        )

        if self._supports_pull_diagnostics:
            try:
                pull_res = await self.request(
                    "textDocument/diagnostic",
                    {"textDocument": {"uri": uri}},
                )
                if isinstance(pull_res, dict):
                    kind = pull_res.get("kind")
                    if kind == "full":
                        parsed = await asyncio.to_thread(
                            _parse_diagnostics,
                            resolved,
                            pull_res.get("items", []),
                            workspace_root=self._workspace_root,
                        )
                        self._store_diagnostics(key, parsed)
                        return list(parsed)
                    if kind == "unchanged":
                        return list(self._diagnostics.get(key, []))
            except LspError as exc:
                if exc.code == -32601:
                    self._supports_pull_diagnostics = False
                else:
                    raise

        should_wait = valid_wait > 0 and (did_sync or key not in self._diagnostics)
        if should_wait and self._diag_seq.get(key, 0) <= seq_before:
            deadline = time.monotonic() + valid_wait
            async with self._diag_cond:
                while (
                    not self._closed
                    and self.is_alive
                    and self._diag_seq.get(key, 0) <= seq_before
                ):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        await asyncio.wait_for(self._diag_cond.wait(), timeout=remaining)
                    except TimeoutError:
                        break

        if not self.is_alive and self._diag_seq.get(key, 0) <= seq_before:
            raise LspError(-32000, f"LSP server ({self._language}) disconnected")

        return list(self._diagnostics.get(key, []))

    # 返回当前语言服务器已缓存的全部工作区内文件诊断列表
    def all_diagnostics(self) -> list[LspDiagnostic]:
        items: list[LspDiagnostic] = []
        for diag_list in self._diagnostics.values():
            for d in diag_list:
                if self._is_in_workspace(d.path):
                    items.append(d)
        return items

    # 读取目标行并将 1-based 字符列换算为 LSP 0-based UTF-16 列偏移
    def _compute_utf16_col(self, path: Path, line_1based: int, col_1based: int) -> int:
        try:
            lines = path.read_bytes().decode("utf-8", errors="replace").splitlines()
            if 1 <= line_1based <= len(lines):
                return char_col_to_utf16(lines[line_1based - 1], col_1based)
        except OSError:
            pass
        return max(0, col_1based - 1)

    # 统一解析单条或数组形式的 LSP Location / LocationLink 响应，过滤越界 URI 并还原 UTF-16 列号
    def _extract_locations(self, result: Any) -> list[LspLocation]:
        raw_list: list[Any]
        if result is None:
            return []
        if isinstance(result, dict):
            raw_list = [result]
        elif isinstance(result, list):
            raw_list = result
        else:
            return []
        seen: set[tuple[str, int, int]] = set()
        line_cache: dict[str, list[str] | None] = {}
        locations: list[LspLocation] = []
        for item in raw_list:
            loc = _parse_location(
                item,
                workspace_root=self._workspace_root,
                line_cache=line_cache,
            )
            if loc is None:
                continue
            dedup_key = (os.path.normcase(str(loc.path)), loc.line, loc.column)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            locations.append(loc)
        return locations

    # 持续读取 stdout 的 LSP 帧并分派响应、服务端请求与诊断通知
    async def _reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        stdout = proc.stdout
        try:
            while not self._closed:
                msg = await self._read_frame(stdout)
                if msg is None:
                    break
                if not msg:
                    continue
                has_id = "id" in msg
                has_method = isinstance(msg.get("method"), str)
                if has_id and not has_method:
                    self._handle_response(msg)
                elif has_id and has_method:
                    self._spawn_server_request_reply(msg)
                elif has_method:
                    await self._handle_notification(msg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("LSP reader loop terminated (%s): %s", self._language, exc)
        finally:
            self._closed = True
            self._initialized = False
            self._fail_pending(LspError(-32000, f"LSP server ({self._language}) disconnected"))
            async with self._diag_cond:
                self._diag_cond.notify_all()

    # 从 StreamReader 按 Content-Length 协议读取一帧 JSON 对象；EOF 返回 None
    async def _read_frame(self, stdout: asyncio.StreamReader) -> dict[str, Any] | None:
        content_length: int | None = None
        saw_separator = False
        for _idx in range(_MAX_HEADER_LINES):
            raw_line = await stdout.readline()
            if not raw_line:
                return None
            if len(raw_line) > _MAX_HEADER_LINE_BYTES:
                raise LspError(-32700, "LSP header line exceeds maximum length")
            line = raw_line.decode("ascii", errors="replace").strip()
            if not line:
                saw_separator = True
                break
            if ":" in line:
                h_name, h_val = line.split(":", 1)
                if h_name.strip().lower() == "content-length":
                    try:
                        parsed_len = int(h_val.strip())
                    except ValueError as exc:
                        raise LspError(-32700, f"Invalid Content-Length: {h_val!r}") from exc
                    if parsed_len < 0 or parsed_len > _MAX_LSP_FRAME_BYTES:
                        raise LspError(-32700, f"Out-of-bounds Content-Length: {parsed_len}")
                    content_length = parsed_len
        if not saw_separator:
            raise LspError(-32700, "Too many header lines without empty separator in LSP frame")
        if content_length is None:
            raise LspError(-32700, "Missing Content-Length header in LSP frame")
        try:
            body = await stdout.readexactly(content_length)
        except asyncio.IncompleteReadError:
            return None
        try:
            decoded = json.loads(body.decode("utf-8", errors="replace").lstrip("\ufeff"))
        except json.JSONDecodeError:
            return {}
        return decoded if isinstance(decoded, dict) else {}

    # 将收到的 JSON-RPC 响应分派给对应的挂起 Future
    def _handle_response(self, msg: dict[str, Any]) -> None:
        req_id = msg.get("id")
        if not isinstance(req_id, int) or isinstance(req_id, bool):
            return
        fut = self._pending.pop(req_id, None)
        if fut is None or fut.done():
            return
        if "error" in msg and msg["error"] is not None:
            err = msg["error"]
            if isinstance(err, dict):
                raw_code = err.get("code", -32603)
                code = (
                    raw_code
                    if isinstance(raw_code, int) and not isinstance(raw_code, bool)
                    else -32603
                )
                message = str(err.get("message", "Unknown LSP error"))
                fut.set_exception(LspError(code, message, err.get("data")))
            else:
                fut.set_exception(LspError(-32603, str(err)))
        else:
            fut.set_result(msg.get("result"))

    # 异步回复语言服务器发起的反向请求（受并发上限保护，避免任务洪泛）
    def _spawn_server_request_reply(self, msg: dict[str, Any]) -> None:
        if len(self._reply_tasks) >= _MAX_REPLY_TASKS:
            logger.debug(
                "LSP reply task limit reached (%s); dropping server request", self._language
            )
            return
        req_id = msg.get("id")
        method = str(msg.get("method", ""))
        params = msg.get("params")

        # 构建并发送标准反向请求应答
        async def _reply() -> None:
            response: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id}
            if method == "workspace/configuration":
                items = params.get("items", []) if isinstance(params, dict) else []
                response["result"] = [{} for _ in items] if isinstance(items, list) else []
            elif method in (
                "client/registerCapability",
                "client/unregisterCapability",
                "window/workDoneProgress/create",
            ):
                response["result"] = None
            elif method == "workspace/applyEdit":
                response["result"] = {
                    "applied": False,
                    "failureReason": "KamaClaude LSP client is read-only",
                }
            else:
                response["error"] = {
                    "code": -32601,
                    "message": f"Method not supported by client: {method}",
                }
            try:
                await self._send_raw(response)
            except Exception:
                pass

        task = asyncio.create_task(_reply())
        self._reply_tasks.add(task)
        task.add_done_callback(self._reply_tasks.discard)

    # 处理语言服务器主动推送的通知（仅接收工作区内文件的 publishDiagnostics 并还原 UTF-16 列号）
    async def _handle_notification(self, msg: dict[str, Any]) -> None:
        method = msg.get("method")
        params = msg.get("params")
        if method == "textDocument/publishDiagnostics" and isinstance(params, dict):
            raw_uri = params.get("uri")
            if not isinstance(raw_uri, str) or not raw_uri:
                return
            path = uri_to_path(raw_uri)
            if path is None or not self._is_in_workspace(path):
                return
            resolved = path.resolve()
            key = normalize_uri_key(raw_uri)
            parsed = await asyncio.to_thread(
                _parse_diagnostics,
                resolved,
                params.get("diagnostics", []),
                workspace_root=self._workspace_root,
            )
            self._store_diagnostics(key, parsed)
            self._diag_seq[key] = self._diag_seq.get(key, 0) + 1
            async with self._diag_cond:
                self._diag_cond.notify_all()

    # 将所有尚未完成的请求 Future 统一置为指定异常
    def _fail_pending(self, exc: Exception) -> None:
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(exc)
        self._pending.clear()
