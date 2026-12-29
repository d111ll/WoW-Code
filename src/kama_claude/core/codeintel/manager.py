from __future__ import annotations

import asyncio
import logging
import os
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kama_claude.core.codeintel.lsp_client import (
    LspClient,
    LspDiagnostic,
    LspError,
    LspLocation,
)
from kama_claude.core.codeintel.repo_map import (
    generate_repo_map,
    python_syntax_diagnostics,
    static_find_references,
    static_go_to_definition,
)
from kama_claude.core.config import LspConfig, LspServerConfig

logger = logging.getLogger(__name__)

_MAX_RESTARTS = 2
_RESTART_COOLDOWN_S = 10.0

# 默认扩展名到 (语言服务器键, LSP languageId) 映射
_DEFAULT_EXT_MAP: dict[str, tuple[str, str]] = {
    ".py": ("python", "python"),
    ".pyi": ("python", "python"),
    ".ts": ("typescript", "typescript"),
    ".tsx": ("typescript", "typescriptreact"),
    ".js": ("typescript", "javascript"),
    ".jsx": ("typescript", "javascriptreact"),
    ".mjs": ("typescript", "javascript"),
    ".cjs": ("typescript", "javascript"),
    ".rs": ("rust", "rust"),
    ".go": ("go", "go"),
}

# 内建语言服务器按需探测候选列表（仅当本机 PATH 存在对应二进制时启动）
_BUILTIN_SERVER_CANDIDATES: dict[str, list[tuple[str, list[str]]]] = {
    "python": [
        ("basedpyright-langserver", ["--stdio"]),
        ("pyright-langserver", ["--stdio"]),
        ("pylsp", []),
    ],
    "typescript": [
        ("typescript-language-server", ["--stdio"]),
    ],
    "rust": [
        ("rust-analyzer", []),
    ],
    "go": [
        ("gopls", []),
    ],
}

_SEVERITY_ORDER: dict[str, int] = {
    "error": 0,
    "warning": 1,
    "info": 2,
    "hint": 3,
}


@dataclass(frozen=True)
class CodeIntelLocationsResult:
    locations: list[LspLocation]
    backend: str  # 例如 "lsp:python" | "static-index"
    symbol: str = ""
    note: str = ""


@dataclass(frozen=True)
class CodeIntelDiagnosticsResult:
    diagnostics: list[LspDiagnostic]
    backend: str  # 例如 "lsp:python" | "ast-fallback" | "none"
    total_count: int = 0
    note: str = ""


class CodeIntelManager:
    # 初始化代码智能管理器，按需懒启动各语言 LSP 客户端并管理静态兜底
    def __init__(
        self,
        workspace_root: Path,
        config: LspConfig | None = None,
    ) -> None:
        self._workspace_root = workspace_root.resolve()
        self._config = config or LspConfig()
        self._clients: dict[str, LspClient] = {}
        self._in_flight_clients: set[LspClient] = set()
        self._lang_locks: dict[str, asyncio.Lock] = {}
        self._unavailable_langs: set[str] = set()
        self._restart_counts: dict[str, int] = {}
        self._last_fail_ts: dict[str, float] = {}
        self._closed = False

        # 自定义配置映射：language -> LspServerConfig，以及自定义扩展名覆盖
        self._custom_servers: dict[str, LspServerConfig] = {}
        self._ext_map: dict[str, tuple[str, str]] = dict(_DEFAULT_EXT_MAP)
        for srv in self._config.servers:
            lang = srv.language.strip().lower()
            self._custom_servers[lang] = srv
            for ext in srv.extensions:
                norm_ext = ext.strip().lower()
                if norm_ext.startswith("."):
                    self._ext_map[norm_ext] = (lang, lang)

    # 返回当前工作区根目录
    @property
    def workspace_root(self) -> Path:
        return self._workspace_root

    # 返回当前 LSP 配置
    @property
    def config(self) -> LspConfig:
        return self._config

    # 根据文件扩展名解析 (语言服务器键, LSP languageId)；未知语言返回 None
    def detect_language(self, path: Path) -> tuple[str, str] | None:
        return self._ext_map.get(path.suffix.lower())

    # 解析指定语言的启动命令、参数、环境变量与初始化选项；未找到可执行文件返回 None
    def _resolve_server_spec(
        self, language: str
    ) -> tuple[str, list[str], dict[str, str], dict[str, Any]] | None:
        custom = self._custom_servers.get(language)
        if custom is not None:
            resolved_cmd = self._resolve_executable(custom.command)
            if resolved_cmd is None:
                return None
            return (
                resolved_cmd,
                list(custom.args),
                dict(custom.env),
                dict(custom.initialization_options),
            )

        for cmd, args in _BUILTIN_SERVER_CANDIDATES.get(language, []):
            resolved_cmd = self._resolve_executable(cmd)
            if resolved_cmd is not None:
                return resolved_cmd, list(args), {}, {}
        return None

    # 解析可执行文件路径（支持绝对路径直接校验或通过 PATH 查找）
    def _resolve_executable(self, command: str) -> str | None:
        if not command:
            return None
        p = Path(command)
        if p.is_absolute() or os.sep in command or (os.altsep and os.altsep in command):
            return str(p) if p.is_file() else None
        return shutil.which(command)

    # 按需获取或懒启动指定语言的 LSP 客户端；统一校验重启配额、冷却与 stop_all 并发安全
    async def _get_or_start_client(self, language: str) -> LspClient | None:
        if self._closed or not self._config.enabled:
            return None
        if language in self._unavailable_langs:
            return None

        lock = self._lang_locks.setdefault(language, asyncio.Lock())
        async with lock:
            if self._closed or not self._config.enabled or language in self._unavailable_langs:
                return None
            existing = self._clients.get(language)
            if existing is not None and existing.is_alive:
                return existing
            if existing is not None:
                # 清理已崩溃的旧客户端并可靠记录一次故障与冷却起点
                await existing.close()
                self._clients.pop(language, None)
                self._restart_counts[language] = self._restart_counts.get(language, 0) + 1
                self._last_fail_ts[language] = max(
                    self._last_fail_ts.get(language, 0.0), time.monotonic()
                )

            # 统一在启动前检查总失败次数上限与冷却期（覆盖首次启动失败与运行中崩溃两种模式）
            if self._restart_counts.get(language, 0) > _MAX_RESTARTS:
                logger.warning(
                    "LSP server for '%s' exceeded max restarts (%d); falling back to static",
                    language,
                    _MAX_RESTARTS,
                )
                self._unavailable_langs.add(language)
                return None
            last_fail = self._last_fail_ts.get(language, 0.0)
            if last_fail and (time.monotonic() - last_fail) < _RESTART_COOLDOWN_S:
                return None

            spec = self._resolve_server_spec(language)
            if spec is None:
                self._unavailable_langs.add(language)
                return None
            cmd, args, env, init_opts = spec
            client = LspClient(
                language=language,
                command=cmd,
                args=args,
                workspace_root=self._workspace_root,
                env=env,
                request_timeout_s=self._config.request_timeout_s,
                initialization_options=init_opts,
            )
            self._in_flight_clients.add(client)
            try:
                await client.start()
            except asyncio.CancelledError:
                await client.close()
                raise
            except Exception as exc:
                logger.warning("Failed to start LSP server '%s' (%s): %s", language, cmd, exc)
                await client.close()
                self._restart_counts[language] = self._restart_counts.get(language, 0) + 1
                self._last_fail_ts[language] = time.monotonic()
                if self._restart_counts[language] > _MAX_RESTARTS:
                    self._unavailable_langs.add(language)
                return None
            finally:
                self._in_flight_clients.discard(client)

            if self._closed:
                await client.close()
                return None

            self._clients[language] = client
            return client

    # 定位符号定义：优先走 LSP，不可用或报错时自动降级到静态 AST/符号索引
    async def go_to_definition(
        self,
        path: Path,
        line: int,
        column: int,
    ) -> CodeIntelLocationsResult:
        resolved = path.resolve()
        lang_info = self.detect_language(resolved)
        if lang_info is not None:
            server_key, lang_id = lang_info
            client = await self._get_or_start_client(server_key)
            if client is not None:
                try:
                    locs = await client.definition(resolved, line, column, language_id=lang_id)
                    return CodeIntelLocationsResult(
                        locations=locs,
                        backend=f"lsp:{server_key}",
                    )
                except LspError as exc:
                    logger.debug("LSP definition failed (%s): %s", server_key, exc)
                    self._last_fail_ts[server_key] = time.monotonic()

        symbol, fallback_locs = await asyncio.to_thread(
            static_go_to_definition,
            self._workspace_root,
            resolved,
            line,
            column,
        )
        return CodeIntelLocationsResult(
            locations=fallback_locs,
            backend="static-index",
            symbol=symbol,
            note="LSP unavailable; resolved via static symbol index",
        )

    # 查找符号引用：优先走 LSP，不可用或报错时自动降级到工作区静态词边界检索
    async def find_references(
        self,
        path: Path,
        line: int,
        column: int,
        *,
        include_declaration: bool = True,
        max_results: int = 50,
    ) -> CodeIntelLocationsResult:
        resolved = path.resolve()
        lang_info = self.detect_language(resolved)
        if lang_info is not None:
            server_key, lang_id = lang_info
            client = await self._get_or_start_client(server_key)
            if client is not None:
                try:
                    locs = await client.references(
                        resolved,
                        line,
                        column,
                        language_id=lang_id,
                        include_declaration=include_declaration,
                    )
                    return CodeIntelLocationsResult(
                        locations=locs[:max_results],
                        backend=f"lsp:{server_key}",
                    )
                except LspError as exc:
                    logger.debug("LSP references failed (%s): %s", server_key, exc)
                    self._last_fail_ts[server_key] = time.monotonic()

        symbol, fallback_locs = await asyncio.to_thread(
            static_find_references,
            self._workspace_root,
            resolved,
            line,
            column,
            include_declaration=include_declaration,
            max_results=max_results,
        )
        return CodeIntelLocationsResult(
            locations=fallback_locs,
            backend="static-search",
            symbol=symbol,
            note="LSP unavailable; resolved via static workspace search",
        )

    # 获取单文件或全工作区已打开文件的诊断信息，按严重度过滤并排序截断
    async def get_diagnostics(
        self,
        path: Path | None = None,
        *,
        severity: str = "all",
        force_sync: bool = False,
    ) -> CodeIntelDiagnosticsResult:
        raw_diags: list[LspDiagnostic] = []
        backend = "none"
        note = ""

        if path is not None:
            resolved = path.resolve()
            lang_info = self.detect_language(resolved)
            used_lsp = False
            if lang_info is not None:
                server_key, lang_id = lang_info
                client = await self._get_or_start_client(server_key)
                if client is not None:
                    try:
                        raw_diags = await client.get_diagnostics(
                            resolved,
                            language_id=lang_id,
                            wait_s=self._config.diagnostic_wait_s,
                            force_sync=force_sync,
                        )
                        backend = f"lsp:{server_key}"
                        used_lsp = True
                    except LspError as exc:
                        logger.debug("LSP diagnostics failed (%s): %s", server_key, exc)
                        self._last_fail_ts[server_key] = time.monotonic()
            if not used_lsp:
                if resolved.suffix.lower() in (".py", ".pyi"):
                    raw_diags = await asyncio.to_thread(python_syntax_diagnostics, resolved)
                    backend = "ast-fallback"
                    note = "LSP server unavailable; checked Python syntax via AST"
                else:
                    backend = "none"
                    note = "No LSP server available for this file type"
        else:
            alive_clients = [c for c in list(self._clients.values()) if c.is_alive]
            for client in alive_clients:
                raw_diags.extend(client.all_diagnostics())
            backend = "lsp:workspace" if alive_clients else "none"
            if not alive_clients:
                note = "No active LSP servers; pass a file path to trigger language diagnostics"

        filtered = self._filter_and_sort_diagnostics(raw_diags, severity=severity)
        total = len(filtered)
        capped = filtered[: self._config.max_diagnostics]
        return CodeIntelDiagnosticsResult(
            diagnostics=capped,
            backend=backend,
            total_count=total,
            note=note,
        )

    # 在 edit_file 成功后自动同步文档并格式化回传当前文件的错误/警告诊断，绝不抛异常
    async def post_edit_diagnostics(self, path: Path) -> str:
        if self._closed or not self._config.enabled or not self._config.auto_diagnostics_on_edit:
            return ""
        try:
            resolved = path.resolve()
            if not resolved.is_relative_to(self._workspace_root):
                return ""
            res = await self.get_diagnostics(resolved, severity="warning", force_sync=True)
        except Exception as exc:
            logger.debug("post_edit_diagnostics skipped for %s: %s", path, exc)
            return ""

        if not res.diagnostics:
            return ""

        err_cnt = sum(1 for d in res.diagnostics if d.severity == "error")
        warn_cnt = sum(1 for d in res.diagnostics if d.severity == "warning")
        rel = self._format_rel_path(resolved)
        lines = [
            f"[Diagnostics ({res.backend}) for {rel}: "
            f"{err_cnt} error(s), {warn_cnt} warning(s)]"
        ]
        for diag in res.diagnostics:
            lines.append(self._format_diag_line(diag))
        if res.total_count > len(res.diagnostics):
            lines.append(
                f"... (+{res.total_count - len(res.diagnostics)} more diagnostics omitted)"
            )
        return "\n".join(lines)

    # 生成工作区或子目录的压缩符号依赖地图（放到后台线程避免阻塞事件循环）
    async def build_repo_map(
        self,
        scan_root: Path | None = None,
        *,
        max_files: int = 30,
        max_tokens: int = 2000,
        focus_files: Sequence[Path] = (),
    ) -> str:
        return await asyncio.to_thread(
            generate_repo_map,
            self._workspace_root,
            scan_root=scan_root,
            max_files=max_files,
            max_tokens=max_tokens,
            focus_files=focus_files,
        )

    # 停止并清理全部已启动与在途启动中的 LSP 语言服务器
    async def stop_all(self) -> None:
        self._closed = True
        clients = list(self._clients.values())
        in_flight = list(self._in_flight_clients)
        self._clients.clear()
        to_close: list[LspClient] = []
        seen_ids: set[int] = set()
        for c in (*clients, *in_flight):
            if id(c) not in seen_ids:
                seen_ids.add(id(c))
                to_close.append(c)
        if to_close:
            await asyncio.gather(*(c.close() for c in to_close), return_exceptions=True)

    # 按严重度过滤并按 (严重度, 文件路径, 行号, 列号) 排序诊断条目
    def _filter_and_sort_diagnostics(
        self,
        diags: Sequence[LspDiagnostic],
        *,
        severity: str,
    ) -> list[LspDiagnostic]:
        if severity == "error":
            kept = [d for d in diags if d.severity == "error"]
        elif severity == "warning":
            kept = [d for d in diags if d.severity in ("error", "warning")]
        else:
            kept = list(diags)
        kept.sort(
            key=lambda d: (
                _SEVERITY_ORDER.get(d.severity, 9),
                str(d.path),
                d.line,
                d.column,
            )
        )
        return kept

    # 将文件路径格式化为相对于工作区根目录的 POSIX 路径
    def _format_rel_path(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self._workspace_root).as_posix()
        except ValueError:
            return str(path)

    # 将单条诊断格式化为紧凑易读的单行摘要
    def _format_diag_line(self, diag: LspDiagnostic) -> str:
        rel = self._format_rel_path(diag.path)
        meta_parts = [p for p in (diag.source, diag.code) if p]
        meta = f" ({':'.join(meta_parts)})" if meta_parts else ""
        return f"- {rel}:{diag.line}:{diag.column} [{diag.severity}] {diag.message}{meta}"
