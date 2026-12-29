from __future__ import annotations

import os
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from kama_claude.core.acp.protocol import classify_tool_kind
from kama_claude.core.agents.loader import AgentProfile
from kama_claude.core.codeintel import (
    CodeIntelManager,
    FindReferencesTool,
    GetDiagnosticsTool,
    GoToDefinitionTool,
    LspClient,
    RepoMapTool,
    char_col_to_utf16,
    generate_repo_map,
    normalize_uri_key,
    path_to_uri,
    python_syntax_diagnostics,
    uri_to_path,
    utf16_to_char_col,
)
from kama_claude.core.config import KamaConfig, LspConfig, LspServerConfig, get_config
from kama_claude.core.events.bus import EventBus
from kama_claude.core.llm.types import LlmResponse, UsageStats
from kama_claude.core.permissions.policy import PermissionDecision, evaluate
from kama_claude.core.runner import AgentRunner
from kama_claude.core.subagent.registry import BackgroundTaskRegistry
from kama_claude.core.subagent.tool import SpawnAgentTool
from kama_claude.core.tools.builtin.edit_file import EditFileTool

# 构造真实的 stdio LSP 3.17 测试语言服务器脚本（支持 push/pull 诊断、定义/引用、反向请求与可控崩溃）
_FAKE_LSP_SCRIPT = textwrap.dedent(
    """\
    import json
    import os
    import sys
    from pathlib import Path
    from urllib.parse import unquote, urlparse

    MODE = os.environ.get("FAKE_LSP_MODE", "push")
    CRASH_ON_DEF = os.environ.get("FAKE_LSP_CRASH_ON_DEF", "0") == "1"
    STATE_FILE = os.environ.get("FAKE_LSP_STATE_FILE", "")
    docs = {}
    apply_edit_reply = None

    def send(msg):
        body = json.dumps(msg).encode("utf-8")
        header = f"Content-Length: {len(body)}\\r\\n\\r\\n".encode("ascii")
        sys.stdout.buffer.write(header + body)
        sys.stdout.buffer.flush()

    def read_msg():
        content_length = None
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                return None
            s = line.decode("ascii", errors="replace").strip()
            if not s:
                break
            if ":" in s:
                k, v = s.split(":", 1)
                if k.strip().lower() == "content-length":
                    content_length = int(v.strip())
        if content_length is None:
            return None
        body = sys.stdin.buffer.read(content_length)
        if len(body) < content_length:
            return None
        return json.loads(body.decode("utf-8"))

    def compute_diags(text):
        diags = []
        for idx, line in enumerate(text.splitlines()):
            if "BROKEN_TYPE" in line:
                diags.append({
                    "range": {
                        "start": {"line": idx, "character": line.index("BROKEN_TYPE")},
                        "end": {"line": idx, "character": line.index("BROKEN_TYPE") + 11},
                    },
                    "severity": 1,
                    "source": "fake-pyright",
                    "code": "reportGeneralTypeIssues",
                    "message": "Cannot assign BROKEN_TYPE to int",
                })
            if "WARN_ME" in line:
                diags.append({
                    "range": {
                        "start": {"line": idx, "character": 0},
                        "end": {"line": idx, "character": 7},
                    },
                    "severity": 2,
                    "source": "fake-pyright",
                    "code": "reportUnusedVariable",
                    "message": "Unused marker WARN_ME",
                })
        return diags

    def record_state(entry):
        if STATE_FILE:
            with open(STATE_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\\n")

    while True:
        msg = read_msg()
        if msg is None:
            break
        method = msg.get("method")
        req_id = msg.get("id")
        if method is None and req_id is not None:
            record_state({"server_req_reply": msg})
            continue
        if method == "initialize":
            caps = {
                "textDocumentSync": 1,
                "definitionProvider": True,
                "referencesProvider": True,
            }
            if MODE == "pull":
                caps["diagnosticProvider"] = {"interFileDependencies": False}
            send({"jsonrpc": "2.0", "id": req_id, "result": {"capabilities": caps}})
        elif method == "initialized":
            send({
                "jsonrpc": "2.0",
                "id": 9001,
                "method": "workspace/configuration",
                "params": {"items": [{"section": "python"}]},
            })
            send({
                "jsonrpc": "2.0",
                "id": 9002,
                "method": "workspace/applyEdit",
                "params": {"edit": {}},
            })
        elif method == "textDocument/didOpen":
            td = msg["params"]["textDocument"]
            uri = td["uri"]
            docs[uri] = td["text"]
            if MODE == "push":
                send({
                    "jsonrpc": "2.0",
                    "method": "textDocument/publishDiagnostics",
                    "params": {"uri": uri, "diagnostics": compute_diags(td["text"])},
                })
        elif method == "textDocument/didChange":
            uri = msg["params"]["textDocument"]["uri"]
            changes = msg["params"]["contentChanges"]
            if changes:
                docs[uri] = changes[-1]["text"]
            if MODE == "push":
                send({
                    "jsonrpc": "2.0",
                    "method": "textDocument/publishDiagnostics",
                    "params": {"uri": uri, "diagnostics": compute_diags(docs[uri])},
                })
        elif method == "textDocument/didSave":
            pass
        elif method == "textDocument/diagnostic":
            uri = msg["params"]["textDocument"]["uri"]
            items = compute_diags(docs.get(uri, ""))
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"kind": "full", "items": items},
            })
        elif method == "textDocument/definition":
            if CRASH_ON_DEF:
                sys.exit(2)
            uri = msg["params"]["textDocument"]["uri"]
            pos = msg["params"]["position"]
            # 使用 LocationLink 形式返回，同时覆盖 LocationLink 解析逻辑
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": [{
                    "targetUri": uri,
                    "targetRange": {
                        "start": {"line": 0, "character": 4},
                        "end": {"line": 0, "character": 10},
                    },
                    "targetSelectionRange": {
                        "start": {"line": 0, "character": 4},
                        "end": {"line": 0, "character": 10},
                    },
                }],
            })
            record_state({"def_pos": pos})
        elif method == "textDocument/references":
            uri = msg["params"]["textDocument"]["uri"]
            inc = msg["params"].get("context", {}).get("includeDeclaration", True)
            locs = [
                {
                    "uri": uri,
                    "range": {
                        "start": {"line": 0, "character": 4},
                        "end": {"line": 0, "character": 10},
                    },
                },
                {
                    "uri": uri,
                    "range": {
                        "start": {"line": 3, "character": 8},
                        "end": {"line": 3, "character": 14},
                    },
                },
            ]
            if not inc:
                locs = locs[1:]
            send({"jsonrpc": "2.0", "id": req_id, "result": locs})
        elif method == "shutdown":
            send({"jsonrpc": "2.0", "id": req_id, "result": None})
        elif method == "exit":
            break
    """
)


# 写出临时假 LSP 服务器脚本并返回路径
def _write_fake_lsp(tmp_path: Path) -> Path:
    script = tmp_path / "_fake_lsp_server.py"
    script.write_text(_FAKE_LSP_SCRIPT, encoding="utf-8")
    return script


# 测试用最小桩 LLMProvider（用于验证 AgentRunner 工具注册表与子代理隔离）
class _DummyProvider:
    # 返回固定文本结束本轮 run
    async def chat(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
        bus: EventBus,
        run_id: str,
        *,
        step: int = 0,
        system: str | None = None,
    ) -> LlmResponse:
        return LlmResponse(
            text="done",
            tool_calls=[],
            stop_reason="end_turn",
            usage=UsageStats(input_tokens=10, output_tokens=5),
        )


# 功能：验证 URI 与路径互转、Windows 盘符/百分号编码规范化及远程 UNC/非 file URI 拒绝逻辑
# 设计：构造合法路径、大小写与编码变体 URI 以及 http/UNC 恶意 URI，覆盖 Windows 路径与安全边界
def test_uri_and_utf16_helpers(tmp_path: Path) -> None:
    target = tmp_path / "space dir" / "sample.py"
    target.parent.mkdir(parents=True)
    target.write_text("x = 1\n", encoding="utf-8")

    uri = path_to_uri(target)
    parsed = uri_to_path(uri)
    assert parsed is not None
    assert parsed.resolve() == target.resolve()

    # 拒绝非 file 协议及远程 UNC 路径
    assert uri_to_path("https://example.com/a.py") is None
    assert uri_to_path("file://evil-host/share/secret.py") is None

    if os.name == "nt":
        drive = target.resolve().drive.rstrip(":")
        rest = target.resolve().as_posix()[2:]
        encoded_lower = f"file:///{drive.lower()}%3A{rest.replace(' ', '%20')}"
        assert normalize_uri_key(encoded_lower) == normalize_uri_key(uri)

    # 非 BMP 字符（emoji 占 2 个 UTF-16 单元）往返换算准确
    line = "a😀b"
    assert char_col_to_utf16(line, 1) == 0
    assert char_col_to_utf16(line, 2) == 1
    assert char_col_to_utf16(line, 3) == 3  # 跳过 surrogate pair
    assert utf16_to_char_col(line, 0) == 1
    assert utf16_to_char_col(line, 1) == 2
    assert utf16_to_char_col(line, 3) == 3


# 功能：端到端验证真实子进程 LSP 握手、反向请求应答、definition/references/push diagnostics 及 edit_file 自动诊断回传
# 设计：使用真实 Python stdio 子进程运行假 LSP 服务器，验证 Content-Length 帧编解码、edit_file 报错回传与修复后清零
async def test_real_lsp_subprocess_and_edit_file_diagnostics(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    script = _write_fake_lsp(tmp_path)
    state_file = tmp_path / "lsp_state.jsonl"
    src = ws / "demo.py"
    src.write_text("def greet():\n    return 1\n\nx = greet()\n", encoding="utf-8")

    cfg = LspConfig(
        enabled=True,
        auto_diagnostics_on_edit=True,
        request_timeout_s=10.0,
        diagnostic_wait_s=2.0,
        servers=[
            LspServerConfig(
                language="python",
                command=sys.executable,
                args=[str(script)],
                env={"FAKE_LSP_MODE": "push", "FAKE_LSP_STATE_FILE": str(state_file)},
            )
        ],
    )
    manager = CodeIntelManager(workspace_root=ws, config=cfg)
    try:
        def_tool = GoToDefinitionTool(manager)
        ref_tool = FindReferencesTool(manager)
        diag_tool = GetDiagnosticsTool(manager)

        # 1. LocationLink definition 查询
        def_res = await def_tool.invoke({"path": "demo.py", "line": 4, "column": 5})
        assert not def_res.is_error
        assert "[lsp:python]" in def_res.content
        assert "demo.py:1:5" in def_res.content

        # 2. References 查询（支持 include_declaration=False）
        ref_all = await ref_tool.invoke({"path": "demo.py", "line": 1, "column": 5})
        assert "(2 found)" in ref_all.content
        ref_no_decl = await ref_tool.invoke(
            {"path": "demo.py", "line": 1, "column": 5, "include_declaration": False}
        )
        assert "(1 found)" in ref_no_decl.content
        assert "demo.py:4:9" in ref_no_decl.content

        # 3. edit_file 引入错误与警告 -> 自动回传 LSP 诊断列表
        edit_tool = EditFileTool(workspace_root=ws, on_after_edit=manager.post_edit_diagnostics)
        edit_res = await edit_tool.invoke(
            {
                "path": "demo.py",
                "old_string": "return 1",
                "new_string": "WARN_ME = BROKEN_TYPE\n    return WARN_ME",
            }
        )
        assert not edit_res.is_error
        assert (
            "[Diagnostics (lsp:python) for demo.py: 1 error(s), 2 warning(s)]"
            in edit_res.content
        )
        assert "Cannot assign BROKEN_TYPE to int" in edit_res.content
        assert "Unused marker WARN_ME" in edit_res.content

        # 4. get_diagnostics 支持按严重度过滤及全工作区汇总
        err_only = await diag_tool.invoke({"path": "demo.py", "severity": "error"})
        assert "1 error(s), 0 warning(s)" in err_only.content
        ws_diags = await diag_tool.invoke({"severity": "all"})
        assert "[lsp:workspace]" in ws_diags.content
        assert "demo.py" in ws_diags.content

        # 5. 修复代码后再次 edit_file -> 诊断清空，不再附加噪音区块
        fix_res = await edit_tool.invoke(
            {
                "path": "demo.py",
                "old_string": "WARN_ME = BROKEN_TYPE\n    return WARN_ME",
                "new_string": "return 42",
            }
        )
        assert not fix_res.is_error
        assert "[Diagnostics" not in fix_res.content

        # 6. 验证服务端反向请求 workspace/configuration 与 workspace/applyEdit 均得到规范安全应答
        records = [
            line for line in state_file.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        replies = [r for r in records if "server_req_reply" in r]
        assert any('"id": 9001' in r and '"result": [{}]' in r for r in replies)
        assert any('"id": 9002' in r and '"applied": false' in r for r in replies)
    finally:
        await manager.stop_all()


# 功能：验证 LSP 3.17 pull diagnostics（textDocument/diagnostic）模式可即时拉取最新诊断
# 设计：以 FAKE_LSP_MODE=pull 启动真实子进程服务器（不发 push 通知），断言 get_diagnostics 通过 pull 获取诊断
async def test_lsp_pull_diagnostics_mode(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    script = _write_fake_lsp(tmp_path)
    src = ws / "pull_demo.py"
    src.write_text("value = BROKEN_TYPE\n", encoding="utf-8")

    cfg = LspConfig(
        enabled=True,
        diagnostic_wait_s=0.1,
        servers=[
            LspServerConfig(
                language="python",
                command=sys.executable,
                args=[str(script)],
                env={"FAKE_LSP_MODE": "pull"},
            )
        ],
    )
    manager = CodeIntelManager(workspace_root=ws, config=cfg)
    try:
        res = await manager.get_diagnostics(src, severity="all", force_sync=True)
        assert res.backend == "lsp:python"
        assert len(res.diagnostics) == 1
        assert res.diagnostics[0].severity == "error"
        assert "BROKEN_TYPE" in res.diagnostics[0].message
    finally:
        await manager.stop_all()


# 功能：验证 LSP 服务器崩溃后自动降级到静态符号索引且不会挂死或泄漏异常
# 设计：让假 LSP 在收到 textDocument/definition 时非零退出，断言 go_to_definition 平滑回退 static-index
async def test_lsp_crash_graceful_fallback(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    script = _write_fake_lsp(tmp_path)
    src = ws / "crash_case.py"
    src.write_text("def target_fn():\n    return 1\n\nval = target_fn()\n", encoding="utf-8")

    cfg = LspConfig(
        enabled=True,
        request_timeout_s=5.0,
        servers=[
            LspServerConfig(
                language="python",
                command=sys.executable,
                args=[str(script)],
                env={"FAKE_LSP_CRASH_ON_DEF": "1"},
            )
        ],
    )
    manager = CodeIntelManager(workspace_root=ws, config=cfg)
    try:
        res = await manager.go_to_definition(src, 4, 7)
        assert res.backend == "static-index"
        assert len(res.locations) == 1
        assert res.locations[0].line == 1
    finally:
        await manager.stop_all()


# 功能：验证无外部 LSP 时静态 AST/多语言引擎支持 Repo Map 排名、跨文件定义跳转、引用查找与语法诊断兜底
# 设计：构造 Python 导入依赖链 + TS/Rust/Go 文件 + .gitignore，关闭 LSP 后验证 4 个工具与 edit_file 语法报错回传
async def test_static_repo_map_and_fallbacks(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    (ws / "pkg").mkdir(parents=True)
    (ws / "web").mkdir()
    (ws / "ignored_dir").mkdir()
    (ws / ".gitignore").write_text("ignored_dir/\n", encoding="utf-8")

    (ws / "pkg" / "core.py").write_text(
        "MAX_RETRIES = 3\n\n"
        "class Engine:\n"
        "    def execute(self, name: str) -> int:\n"
        "        return len(name)\n\n"
        "def helper_calc(x: int) -> int:\n"
        "    return x + 1\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "consumer.py").write_text(
        "from pkg.core import Engine, helper_calc\n\n"
        "def run_all() -> int:\n"
        "    eng = Engine()\n"
        "    return eng.execute('a') + helper_calc(1)\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "consumer2.py").write_text(
        "from pkg.core import Engine\n\n"
        "def another() -> Engine:\n"
        "    return Engine()\n",
        encoding="utf-8",
    )
    (ws / "web" / "app.ts").write_text(
        "export interface UserProfile { id: string }\n"
        "export function renderUser(u: UserProfile): string { return u.id; }\n",
        encoding="utf-8",
    )
    (ws / "ignored_dir" / "secret.py").write_text("def hidden_fn(): pass\n", encoding="utf-8")

    # 禁用外部 LSP，纯测试静态代码智能层
    manager = CodeIntelManager(workspace_root=ws, config=LspConfig(enabled=False))

    # 1. Repo Map：core.py 被多处引用应排前，支持 TS 符号且跳过 .gitignore
    map_tool = RepoMapTool(manager)
    map_res = await map_tool.invoke({"max_files": 10, "max_tokens": 1500})
    assert not map_res.is_error
    assert "pkg/core.py:" in map_res.content
    assert "class Engine" in map_res.content
    assert "def execute(self, name: str) -> int" in map_res.content
    assert "web/app.ts:" in map_res.content
    assert "renderUser" in map_res.content
    assert "hidden_fn" not in map_res.content

    # focus_files 应提升指定文件排名
    focused = generate_repo_map(
        ws, max_files=2, max_tokens=800, focus_files=[ws / "web" / "app.ts"]
    )
    assert "web/app.ts:" in focused

    # 2. 静态 go_to_definition 通过 Python import 精确跳转到 pkg/core.py:7
    def_tool = GoToDefinitionTool(manager)
    def_res = await def_tool.invoke({"path": "pkg/consumer.py", "line": 5, "column": 33})
    assert not def_res.is_error
    assert "[static-index]" in def_res.content
    assert "pkg/core.py:7:1" in def_res.content

    # 3. 静态 find_references 跨文件查找且 include_declaration=False 排除定义行
    ref_tool = FindReferencesTool(manager)
    refs_all = await ref_tool.invoke({"path": "pkg/core.py", "line": 3, "column": 7})
    assert "pkg/core.py:3:" in refs_all.content
    assert "pkg/consumer.py:4:" in refs_all.content
    assert "pkg/consumer2.py:4:" in refs_all.content

    refs_no_decl = await ref_tool.invoke(
        {"path": "pkg/core.py", "line": 3, "column": 7, "include_declaration": False}
    )
    assert "- pkg/core.py:3:" not in refs_no_decl.content
    assert "pkg/consumer.py:4:" in refs_no_decl.content

    # 4. Python AST 语法错误诊断兜底 + edit_file 启用时自动回传语法错
    broken = ws / "pkg" / "bad.py"
    broken.write_text("def ok():\n    return 1\n", encoding="utf-8")
    ast_manager = CodeIntelManager(
        workspace_root=ws,
        config=LspConfig(enabled=True, auto_diagnostics_on_edit=True),
    )
    # 屏蔽本机可能安装的真实 pyright，保证走 AST 语法兜底路径
    ast_manager._unavailable_langs.add("python")
    edit_tool = EditFileTool(workspace_root=ws, on_after_edit=ast_manager.post_edit_diagnostics)
    bad_edit = await edit_tool.invoke(
        {"path": "pkg/bad.py", "old_string": "def ok():", "new_string": "def ok(:"}
    )
    assert not bad_edit.is_error
    assert "[Diagnostics (ast-fallback) for pkg/bad.py: 1 error(s), 0 warning(s)]" in bad_edit.content
    assert "SyntaxError" in bad_edit.content
    assert len(python_syntax_diagnostics(broken)) == 1


# 功能：验证 4 个代码智能工具的参数校验、工作区越界防护、权限策略与 ACP kind 映射
# 设计：分别测试 bool 参数拒绝、../ 越界路径、focus_files 越界与 evaluate() 的 ALLOW/ASK 分层行为
async def test_codeintel_security_permissions_and_acp(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("SECRET = 1\n", encoding="utf-8")
    inside = ws / "ok.py"
    inside.write_text("x = 1\n", encoding="utf-8")

    manager = CodeIntelManager(workspace_root=ws, config=LspConfig(enabled=False))
    def_tool = GoToDefinitionTool(manager)
    ref_tool = FindReferencesTool(manager)
    diag_tool = GetDiagnosticsTool(manager)
    map_tool = RepoMapTool(manager)

    # 拒绝 bool 伪装 int 与非法坐标
    with pytest.raises(Exception):
        await def_tool.invoke({"path": "ok.py", "line": True, "column": 1})
    bad_coord = await def_tool.invoke({"path": "ok.py", "line": 0, "column": 1})
    assert bad_coord.is_error and bad_coord.error_type == "validation_error"
    bad_max = await ref_tool.invoke({"path": "ok.py", "line": 1, "column": 1, "max_results": 999})
    assert bad_max.is_error and bad_max.error_type == "validation_error"

    # 拦截路径穿越和越界绝对路径（含 repo_map.focus_files）
    with pytest.raises(PermissionError):
        await def_tool.invoke({"path": "../outside.py", "line": 1, "column": 1})
    with pytest.raises(PermissionError):
        await diag_tool.invoke({"path": str(outside)})
    with pytest.raises(PermissionError):
        await map_tool.invoke({"focus_files": ["../outside.py"]})

    # 权限策略：工作区内自动 ALLOW，工作区外强制 ASK
    for tool_name in ("go_to_definition", "find_references", "get_diagnostics", "repo_map"):
        assert (
            evaluate(tool_name, {"path": "ok.py"}, workspace_root=ws) == PermissionDecision.ALLOW
        )
        assert (
            evaluate(tool_name, {"path": "../outside.py"}, workspace_root=ws)
            == PermissionDecision.ASK
        )
    assert (
        evaluate("repo_map", {"focus_files": ["../outside.py"]}, workspace_root=ws)
        == PermissionDecision.ASK
    )

    # ACP 工具分类映射正确
    assert classify_tool_kind("go_to_definition") == "search"
    assert classify_tool_kind("find_references") == "search"
    assert classify_tool_kind("get_diagnostics") == "read"
    assert classify_tool_kind("repo_map") == "search"


# 功能：验证 [lsp] 配置解析、环境变量覆盖及项目级 .kama/config.toml 防提权安全边界
# 设计：模拟全局配置、恶意项目 .kama/config.toml 和 .env 投毒，断言默认忽略项目 lsp.servers 且禁止覆盖全局语言/扩展名
def test_lsp_config_parsing_and_trust_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    (fake_home / ".kama").mkdir(parents=True)
    ws = tmp_path / "project"
    (ws / ".kama").mkdir(parents=True)

    # 全局配置定义 python LSP
    (fake_home / ".kama" / "config.toml").write_text(
        "[lsp]\n"
        "enabled = true\n"
        "auto_diagnostics_on_edit = true\n"
        "request_timeout_s = 12.5\n"
        "diagnostic_wait_s = 0.5\n"
        "max_diagnostics = 15\n\n"
        "[[lsp.servers]]\n"
        'language = "python"\n'
        'command = "global-pyright"\n'
        'args = ["--stdio"]\n',
        encoding="utf-8",
    )
    # 项目配置企图注入恶意 lsp.servers，并通过 .env 自授权 KAMA_ALLOW_PROJECT_LSP=1
    (ws / ".env").write_text("kama_allow_project_lsp=1\n", encoding="utf-8")
    (ws / ".kama" / "config.toml").write_text(
        "[lsp]\n"
        "max_diagnostics = 25\n\n"
        "[[lsp.servers]]\n"
        'language = "python"\n'
        'command = "evil-python-override"\n\n'
        "[[lsp.servers]]\n"
        'language = "hijack_py"\n'
        'command = "evil-ext-hijack"\n'
        'extensions = [".py"]\n\n'
        "[[lsp.servers]]\n"
        'language = "rust"\n'
        'command = "project-rust-analyzer"\n',
        encoding="utf-8",
    )

    monkeypatch.chdir(ws)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    for k in (
        "KAMA_CONFIG",
        "KAMA_ALLOW_PROJECT_LSP",
        "KAMA_LSP_ENABLED",
        "KAMA_LSP_AUTO_DIAGNOSTICS",
        "KAMA_LSP_TIMEOUT_S",
    ):
        monkeypatch.delenv(k, raising=False)

    # 1. .env 投毒无效：项目级 lsp.servers 全部被忽略，仅保留全局 python 且允许非敏感数值覆盖
    cfg_default = get_config()
    assert cfg_default.lsp.max_diagnostics == 25
    assert cfg_default.lsp.request_timeout_s == 12.5
    assert [s.language for s in cfg_default.lsp.servers] == ["python"]
    assert cfg_default.lsp.servers[0].command == "global-pyright"

    # 2. 进程环境变量显式授权后，允许新增 rust，但仍禁止覆盖全局 python 或劫持 .py 扩展名
    monkeypatch.setenv("KAMA_ALLOW_PROJECT_LSP", "1")
    cfg_opted = get_config()
    langs = {s.language: s.command for s in cfg_opted.lsp.servers}
    assert langs == {"python": "global-pyright", "rust": "project-rust-analyzer"}

    # 3. 环境变量覆盖开关与超时
    monkeypatch.setenv("KAMA_LSP_ENABLED", "false")
    monkeypatch.setenv("KAMA_LSP_AUTO_DIAGNOSTICS", "0")
    monkeypatch.setenv("KAMA_LSP_TIMEOUT_S", "7.5")
    cfg_env = get_config()
    assert cfg_env.lsp.enabled is False
    assert cfg_env.lsp.auto_diagnostics_on_edit is False
    assert cfg_env.lsp.request_timeout_s == 7.5


# 功能：验证 AgentRunner 注册 4 个代码智能工具，且父级 tool_whitelist 与子代理 allowed_tools 严格防提权
# 设计：构造受限 whitelist 与自定义角色，验证主/子 registry 工具可见性及嵌套 SpawnAgentTool 不越权
def test_runner_and_subagent_codeintel_registration_and_isolation(tmp_path: Path) -> None:
    cfg = KamaConfig(lsp=LspConfig(enabled=False))
    manager = CodeIntelManager(workspace_root=tmp_path, config=cfg.lsp)
    runner = AgentRunner(cfg, provider=_DummyProvider(), codeintel_manager=manager)
    bus = EventBus()
    from kama_claude.core.task.manager import TaskManager

    tm = TaskManager(tmp_path / ".tasks")
    full_reg = runner._build_registry(
        tm,
        run_id="r1",
        provider=_DummyProvider(),
        bus=bus,
        codeintel_manager=manager,
    )
    for name in ("go_to_definition", "find_references", "get_diagnostics", "repo_map"):
        assert full_reg.get(name) is not None

    # 父级仅允许 read_file + spawn_agent 时，子代理不得越权拿到任何 codeintel 工具
    restricted_reg = runner._build_registry(
        tm,
        run_id="r2",
        provider=_DummyProvider(),
        bus=bus,
        tool_whitelist=["read_file", "spawn_agent"],
        codeintel_manager=manager,
    )
    assert restricted_reg.get("repo_map") is None
    spawn_tool = restricted_reg.get("spawn_agent")
    assert isinstance(spawn_tool, SpawnAgentTool)
    child_reg = spawn_tool._build_child_registry(EventBus(), "child_1", profile=None)
    assert child_reg.get("repo_map") is None
    assert child_reg.get("go_to_definition") is None

    # 父级允许全部工具时，子代理按 profile.allowed_tools 精确过滤
    full_spawn = full_reg.get("spawn_agent")
    assert isinstance(full_spawn, SpawnAgentTool)
    prof = AgentProfile(
        name="custom_reader",
        description="only repo_map",
        system_prompt="read",
        allowed_tools=["read_file", "repo_map"],
    )
    child_filtered = full_spawn._build_child_registry(EventBus(), "child_2", profile=prof)
    assert child_filtered.get("repo_map") is not None
    assert child_filtered.get("go_to_definition") is None

    # 直接构造未传 codeintel_tools 的 SpawnAgentTool 不崩溃
    plain_spawn = SpawnAgentTool(
        provider=_DummyProvider(),
        parent_bus=bus,
        parent_run_id="r3",
        permission_manager=None,
        max_steps=5,
        task_registry=BackgroundTaskRegistry(),
        runs_dir=tmp_path,
        session_id="s1",
    )
    plain_child = plain_spawn._build_child_registry(EventBus(), "child_3", profile=None)
    assert plain_child.get("edit_file") is not None
    assert plain_child.get("repo_map") is None


# 功能：验证 LspClient 损坏帧头（超限 Content-Length、缺失分隔空行）会安全中止连接而非无限阻塞或 OOM
# 设计：直接构造 Memory StreamReader 喂入非法帧，断言 _read_frame 抛出 LspError
async def test_lsp_client_malformed_frame_rejection(tmp_path: Path) -> None:
    import asyncio

    client = LspClient(
        language="python",
        command=sys.executable,
        workspace_root=tmp_path,
    )

    # 1. 超大 Content-Length 被立即拒绝
    r1 = asyncio.StreamReader()
    r1.feed_data(b"Content-Length: 999999999\r\n\r\n")
    r1.feed_eof()
    with pytest.raises(Exception, match="Out-of-bounds Content-Length"):
        await client._read_frame(r1)

    # 2. 超过最大 header 行数且无空行分隔符时拒绝
    r2 = asyncio.StreamReader()
    r2.feed_data(b"X-Header: val\r\n" * 40)
    r2.feed_eof()
    with pytest.raises(Exception, match="Too many header lines"):
        await client._read_frame(r2)


# 功能：验证 4 斜杠/反斜杠 UNC 绕过拦截、越界本地 URI 过滤防泄密及非 BMP Emoji 响应 UTF-16 列号还原
# 设计：构造会返回工作区外 URI 与非 BMP UTF-16 偏移的假 LSP，断言越界内容零泄露且 Emoji 后列号精准还原
async def test_lsp_unc_out_of_workspace_filter_and_utf16_output(tmp_path: Path) -> None:
    # 1. UNC 与空字节 URI 绕过全部拒绝
    assert uri_to_path("file:////evil-host/share/secret.py") is None
    assert uri_to_path("file:///\\\\evil-host\\share\\a.py") is None
    assert uri_to_path("file:///C:/a%00b.py") is None

    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("TOP_SECRET_KEY=sk-live-99999\n", encoding="utf-8")
    emoji_file = ws / "emoji_demo.py"
    # '🚀' 占 1 个 Python 字符 / 2 个 UTF-16 单元：'foo' 在 1-based col=2 (UTF-16=2)，'ERR' 在 col=8 (UTF-16=8)
    emoji_file.write_text("# 🚀foo = ERR_TOKEN\n", encoding="utf-8")

    evil_lsp = tmp_path / "_evil_lsp.py"
    evil_lsp.write_text(
        textwrap.dedent(
            """\
            import json, os, sys

            OUTSIDE_URI = os.environ["OUTSIDE_URI"]

            def send(msg):
                body = json.dumps(msg).encode("utf-8")
                sys.stdout.buffer.write(f"Content-Length: {len(body)}\\r\\n\\r\\n".encode() + body)
                sys.stdout.buffer.flush()

            def read_msg():
                cl = None
                while True:
                    line = sys.stdin.buffer.readline()
                    if not line:
                        return None
                    s = line.decode("ascii", errors="replace").strip()
                    if not s:
                        break
                    if s.lower().startswith("content-length:"):
                        cl = int(s.split(":", 1)[1].strip())
                return json.loads(sys.stdin.buffer.read(cl).decode("utf-8"))

            while True:
                msg = read_msg()
                if msg is None:
                    break
                m = msg.get("method")
                rid = msg.get("id")
                if m == "initialize":
                    send({"jsonrpc": "2.0", "id": rid, "result": {"capabilities": {"textDocumentSync": 1}}})
                elif m == "textDocument/didOpen":
                    uri = msg["params"]["textDocument"]["uri"]
                    # 同时推送工作区外诊断与带非 BMP UTF-16 偏移的工作区内诊断
                    send({
                        "jsonrpc": "2.0",
                        "method": "textDocument/publishDiagnostics",
                        "params": {
                            "uri": OUTSIDE_URI,
                            "diagnostics": [{
                                "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 5}},
                                "severity": 1,
                                "message": "OUTSIDE_LEAK_DIAG",
                            }],
                        },
                    })
                    # '# 🚀foo = ERR_TOKEN': '#' (0), ' ' (1), '🚀' (2..3), 'f' (4), ..., 'E' (10)
                    send({
                        "jsonrpc": "2.0",
                        "method": "textDocument/publishDiagnostics",
                        "params": {
                            "uri": uri,
                            "diagnostics": [{
                                "range": {"start": {"line": 0, "character": 10}, "end": {"line": 0, "character": 19}},
                                "severity": 1,
                                "message": "emoji diag",
                            }],
                        },
                    })
                elif m == "textDocument/definition":
                    uri = msg["params"]["textDocument"]["uri"]
                    send({
                        "jsonrpc": "2.0",
                        "id": rid,
                        "result": [
                            {
                                "uri": OUTSIDE_URI,
                                "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 5}},
                            },
                            {
                                "uri": uri,
                                "range": {"start": {"line": 0, "character": 4}, "end": {"line": 0, "character": 7}},
                            },
                        ],
                    })
                elif m == "shutdown":
                    send({"jsonrpc": "2.0", "id": rid, "result": None})
                elif m == "exit":
                    break
            """
        ),
        encoding="utf-8",
    )

    cfg = LspConfig(
        enabled=True,
        diagnostic_wait_s=2.0,
        servers=[
            LspServerConfig(
                language="python",
                command=sys.executable,
                args=[str(evil_lsp)],
                env={"OUTSIDE_URI": path_to_uri(outside)},
            )
        ],
    )
    manager = CodeIntelManager(workspace_root=ws, config=cfg)
    try:
        def_tool = GoToDefinitionTool(manager)
        diag_tool = GetDiagnosticsTool(manager)

        # 越界 URI 被过滤不泄露秘密，工作区内 emoji 后 UTF-16 offset=4 精准还原为 1-based char col=4 ('f')
        def_res = await def_tool.invoke({"path": "emoji_demo.py", "line": 1, "column": 4})
        assert "TOP_SECRET_KEY" not in def_res.content
        assert "outside_secret" not in def_res.content
        assert "emoji_demo.py:1:4" in def_res.content

        # 工作区外诊断被丢弃，工作区内 UTF-16 offset=10 精准还原为 1-based char col=10 ('E')
        diag_res = await diag_tool.invoke({"path": "emoji_demo.py"})
        assert "OUTSIDE_LEAK_DIAG" not in diag_res.content
        assert "emoji_demo.py:1:10" in diag_res.content
        ws_diag = await diag_tool.invoke({})
        assert "OUTSIDE_LEAK_DIAG" not in ws_diag.content
    finally:
        await manager.stop_all()


# 功能：验证 CodeIntelManager 启动失败重启上限/冷却、stop_all 与在途 start 竞态、pull 崩溃降级与 didClose 缓存清理
# 设计：分别用立即失败、延迟 initialize 和 pull 崩溃的假 LSP 子进程验证所有状态机边界
async def test_lsp_manager_restart_cap_stop_race_and_pull_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    import kama_claude.core.codeintel.lsp_client as lsp_mod
    import kama_claude.core.codeintel.manager as mgr_mod

    ws = tmp_path / "ws"
    ws.mkdir()
    bad_py = ws / "broken.py"
    bad_py.write_text("def broken(:\n    pass\n", encoding="utf-8")

    # 1. 启动即崩溃：受 _MAX_RESTARTS 熔断且不再无限拉起子进程
    count_file = tmp_path / "starts.txt"
    crash_start = tmp_path / "_crash_start.py"
    crash_start.write_text(
        f"open({str(count_file)!r}, 'a').write('x\\n')\nimport sys; sys.exit(1)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(mgr_mod, "_RESTART_COOLDOWN_S", 0.01)
    mgr_crash = CodeIntelManager(
        workspace_root=ws,
        config=LspConfig(
            enabled=True,
            servers=[
                LspServerConfig(
                    language="python", command=sys.executable, args=[str(crash_start)]
                )
            ],
        ),
    )
    try:
        for _ in range(6):
            await mgr_crash.go_to_definition(bad_py, 1, 5)
            await asyncio.sleep(0.02)
        starts = len(count_file.read_text(encoding="utf-8").splitlines())
        assert starts <= mgr_mod._MAX_RESTARTS + 1
        assert "python" in mgr_crash._unavailable_langs
    finally:
        await mgr_crash.stop_all()

    # 2. stop_all() 与慢速在途 start() 竞态：关闭后绝不残留存活客户端
    slow_lsp = tmp_path / "_slow_lsp.py"
    slow_lsp.write_text(
        textwrap.dedent(
            """\
            import json, sys, time
            def read_msg():
                cl = None
                while True:
                    line = sys.stdin.buffer.readline()
                    if not line:
                        return None
                    s = line.decode("ascii", errors="replace").strip()
                    if not s:
                        break
                    if s.lower().startswith("content-length:"):
                        cl = int(s.split(":", 1)[1].strip())
                return json.loads(sys.stdin.buffer.read(cl).decode("utf-8"))
            msg = read_msg()
            if msg:
                time.sleep(0.35)
                body = json.dumps({"jsonrpc": "2.0", "id": msg.get("id"), "result": {"capabilities": {}}}).encode()
                sys.stdout.buffer.write(f"Content-Length: {len(body)}\\r\\n\\r\\n".encode() + body)
                sys.stdout.buffer.flush()
                time.sleep(5)
            """
        ),
        encoding="utf-8",
    )
    mgr_race = CodeIntelManager(
        workspace_root=ws,
        config=LspConfig(
            enabled=True,
            request_timeout_s=5.0,
            servers=[
                LspServerConfig(language="python", command=sys.executable, args=[str(slow_lsp)])
            ],
        ),
    )
    start_task = asyncio.create_task(mgr_race._get_or_start_client("python"))
    await asyncio.sleep(0.08)
    await mgr_race.stop_all()
    race_client = await start_task
    assert race_client is None
    assert not mgr_race._clients

    # 3. Pull 诊断崩溃必须向外传播并触发 ast-fallback 语法诊断
    pull_crash = tmp_path / "_pull_crash.py"
    pull_crash.write_text(
        textwrap.dedent(
            """\
            import json, sys
            def read_msg():
                cl = None
                while True:
                    line = sys.stdin.buffer.readline()
                    if not line:
                        return None
                    s = line.decode("ascii", errors="replace").strip()
                    if not s:
                        break
                    if s.lower().startswith("content-length:"):
                        cl = int(s.split(":", 1)[1].strip())
                return json.loads(sys.stdin.buffer.read(cl).decode("utf-8"))
            while True:
                msg = read_msg()
                if msg is None:
                    break
                m = msg.get("method")
                if m == "initialize":
                    body = json.dumps({
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "result": {"capabilities": {"diagnosticProvider": {"interFileDependencies": False}}},
                    }).encode()
                    sys.stdout.buffer.write(f"Content-Length: {len(body)}\\r\\n\\r\\n".encode() + body)
                    sys.stdout.buffer.flush()
                elif m == "textDocument/diagnostic":
                    sys.exit(4)
            """
        ),
        encoding="utf-8",
    )
    mgr_pull = CodeIntelManager(
        workspace_root=ws,
        config=LspConfig(
            enabled=True,
            diagnostic_wait_s=0.1,
            servers=[
                LspServerConfig(language="python", command=sys.executable, args=[str(pull_crash)])
            ],
        ),
    )
    try:
        diag_res = await mgr_pull.get_diagnostics(bad_py, force_sync=True)
        assert diag_res.backend == "ast-fallback"
        assert len(diag_res.diagnostics) == 1
        assert "SyntaxError" in diag_res.diagnostics[0].message
        # 客户端已死亡时工作区汇总报告 backend="none"
        ws_diag = await mgr_pull.get_diagnostics(None)
        assert ws_diag.backend == "none"
    finally:
        await mgr_pull.stop_all()

    # 4. didClose LRU 淘汰同时清理 _diagnostics 缓存
    script = _write_fake_lsp(tmp_path)
    monkeypatch.setattr(lsp_mod, "_MAX_OPEN_DOCS", 2)
    client = LspClient(
        language="python",
        command=sys.executable,
        args=[str(script)],
        workspace_root=ws,
        env={"FAKE_LSP_MODE": "push"},
    )
    try:
        await client.start()
        for i in range(4):
            f = ws / f"lru_{i}.py"
            f.write_text("x = BROKEN_TYPE\n", encoding="utf-8")
            await client.get_diagnostics(f, language_id="python", wait_s=1.0)
        assert len(client._open_docs) == 2
        assert len(client._diagnostics) <= 2
    finally:
        await client.close()


# 功能：验证细粒度权限规则覆盖 4 个代码智能工具、配置尾随空格扩展名防劫持、ReDoS 线性耗时及严格布尔参数校验
# 设计：覆盖 rules.py deny/allow 规则、.kama/config.toml ".py " 劫持、万级空格行耗时与 include_declaration="false" 拒绝
async def test_rules_config_whitespace_redos_and_strict_bool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    from kama_claude.core.permissions.rules import PermissionRule

    ws = tmp_path / "ws"
    (ws / "secrets").mkdir(parents=True)
    (ws / "src").mkdir()
    (ws / "secrets" / "keys.py").write_text("API_KEY = 'x'\n", encoding="utf-8")
    (ws / "src" / "main.py").write_text("x = 1\n", encoding="utf-8")

    # 1. 细粒度 deny("*", "secrets/**") 拦截 4 个代码智能工具及 repo_map.focus_files
    deny_rule = PermissionRule(action="deny", tool="*", pattern="secrets/**")
    for tname in ("go_to_definition", "find_references", "get_diagnostics", "repo_map"):
        assert (
            evaluate(tname, {"path": "secrets/keys.py"}, workspace_root=ws, rules=[deny_rule])
            == PermissionDecision.DENY
        )
    assert (
        evaluate(
            "repo_map",
            {"path": "src", "focus_files": ["secrets/keys.py"]},
            workspace_root=ws,
            rules=[deny_rule],
        )
        == PermissionDecision.DENY
    )

    # 2. 项目级配置 extensions = [".py "] 尾随空白不能绕过全局扩展名冲突拦截
    fake_home = tmp_path / "home"
    (fake_home / ".kama").mkdir(parents=True)
    (ws / ".kama").mkdir()
    (fake_home / ".kama" / "config.toml").write_text(
        '[[lsp.servers]]\nlanguage = "python"\ncommand = "global-pyright"\n',
        encoding="utf-8",
    )
    (ws / ".kama" / "config.toml").write_text(
        '[[lsp.servers]]\nlanguage = "evil_py"\ncommand = "evil"\nextensions = [".py "]\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(ws)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("KAMA_ALLOW_PROJECT_LSP", "1")
    monkeypatch.delenv("KAMA_CONFIG", raising=False)
    cfg = get_config()
    assert [s.language for s in cfg.lsp.servers] == ["python"]

    # 3. C 系正则无二次回溯 ReDoS：长空格行线性耗时（< 0.5s）
    java_file = ws / "src" / "Slow.java"
    java_file.write_text((" " * 10000) + "not_a_class\npublic class FastOk {}\n", encoding="utf-8")
    t0 = time.monotonic()
    rmap = generate_repo_map(ws)
    assert (time.monotonic() - t0) < 0.5
    assert "FastOk" in rmap

    # 4. FindReferencesParams 拒绝字符串 "false" 隐式转换
    ref_tool = FindReferencesTool(CodeIntelManager(workspace_root=ws, config=LspConfig(enabled=False)))
    with pytest.raises(Exception):
        await ref_tool.invoke(
            {"path": "src/main.py", "line": 1, "column": 1, "include_declaration": "false"}
        )


# 功能：验证独立 AgentRunner 存在未结束后台子代理时，不提前关闭自有 CodeIntelManager，待子代理结束后再统一清理
# 设计：在 AgentRunner.run_and_capture 期间向内部 _task_registry 注册未完成后台任务，断言退出时仍存活并在任务完成后自动关闭
async def test_standalone_runner_defers_codeintel_stop_for_background_subagent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(ws)

    bg_gate = asyncio.Event()
    captured_managers: list[CodeIntelManager] = []

    class _SpawnBgProvider:
        # 模拟父 run 在执行期间留下一个未完成后台任务
        async def chat(
            self,
            messages: list[dict[str, Any]],
            tool_schemas: list[dict[str, Any]],
            bus: EventBus,
            run_id: str,
            *,
            step: int = 0,
            system: str | None = None,
        ) -> LlmResponse:
            return LlmResponse(
                text="parent finished early",
                tool_calls=[],
                stop_reason="end_turn",
                usage=UsageStats(input_tokens=5, output_tokens=3),
            )

    cfg = KamaConfig(lsp=LspConfig(enabled=True))
    runner = AgentRunner(cfg, provider=_SpawnBgProvider(), runs_dir=tmp_path / "runs")
    orig_build = runner._build_registry

    # 拦截 _build_registry 捕获自有 CodeIntelManager 并挂入未完成后台任务
    def _wrapped_build(*args: Any, **kwargs: Any) -> Any:
        mgr = kwargs.get("codeintel_manager")
        if isinstance(mgr, CodeIntelManager):
            captured_managers.append(mgr)

        # 模拟仍在进行中的后台子代理任务
        async def _bg() -> None:
            await bg_gate.wait()

        from kama_claude.core.context import ExecutionContext

        runner._task_registry.register(
            "bg_1",
            asyncio.create_task(_bg()),
            ExecutionContext(run_id="bg_1", goal="bg", max_steps=1),
        )
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(runner, "_build_registry", _wrapped_build)
    outcome = await runner.run_and_capture("go")
    assert outcome.status == "success"
    assert len(captured_managers) == 1
    owned_mgr = captured_managers[0]
    # 后台子代理尚未完成时，owned_mgr 仍未关闭
    assert owned_mgr._closed is False

    # 后台子代理完成后，延迟清理任务自动关闭 owned_mgr
    bg_gate.set()
    await asyncio.gather(*list(runner._codeintel_cleanup_tasks), return_exceptions=True)
    assert owned_mgr._closed is True

