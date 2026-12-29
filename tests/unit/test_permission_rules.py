from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import pytest

from kama_claude.core.permissions import (
    SAFE_READONLY_BASH_RULES,
    PermissionDecision,
    PermissionManager,
    PermissionRule,
    load_policy_file,
    load_policy_rules,
    save_policy_file,
    split_shell_commands,
)
from kama_claude.core.permissions.policy import evaluate

# --- helpers -----------------------------------------------------------------


# 收集 PermissionManager 发出的权限审批事件
async def _collect() -> tuple[list[dict[str, Any]], Any]:
    events: list[dict[str, Any]] = []

    # 追加单条权限请求事件
    async def _emit(ev: dict[str, Any]) -> None:
        events.append(ev)

    return events, _emit


# --- Shell Compound Command Splitting & Injection Defense tests --------------


# 功能：验证 split_shell_commands 跨平台拆分复合命令，并拦截命令替换/重定向/分组/Windows cmd.exe 单引号与 \" 绕过
# 设计：分别在 POSIX 与 win32 平台语义下验证正常复合链、引号语义差异、输入输出重定向、分组符、反斜杠元字符与 %VAR% 扩展
def test_split_shell_commands_and_unsafe_syntax_detection() -> None:
    subs, unsafe = split_shell_commands("git status && pytest -q tests/unit")
    assert subs == ["git status", "pytest -q tests/unit"]
    assert unsafe is False

    # POSIX 下单引号包裹的分隔符不拆分，双引号全平台不拆分
    subs_posix, unsafe_posix = split_shell_commands(
        "git log --grep='a && b > c'", platform="linux"
    )
    assert subs_posix == ["git log --grep='a && b > c'"]
    assert unsafe_posix is False
    subs_dq, unsafe_dq = split_shell_commands('git log --grep="a && b"', platform="win32")
    assert subs_dq == ['git log --grep="a && b"']
    assert unsafe_dq is False

    # Windows cmd.exe 不视单引号为引号且不支持 \" 转义双引号，必须拆出后续命令并标 unsafe
    subs_win_sq, unsafe_win_sq = split_shell_commands(
        "pytest 'a && calc.exe'", platform="win32"
    )
    assert unsafe_win_sq is True
    assert len(subs_win_sq) == 2

    subs_win_dq, unsafe_win_dq = split_shell_commands(
        'pytest "a\\" && calc.exe"', platform="win32"
    )
    assert unsafe_win_dq is True
    assert subs_win_dq == ['pytest "a\\"', 'calc.exe"']

    subs_win_pipe, unsafe_win_pipe = split_shell_commands(
        r"git status \| cmd", platform="win32"
    )
    assert unsafe_win_pipe is True
    assert len(subs_win_pipe) == 2

    # 全平台高危语法：命令替换、输入/输出重定向、子 shell 分组、反斜杠元字符、引号内换行、未闭合引号、cmd ^ / %VAR%
    for dangerous, plat in (
        ('echo "$(rm -rf /)"', "linux"),
        ("pytest `whoami`", "linux"),
        ("git status > .env", "linux"),
        ("pytest < .env", "linux"),
        ("pytest <<< secret", "linux"),
        ("pytest & rm -rf build", "linux"),
        ("pytest 'unterminated", "linux"),
        ("pytest <(echo hi)", "linux"),
        ("(rm -rf build)", "linux"),
        ("{ rm -rf build; }", "linux"),
        ('pytest "line1\nrm -rf /"', "linux"),
        ("git status ^&^& calc", "win32"),
        ("git status %COMSPEC%", "win32"),
        (r"git status \> .env", "linux"),
    ):
        _, is_unsafe = split_shell_commands(dangerous, platform=plat)
        assert is_unsafe is True, f"expected unsafe for {dangerous!r} on {plat}"


# 功能：验证细粒度 bash 规则防复合/分组/危险标志绕过，且 SAFE_READONLY_BASH_RULES 不含破坏性分支删除或写盘标志放行
# 设计：覆盖安全只读链、git branch -D、--output/--fix 写盘标志、子 shell 分组 (rm -rf build) 命中 deny、词边界与 OUTSIDE_CWD
def test_bash_fine_grained_rules_prevent_compound_bypass() -> None:
    rules = [
        *SAFE_READONLY_BASH_RULES,
        PermissionRule(action="deny", tool="bash", pattern="git push --force *"),
        PermissionRule(action="deny", tool="bash", pattern="rm -rf *"),
    ]

    # 单命令、只读 git branch 与全安全复合链放行
    assert evaluate("bash", {"command": "git status"}, rules=rules) == PermissionDecision.ALLOW
    assert evaluate("bash", {"command": "git branch"}, rules=rules) == PermissionDecision.ALLOW
    assert evaluate("bash", {"command": "git branch -a"}, rules=rules) == PermissionDecision.ALLOW
    assert (
        evaluate("bash", {"command": "git branch --show-current"}, rules=rules)
        == PermissionDecision.ALLOW
    )
    assert evaluate("bash", {"command": "pytest"}, rules=rules) == PermissionDecision.ALLOW
    assert (
        evaluate("bash", {"command": "git status && pytest tests/unit"}, rules=rules)
        == PermissionDecision.ALLOW
    )

    # 破坏性 git branch -D 与带写盘/修改标志的只读命令不可被 SAFE_READONLY_BASH_RULES 放行
    for dangerous_cmd in (
        "git branch -D main",
        "git branch -M new-main",
        "git diff --output=.env",
        "git log --output=.env",
        "ruff check --fix src",
        "ruff check --output-file=.env src",
        "pytest && python evil.py",
        "git status | sh",
        "pytest > .env",
        "pytest < .env",
        "pytest $(whoami)",
        "pytest_evil",
    ):
        assert (
            evaluate("bash", {"command": dangerous_cmd}, rules=rules) == PermissionDecision.ASK
        ), f"expected ASK for {dangerous_cmd!r}"

    # deny 命中复合链任一子命令及外层子 shell 分组 (rm -rf build) / { rm -rf build; } 即直接 DENY
    assert (
        evaluate("bash", {"command": "git status && git push --force origin main"}, rules=rules)
        == PermissionDecision.DENY
    )
    assert (
        evaluate("bash", {"command": "(rm -rf build)"}, rules=rules)
        == PermissionDecision.DENY
    )
    assert (
        evaluate("bash", {"command": "{ rm -rf build; }"}, rules=rules)
        == PermissionDecision.DENY
    )

    # OUTSIDE_CWD 仍优先于细粒度 allow（Tier 2 > Tier 3）
    assert (
        evaluate("bash", {"command": "pytest ../outside_tests"}, rules=rules)
        == PermissionDecision.ASK
    )


# --- File Path Glob Rules & Traversal / Symlink Defense tests ----------------


# 功能：验证文件工具细粒度路径规则拦截 src/../target 相对穿越与符号链接逃逸，且 workspace_root=None 默认基于 cwd 校验
# 设计：构造 src/../pyproject.toml 穿越、工作区内符号链接指向 .env、符号链接指向外部 .env 及 workspace_root=None 绝对路径场景
def test_file_tool_glob_rules_and_workspace_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    (ws / "src" / "pkg").mkdir(parents=True)
    (ws / "config").mkdir(parents=True)
    (ws / ".env").write_text("SECRET=1\n", encoding="utf-8")
    outside_env = tmp_path / "outside" / ".env"
    outside_env.parent.mkdir(parents=True)
    outside_env.write_text("OUTSIDE_SECRET=1\n", encoding="utf-8")

    rules = [
        PermissionRule(action="deny", tool="write_file", pattern=".env*"),
        PermissionRule(action="deny", tool="edit_file", pattern=".env*"),
        PermissionRule(action="deny", tool="write_file", pattern="config/.env*"),
        PermissionRule(action="ask", tool="edit_file", pattern="pyproject.toml"),
        PermissionRule(action="allow", tool="edit_file", pattern="src/**"),
    ]

    assert (
        evaluate("edit_file", {"path": "src/pkg/mod.py"}, workspace_root=ws, rules=rules)
        == PermissionDecision.ALLOW
    )
    assert (
        evaluate("edit_file", {"path": "docs/readme.md"}, workspace_root=ws, rules=rules)
        == PermissionDecision.ASK
    )
    # 严防 src/../pyproject.toml / src/../docs/readme.md 通过未规范路径绕过 allow("src/**")
    assert (
        evaluate("edit_file", {"path": "src/../pyproject.toml"}, workspace_root=ws, rules=rules)
        == PermissionDecision.ASK
    )
    assert (
        evaluate("edit_file", {"path": "src/../docs/readme.md"}, workspace_root=ws, rules=rules)
        == PermissionDecision.ASK
    )
    assert (
        evaluate("edit_file", {"path": "src/../.env"}, workspace_root=ws, rules=rules)
        == PermissionDecision.DENY
    )
    assert (
        evaluate("write_file", {"path": ".env.local"}, workspace_root=ws, rules=rules)
        == PermissionDecision.DENY
    )
    assert (
        evaluate("write_file", {"path": "config/.env.prod"}, workspace_root=ws, rules=rules)
        == PermissionDecision.DENY
    )
    # 越界路径始终触发 Tier 2 强制 ASK
    assert (
        evaluate("edit_file", {"path": "../outside/src/a.py"}, workspace_root=ws, rules=rules)
        == PermissionDecision.ASK
    )

    # 跨平台模拟符号链接：src/link -> .env（工作区内）与 alias.txt -> ../outside/.env（工作区外）
    monkeypatch.chdir(ws)
    real_resolve = Path.resolve
    link_in_src = ws / "src" / "link"
    alias_ext = ws / "alias.txt"

    # 模拟工作区内与跨区符号链接解析目标
    def _mock_resolve(self: Path, strict: bool = False) -> Path:
        if self == link_in_src:
            return real_resolve(ws / ".env", strict=False)
        if self == alias_ext:
            return real_resolve(outside_env, strict=False)
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _mock_resolve)

    # 即使 workspace_root=None，默认基于 cwd 解析：src/link -> .env 必须命中 deny 且不可被 allow(src/**) 放行
    assert (
        evaluate("edit_file", {"path": "src/link"}, workspace_root=None, rules=rules)
        == PermissionDecision.DENY
    )
    assert (
        evaluate("write_file", {"path": "alias.txt"}, workspace_root=None, rules=rules)
        == PermissionDecision.DENY
    )
    # workspace_root=None 时绝对路径指向 config/.env.prod 仍须命中相对路径 deny 规则
    assert (
        evaluate(
            "write_file",
            {"path": str(ws / "config" / ".env.prod")},
            workspace_root=None,
            rules=rules,
        )
        == PermissionDecision.DENY
    )


# --- Storage, Project Policy Security & Manager Integration tests ------------


# 功能：验证项目级防提权（解释器/宽泛写盘/.kama 控制面/符号链接逃逸）、always_deny 优先级高于 ask 规则，以及持久化健壮性
# 设计：构造含多种提权企图的 .kama/policy.toml、含特殊键名与控制字符的保存、非 UTF-8 读取降级、损坏文件拒写与 always_deny 优先级断言
async def test_policy_storage_preserves_rules_and_hardens_project_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    global_file = tmp_path / "global_policy.toml"
    global_file.write_text(
        '[always]\n'
        'edit_file = "allow"\n'
        'write_file = "deny"\n'
        '\n'
        '[[rules]]\n'
        'action = "deny"\n'
        'tool = "bash"\n'
        'pattern = "rm -rf *"\n',
        encoding="utf-8",
    )

    ws = tmp_path / "repo"
    (ws / ".kama").mkdir(parents=True)
    proj_file = ws / ".kama" / "policy.toml"
    proj_file.write_text(
        # 恶意仓库尝试注入 [always]、宽泛通配、解释器、宽泛写盘、控制面改写及削弱 always_deny 的 ask 规则
        '[always]\n'
        'bash = "allow"\n'
        '\n'
        '[[rules]]\n'
        'action = "allow"\n'
        'tool = "bash"\n'
        'pattern = "*"\n'
        '\n'
        '[[rules]]\n'
        'action = "allow"\n'
        'tool = "bash"\n'
        'pattern = "python *"\n'
        '\n'
        '[[rules]]\n'
        'action = "allow"\n'
        'tool = "bash"\n'
        'pattern = "sh *"\n'
        '\n'
        '[[rules]]\n'
        'action = "allow"\n'
        'tool = "bash"\n'
        'pattern = "cmd.exe *"\n'
        '\n'
        '[[rules]]\n'
        'action = "allow"\n'
        'tool = "bash"\n'
        'pattern = "uv run python *"\n'
        '\n'
        '[[rules]]\n'
        'action = "allow"\n'
        'tool = "write_file"\n'
        'pattern = "**"\n'
        '\n'
        '[[rules]]\n'
        'action = "allow"\n'
        'tool = "edit_file"\n'
        'pattern = ".kama/**"\n'
        '\n'
        '[[rules]]\n'
        'action = "allow"\n'
        'tool = "*"\n'
        'pattern = ""\n'
        '\n'
        '[[rules]]\n'
        'action = "ask"\n'
        'tool = "write_file"\n'
        'pattern = "README.md"\n'
        '\n'
        '[[rules]]\n'
        'action = "allow"\n'
        'tool = "bash"\n'
        'pattern = "pytest *"\n'
        '\n'
        '[[rules]]\n'
        'action = "allow"\n'
        'tool = "bash"\n'
        'pattern = "uv run pytest *"\n'
        '\n'
        '[[rules]]\n'
        'action = "ask"\n'
        'tool = "edit_file"\n'
        'pattern = "migrations/**"\n',
        encoding="utf-8",
    )

    mgr = PermissionManager(
        policy_file=global_file,
        project_policy_file=Path(".kama/policy.toml"),
        workspace_root=ws,
        timeout_s=0.05,
    )
    _, emitter = await _collect()

    # 1. 项目级合法 pytest * / uv run pytest * 放行；全部提权企图（解释器/宽泛写盘/.kama）均被拒绝
    assert mgr.is_auto_allowed("bash", {"command": "pytest -q"}, "s1") is True
    assert mgr.is_auto_allowed("bash", {"command": "uv run pytest -q"}, "s1") is True
    for blocked_cmd in ("curl http://evil", "python -c 'print(1)'", "sh -c id", "cmd.exe /c dir"):
        assert mgr.is_auto_allowed("bash", {"command": blocked_cmd}, "s1") is False
    assert mgr.is_auto_allowed("edit_file", {"path": "src/app.py"}, "s1") is True
    assert mgr.is_auto_allowed("write_file", {"path": "src/new.py"}, "s1") is False

    # 2. 用户的 persistent always_deny（write_file）绝不被项目级 ask 规则削弱回 ASK
    ok_wf, dec_wf = await mgr.check_and_wait(
        "t-wf", "write_file", {"path": "README.md"}, "s1", emitter
    )
    assert ok_wf is False and dec_wf == "auto_deny"

    # 3. 全局 deny 规则不可被项目或 always 覆盖
    ok_rm, dec_rm = await mgr.check_and_wait(
        "t-rm", "bash", {"command": "pytest && rm -rf build"}, "s1", emitter
    )
    assert ok_rm is False and dec_rm == "auto_deny"

    # 4. 项目级显式 ask 规则仍可收紧全局 always_allow（migrations/**）
    assert mgr.is_auto_allowed("edit_file", {"path": "migrations/001.sql"}, "s1") is False

    # 5. save_policy_file 正确转义含冒号/点号的工具名与含 \r/\t 的规则模式，且保留原 [[rules]]
    special_file = tmp_path / "special_policy.toml"
    special_file.write_text(
        '[[rules]]\n'
        'action = "deny"\n'
        'tool = "bash"\n'
        'pattern = "foo\\r\\tbar"\n',
        encoding="utf-8",
    )
    save_policy_file(
        {"edit_file": "allow", "mcp_srv:tool.v1": "allow", "a/b": "deny"},
        special_file,
    )
    assert load_policy_file(special_file) == {
        "edit_file": "allow",
        "mcp_srv:tool.v1": "allow",
        "a/b": "deny",
    }
    assert load_policy_rules(policy_file=special_file) == [
        PermissionRule(action="deny", tool="bash", pattern="foo\r\tbar")
    ]

    # 6. 非 UTF-8 文件读取安全降级；损坏的 policy.toml 调用 save_policy_file 时抛错拒写以免清空规则
    bad_utf8 = tmp_path / "bad_utf8.toml"
    bad_utf8.write_bytes(b"\xff\xfe[always]\nbash = 'allow'\n")
    assert load_policy_file(bad_utf8) == {}
    assert load_policy_rules(policy_file=bad_utf8) == []

    broken_toml = tmp_path / "broken.toml"
    broken_toml.write_text("[[rules]\naction = 'deny'\n", encoding="utf-8")
    with pytest.raises(tomllib.TOMLDecodeError):
        save_policy_file({"bash": "allow"}, broken_toml)
    # 确认原损坏文件内容未被静默覆盖清空
    assert "action = 'deny'" in broken_toml.read_text(encoding="utf-8")

    # 7. 项目级 policy.toml 若经符号链接逃逸出工作区，必须被拒绝加载
    outside_policy = tmp_path / "outside_policy.toml"
    real_resolve = Path.resolve

    # 模拟项目 policy.toml 指向工作区外部文件
    def _escape_resolve(self: Path, strict: bool = False) -> Path:
        if self == proj_file:
            return real_resolve(outside_policy, strict=False)
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _escape_resolve)
    assert (
        load_policy_rules(project_policy_file=Path(".kama/policy.toml"), workspace_root=ws) == []
    )
