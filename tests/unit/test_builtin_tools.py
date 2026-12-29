from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from kama_claude.core.tools.builtin.bash import BashTool
from kama_claude.core.tools.builtin.list_dir import ListDirTool
from kama_claude.core.tools.builtin.write_file import WriteFileTool

# ── bash ──────────────────────────────────────────────────────────────────────

# 功能：验证成功命令的 stdout 出现在 ToolResult.content 中，is_error 为 False
# 设计：用 echo 命令避免外部依赖，直接比较输出内容，无需 mock
@pytest.mark.asyncio
async def test_bash_success_stdout() -> None:
    result = await BashTool().invoke({"command": "echo hello"})
    assert not result.is_error
    assert "hello" in result.content


# 功能：验证非零退出码时 is_error=True、error_type="command_failed" 且 content 包含退出码标注
# 设计：`exit 2` 是最简单的非零退出；验证 command_failed 防止被误重试
@pytest.mark.asyncio
async def test_bash_nonzero_exit_is_error() -> None:
    result = await BashTool().invoke({"command": "exit 2"})
    assert result.is_error
    assert result.error_type == "command_failed"
    assert "[exit 2]" in result.content


# 功能：验证命令超时后 is_error=True、error_type="timeout" 且及时终止子进程树不阻塞
# 设计：使用跨平台 Python 休眠 5s 搭配 timeout=1s，断言在 3.5s 内返回以捕获 Windows 孤儿子进程占管阻塞
@pytest.mark.asyncio
async def test_bash_timeout() -> None:
    cmd = f'"{sys.executable}" -c "import time; time.sleep(5)"'
    t0 = time.monotonic()
    result = await BashTool().invoke({"command": cmd, "timeout": 1})
    elapsed = time.monotonic() - t0
    assert result.is_error
    assert result.error_type == "timeout"
    assert elapsed < 3.5


# 功能：验证 stderr 被合并到 stdout 输出中
# 设计：只写 stderr 的命令（>&2 echo），输出应该出现在合并后的 content 里
@pytest.mark.asyncio
async def test_bash_stderr_merged() -> None:
    result = await BashTool().invoke({"command": "echo err >&2"})
    assert not result.is_error
    assert "err" in result.content


# ── write_file ────────────────────────────────────────────────────────────────

# 功能：验证 write_file 写入文件后内容可以被读取，返回字节数
# 设计：写入临时工作区目录，断言文件存在且内容一致；用 tmp_path fixture 自动清理
@pytest.mark.asyncio
async def test_write_file_creates_and_returns_size(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    result = await WriteFileTool(workspace_root=tmp_path).invoke(
        {"path": "out.txt", "content": "hello world"}
    )
    assert not result.is_error
    assert "11" in result.content  # "hello world" = 11 bytes
    assert target.read_text() == "hello world"


# 功能：验证 write_file 自动创建不存在的父目录
# 设计：路径包含两层不存在的子目录，确认写入后目录结构被创建
@pytest.mark.asyncio
async def test_write_file_creates_parent_dirs(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "file.txt"
    result = await WriteFileTool(workspace_root=tmp_path).invoke(
        {"path": "a/b/file.txt", "content": "x"}
    )
    assert not result.is_error
    assert target.exists()


# 功能：验证 write_file 拒绝包含 .. 的路径并抛出 PermissionError
# 设计：.. 路径遍历与 read_file 遵循相同规则，用相同的断言模式保持一致性
@pytest.mark.asyncio
async def test_write_file_rejects_traversal() -> None:
    with pytest.raises(PermissionError):
        await WriteFileTool().invoke({"path": "../secret.txt", "content": "x"})


# 功能：验证 write_file 拒绝指向工作区之外的绝对路径并抛出 PermissionError
# 设计：在 sibling 目录构造外部目标路径，确认无法绕过工作区写文件
@pytest.mark.asyncio
async def test_write_file_rejects_outside_workspace_absolute(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    with pytest.raises(PermissionError):
        await WriteFileTool(workspace_root=workspace).invoke(
            {"path": str(outside / "evil.txt"), "content": "boom"}
        )


# ── list_dir ──────────────────────────────────────────────────────────────────

# 功能：验证 list_dir 输出包含目录中的文件名
# 设计：在 tmp_path 工作区创建已知结构，断言文件名出现在 content 中；不约束格式细节
@pytest.mark.asyncio
async def test_list_dir_shows_files(tmp_path: Path) -> None:
    (tmp_path / "foo.py").write_text("x")
    (tmp_path / "bar.md").write_text("y")
    result = await ListDirTool(workspace_root=tmp_path).invoke({"path": "."})
    assert not result.is_error
    assert "foo.py" in result.content
    assert "bar.md" in result.content


# 功能：验证 list_dir 按 max_depth 限制递归深度（depth=1 时不展示孙级目录内容）
# 设计：创建 parent/child/grandchild 三层，depth=1 时 grandchild 不应出现在输出中
@pytest.mark.asyncio
async def test_list_dir_respects_max_depth(tmp_path: Path) -> None:
    child = tmp_path / "child"
    child.mkdir()
    grandchild = child / "grandchild"
    grandchild.mkdir()
    (grandchild / "deep.txt").write_text("x")

    result = await ListDirTool(workspace_root=tmp_path).invoke({"path": ".", "max_depth": 1})
    assert not result.is_error
    assert "child" in result.content
    assert "deep.txt" not in result.content


# 功能：验证对工作区内不存在的路径 list_dir 抛出 FileNotFoundError
# 设计：传入工作区内不存在的相对路径，预期抛出标准异常（invocation.py 捕获后归类为 not_found）
@pytest.mark.asyncio
async def test_list_dir_missing_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        await ListDirTool(workspace_root=tmp_path).invoke({"path": "does_not_exist"})


# 功能：验证 list_dir 拒绝工作区之外的绝对路径并抛出 PermissionError
# 设计：传入工作区外的 sibling 目录路径，确认不能列举工作区外目录
@pytest.mark.asyncio
async def test_list_dir_rejects_outside_workspace_absolute(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    with pytest.raises(PermissionError):
        await ListDirTool(workspace_root=workspace).invoke({"path": str(outside)})


# 功能：验证 list_dir 拒绝包含 .. 的路径
# 设计：与 read_file 和 write_file 保持一致的安全规则
@pytest.mark.asyncio
async def test_list_dir_rejects_traversal() -> None:
    with pytest.raises(PermissionError):
        await ListDirTool().invoke({"path": "../"})


# 功能：验证 list_dir 递归时跳过指向工作区外的目录链接（含非 symlink 的 Windows NTFS Junction）及符号链接环
# 设计：在 workspace 内构造逃逸目录（Windows 下用真实 mklink /J，其余平台或受限时用 monkeypatch 模拟 is_symlink=False 的越界 resolve）并额外验证环路不崩溃
@pytest.mark.asyncio
async def test_list_dir_skips_escaping_junction_and_symlink_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    workspace = tmp_path / "ws"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("do not leak", encoding="utf-8")
    (workspace / "safe.txt").write_text("ok", encoding="utf-8")

    junc = workspace / "junc_escape"
    created_real_junction = False
    if sys.platform == "win32":
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junc), str(outside)],
            capture_output=True,
            check=False,
        )
        created_real_junction = proc.returncode == 0 and junc.exists()

    if not created_real_junction:
        junc.mkdir()
        (junc / "secret.txt").write_text("simulated", encoding="utf-8")
        orig_resolve = Path.resolve

        # 模拟非 symlink 但 resolve 指向工作区外的目录联接，同时模拟 loop_dir 符号链接环
        def _fake_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "junc_escape":
                return orig_resolve(outside, strict=strict)
            if self.name == "loop_dir":
                raise RuntimeError("Symlink loop")
            return orig_resolve(self, strict=strict)

        (workspace / "loop_dir").mkdir()
        monkeypatch.setattr(Path, "resolve", _fake_resolve)
    else:
        loop_dir = workspace / "loop_dir"
        loop_dir.mkdir()
        orig_resolve = Path.resolve

        # 仅对 loop_dir 注入符号链接环 RuntimeError，保持真实 NTFS Junction 路径测试
        def _loop_only(self: Path, strict: bool = False) -> Path:
            if self.name == "loop_dir":
                raise RuntimeError("Symlink loop")
            return orig_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", _loop_only)

    result = await ListDirTool(workspace_root=workspace).invoke({"path": ".", "max_depth": 2})
    assert not result.is_error
    assert "safe.txt" in result.content
    assert "secret.txt" not in result.content
