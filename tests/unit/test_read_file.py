from __future__ import annotations

from pathlib import Path

import pytest

from kama_claude.core.tools.builtin.read_file import ReadFileTool


# 功能：验证读取存在的文件时返回完整内容且 is_error 为 False
# 设计：写临时文件后在对应 workspace_root 内读取，断言 content 和 is_error，覆盖正常路径（happy path）
async def test_read_existing_file(tmp_path: Path) -> None:
    f = tmp_path / "hello.txt"
    f.write_text("hello world", encoding="utf-8")
    result = await ReadFileTool(workspace_root=tmp_path).invoke({"path": "hello.txt"})
    assert not result.is_error
    assert result.content == "hello world"


# 功能：验证文件不存在时抛出 FileNotFoundError 而非返回错误 ToolResult
# 设计：传入工作区内不存在的路径，确认 ReadFileTool 不吞掉异常，让调用方（invoke_tool）负责错误分类和事件发布
async def test_file_not_found_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        await ReadFileTool(workspace_root=tmp_path).invoke({"path": "missing.txt"})


# 功能：验证包含 `..` 的路径被拒绝并抛出 PermissionError
# 设计：传入 `"../secret.txt"` 这种最典型的目录遍历形式，确认安全边界第一道防线有效
async def test_path_traversal_dotdot_raises() -> None:
    with pytest.raises(PermissionError):
        await ReadFileTool().invoke({"path": "../secret.txt"})


# 功能：验证多级路径中嵌入的 `..` 经过路径规范化后也被正确检测
# 设计：使用 `"subdir/../../etc/passwd"` 测试路径 resolve 后的深度遍历，确认单层 `..` 过滤不足以覆盖此情况
async def test_path_traversal_nested_raises() -> None:
    with pytest.raises(PermissionError):
        await ReadFileTool().invoke({"path": "subdir/../../etc/passwd"})


# 功能：验证指向工作区之外的绝对路径与 ~ 路径均被拒绝并抛出 PermissionError
# 设计：在 sibling 目录创建真实文件并用绝对路径访问，覆盖此前仅查 `..` 会被绕过的越狱漏洞
async def test_absolute_and_tilde_outside_workspace_raises(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")

    tool = ReadFileTool(workspace_root=workspace)
    with pytest.raises(PermissionError):
        await tool.invoke({"path": str(secret)})
    with pytest.raises(PermissionError):
        await tool.invoke({"path": "~/.ssh/id_rsa"})


# 功能：验证工作区内指向外部文件的符号链接被 resolve 后拒绝，防止 symlink 越狱
# 设计：在 workspace 内建指向外部文件的 symlink；若系统无建符号链接权限则用 monkeypatch 模拟 Path.resolve 返回外部路径，保证跨平台必测
async def test_symlink_escaping_workspace_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "ws"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("secret", encoding="utf-8")
    link = workspace / "leak.txt"
    try:
        link.symlink_to(secret)
    except OSError:
        link.write_text("placeholder", encoding="utf-8")
        orig_resolve = Path.resolve

        # 模拟工作区内文件经符号链接解析到工作区外目标
        def _fake_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "leak.txt":
                return orig_resolve(secret, strict=strict)
            return orig_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", _fake_resolve)

    with pytest.raises(PermissionError):
        await ReadFileTool(workspace_root=workspace).invoke({"path": "leak.txt"})


# 功能：验证遇到符号链接环（Path.resolve 抛 RuntimeError）时归类为 PermissionError 且 policy 判定越界
# 设计：monkeypatch Path.resolve 对目标路径抛 RuntimeError，同时验证 ReadFileTool 与 is_file_tool_outside_cwd
async def test_symlink_loop_raises_permission_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kama_claude.core.permissions.policy import is_file_tool_outside_cwd

    orig_resolve = Path.resolve

    # 对环路径模拟 Python 3.12 的 RuntimeError 行为
    def _loop_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "loop.txt":
            raise RuntimeError("Symlink loop from loop.txt")
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _loop_resolve)

    with pytest.raises(PermissionError):
        await ReadFileTool(workspace_root=tmp_path).invoke({"path": "loop.txt"})
    assert is_file_tool_outside_cwd("read_file", {"path": "loop.txt"}, workspace_root=tmp_path)


# 功能：验证纯空白路径被拒绝，防止 Windows GetFullPathName 将空白静默解析为工作区根目录
# 设计：传入 "   "，断言抛 PermissionError
async def test_whitespace_only_path_raises_permission_error(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        await ReadFileTool(workspace_root=tmp_path).invoke({"path": "   "})


# 功能：验证超过 512KB 的文件被截断并在末尾追加 [truncated] 标记
# 设计：写 600KB 文件，断言内容以 x×512KB 开头、以 [truncated] 结尾，确认截断不破坏前缀内容
async def test_truncation_over_512kb(tmp_path: Path) -> None:
    f = tmp_path / "big.txt"
    f.write_bytes(b"x" * (600 * 1024))
    result = await ReadFileTool(workspace_root=tmp_path).invoke({"path": "big.txt"})
    assert not result.is_error
    assert result.content.endswith("[truncated]")
    # Actual text content is exactly 512KB worth of 'x' chars
    assert result.content.startswith("x" * (512 * 1024))


# 功能：验证恰好等于 512KB 的文件不被截断（边界值：超过而非大于等于）
# 设计：boundary check，确认截断阈值为"严格超过 512KB"，防止 off-by-one 错误
async def test_exact_512kb_is_not_truncated(tmp_path: Path) -> None:
    f = tmp_path / "exact.txt"
    f.write_bytes(b"y" * (512 * 1024))
    result = await ReadFileTool(workspace_root=tmp_path).invoke({"path": "exact.txt"})
    assert not result.is_error
    assert not result.content.endswith("[truncated]")
    assert len(result.content) == 512 * 1024


# 功能：验证空文件返回空字符串而非 None 或错误
# 设计：零字节文件确认 content="" 的正常返回，避免调用方（LLM prompt 组装）对空内容做额外 None 判断
async def test_empty_file_returns_empty_content(tmp_path: Path) -> None:
    f = tmp_path / "empty.txt"
    f.write_text("", encoding="utf-8")
    result = await ReadFileTool(workspace_root=tmp_path).invoke({"path": "empty.txt"})
    assert not result.is_error
    assert result.content == ""
