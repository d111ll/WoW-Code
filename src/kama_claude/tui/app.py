from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from typing import Any

from rich.markdown import Markdown
from rich.markup import escape as escape_markup
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.css.query import NoMatches
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Label, Static, TextArea

from kama_claude.core.config import KamaConfig
from kama_claude.core.skills.loader import SkillLoader
from kama_claude.core.transport.socket_client import IpcError, SocketClient
from kama_claude.tui._helpers import (
    build_permission_diff_preview,
    extract_at_file_query,
    format_cost_usd,
    fuzzy_match_files,
    location_to_offset,
    offset_to_location,
    scan_workspace_files,
)

log = logging.getLogger(__name__)


# 将超长字符串截断至指定长度并追加省略号
def _preview(s: str, n: int) -> str:
    return s[:n] + "…" if len(s) > n else s


# 将工具参数字典格式化为易读的多行 JSON 字符串
def _params_str(params: dict[str, Any]) -> str:
    return json.dumps(params, ensure_ascii=False, indent=2)


# 从工具参数中提取最适合摘要展示的关键字段
def _param_summary(tool_name: str, params: dict[str, Any], max_len: int = 72) -> str:
    keys_by_tool = {
        "read_file": ("path",),
        "write_file": ("path",),
        "edit_file": ("path",),
        "list_dir": ("path", "max_depth"),
        "grep_search": ("pattern", "path"),
        "glob_files": ("pattern", "path"),
        "bash": ("command",),
        "note_save": ("content",),
    }
    keys = keys_by_tool.get(tool_name, ())
    parts = [f"{key}={params[key]!r}" for key in keys if key in params]
    if not parts:
        parts = [f"{key}={value!r}" for key, value in list(params.items())[:2]]
    return _preview(", ".join(parts), max_len)


class LLMStreamBlock(Static):
    """在同一个 Static widget 中累积 LLM 流式 token。"""

    DEFAULT_CSS = "LLMStreamBlock { padding: 0 2; color: $text; }"

    # 初始化为空文本块（关闭 Rich markup 解析防止流式代码中的方括号触发 MarkupError）
    def __init__(self) -> None:
        super().__init__("", markup=False)
        self._text = ""
        self._finalized = False

    # 追加一个 token 并刷新显示
    def append_token(self, token: str) -> None:
        if self._finalized:
            return
        self._text += token
        self.update(self._text)

    # 将累积文本渲染为 Markdown，供流式块结束后显示
    def finalize_markdown(self) -> None:
        if self._finalized:
            return
        self._finalized = True
        if self._text.strip():
            self.update(Markdown(self._text, code_theme="monokai"))


class ToolCallBlock(Widget):
    """可折叠的工具调用块：折叠时显示摘要，点击后展开完整 params 和 output。"""

    DEFAULT_CSS = """
    ToolCallBlock { height: auto; padding: 0 2; color: $text-muted; }
    ToolCallBlock > .summary { color: $text-muted; }
    ToolCallBlock > .detail { display: none; padding: 0 2 0 4; color: $text-muted; }
    ToolCallBlock.expanded > .detail { display: block; }
    """

    # 初始化工具调用信息
    def __init__(self, tool_name: str, params: dict[str, Any]) -> None:
        super().__init__()
        self._tool_name = tool_name
        self._params = params
        self._params_full = _params_str(params)
        self._output = ""
        self._elapsed_ms = 0
        self._is_error = False
        self._finished = False

    def compose(self) -> ComposeResult:
        yield Static(self._summary(), classes="summary")
        yield Static("", classes="detail")

    # 生成摘要行文本（对动态参数转义防止 Rich markup 注入）
    def _summary(self) -> str:
        if self._tool_name == "note_save" and self._finished and not self._is_error:
            return f"  [green]remembered[/green]  [dim]{self._elapsed_ms}ms[/dim]"

        params_pre = escape_markup(_param_summary(self._tool_name, self._params))
        tool_label = escape_markup(self._tool_name)
        line = f"  [dim]tool[/dim] [bold]{tool_label}[/bold]"
        if params_pre:
            line += f"  [dim]{params_pre}[/dim]"
        if self._finished:
            color = "red" if self._is_error else "green"
            status = "failed" if self._is_error else "done"
            hint = "  [dim](click to expand)[/dim]" if self._output else ""
            line += f"  [{color}]{status}[/{color}]  [dim]{self._elapsed_ms}ms[/dim]{hint}"
        return line

    # 工具调用完成时更新结果并刷新摘要（widget 未挂载时跳过 DOM 更新）
    def set_result(self, output: str, elapsed_ms: int, *, is_error: bool = False) -> None:
        self._output = output
        self._elapsed_ms = elapsed_ms
        self._is_error = is_error
        self._finished = True
        if self.children:
            self.query_one(".summary", Static).update(self._summary())

    # 点击时切换展开/折叠状态（对参数与输出转义防止方括号破坏 Rich 解析）
    def on_click(self) -> None:
        if not self._finished:
            return
        if "expanded" in self.classes:
            self.remove_class("expanded")
        else:
            detail = self.query_one(".detail", Static)
            params_safe = escape_markup(self._params_full)
            output_safe = escape_markup(self._output)
            detail.update(
                f"[dim]params[/dim]\n{params_safe}\n\n"
                f"[dim]output[/dim]\n{output_safe}\n\n"
                f"[dim]elapsed:[/dim] {self._elapsed_ms}ms"
            )
            self.add_class("expanded")


class PermissionSelect(Static):
    """内联权限选择控件：挂载在日志流中，键盘焦点无需 ModalScreen。"""

    can_focus = True

    DEFAULT_CSS = """
    PermissionSelect {
        height: auto;
        padding: 0 2;
        margin-bottom: 1;
    }
    """

    _CHOICES: tuple[tuple[str, str, str], ...] = (
        ("allow_once",   "Allow once",   "y / 1"),
        ("always_allow", "Always allow", "a / 2"),
        ("deny_once",    "Deny",         "n / 3"),
        ("always_deny",  "Always deny",  "d / 4"),
    )
    _KEY_MAP: dict[str, str] = {
        "y": "allow_once",  "1": "allow_once",
        "a": "always_allow","2": "always_allow",
        "n": "deny_once",   "3": "deny_once",
        "d": "always_deny", "4": "always_deny",
    }

    # 用户作出权限决策时发布，携带工具 ID 和决策字符串
    class Decided(Message):
        # 初始化决策消息，存储控件引用、工具 ID 和决策
        def __init__(self, widget: PermissionSelect, tool_use_id: str, decision: str) -> None:
            self.widget = widget
            self.tool_use_id = tool_use_id
            self.decision = decision
            super().__init__()

    # 初始化控件，存储工具 ID（用于 IPC 回复）
    def __init__(self, tool_use_id: str) -> None:
        super().__init__("")
        self._tool_use_id = tool_use_id
        self._cursor = 0

    def on_mount(self) -> None:
        self.update(self._render_ui())
        self.focus()
        log.debug(
            "PermissionSelect.on_mount  can_focus=%s  focused_after=%r",
            self.can_focus,
            self.app.focused,
        )
        self.app.call_after_refresh(self._log_deferred_focus)

    # 在下一帧记录焦点是否真正转移到本控件
    def _log_deferred_focus(self) -> None:
        log.debug(
            "PermissionSelect.deferred_focus  app.focused=%r  has_focus=%s  focusable=%s",
            self.app.focused,
            self.has_focus,
            self.focusable,
        )

    # 焦点到达时记录，用于确认 focus() 是否真正生效
    def on_focus(self, event: events.Focus) -> None:
        log.debug(
            "PermissionSelect.on_focus  has_focus=%s  app.focused=%r",
            self.has_focus,
            self.app.focused,
        )

    # 焦点离开时记录，用于追踪是否被其他控件抢走焦点
    def on_blur(self, event: events.Blur) -> None:
        log.debug("PermissionSelect.on_blur  app.focused=%r", self.app.focused)

    # 生成带光标高亮的选项列表文本
    def _render_ui(self) -> str:
        lines: list[str] = []
        for i, (_, label, key_hint) in enumerate(self._CHOICES):
            if i == self._cursor:
                lines.append(f"  [bold cyan]❯ {label}[/bold cyan]  [dim]{key_hint}[/dim]")
            else:
                lines.append(f"    {label}  [dim]{key_hint}[/dim]")
        lines.append("[dim]  ↑↓ navigate   enter confirm[/dim]")
        return "\n".join(lines)

    # 方向键导航；快捷键直接选择；enter 确认光标位置
    def on_key(self, event: events.Key) -> None:
        log.debug("PermissionSelect.on_key  key=%r  char=%r", event.key, event.character)
        key = event.key
        if key in ("up", "k"):
            event.stop()
            self._cursor = (self._cursor - 1) % len(self._CHOICES)
            self.update(self._render_ui())
        elif key in ("down", "j"):
            event.stop()
            self._cursor = (self._cursor + 1) % len(self._CHOICES)
            self.update(self._render_ui())
        elif key == "enter":
            event.stop()
            self._pick(self._CHOICES[self._cursor][0])
        else:
            decision = self._KEY_MAP.get(key)
            if decision is not None:
                event.stop()
                self._pick(decision)

    # 发布决策消息，由宿主 App 负责 IPC 回复和控件清理
    def _pick(self, decision: str) -> None:
        log.debug("PermissionSelect._pick  decision=%s", decision)
        self.post_message(self.Decided(self, self._tool_use_id, decision))


class PermissionBlock(Static):
    """日志里的权限审批摘要"""

    _LABEL_MAP: dict[str, str] = {
        "allow_once":   "allowed (once)",
        "always_allow": "always allowed",
        "deny_once":    "denied",
        "always_deny":  "always denied",
        "timeout":      "⏱ timed out",
        "cancelled":    "cancelled",
    }
    LABEL_MAP = _LABEL_MAP

    # 子类提交消息：用户作出权限决策时发布
    class Resolved(Message):
        def __init__(self, block: PermissionBlock, decision: str) -> None:
            self.block = block
            self.decision = decision
            super().__init__()

    # 初始化审批块，记录工具 ID、名称、参数预览及可选的着色 diff 预览
    def __init__(
        self,
        tool_use_id: str,
        tool_name: str,
        param_preview: str,
        *,
        diff_preview: str = "",
    ) -> None:
        self._tool_use_id = tool_use_id
        self._tool_name = tool_name
        self._param_preview = param_preview
        self._diff_preview = diff_preview
        self._resolved = False
        super().__init__(self._pending_text(), classes="log-line")

    # 生成待审批状态文本（含可选着色 diff 预览，动态字段均已转义防 markup 注入）
    def _pending_text(self) -> str:
        tool_safe = escape_markup(self._tool_name)
        preview = (
            f"  [dim]{escape_markup(self._param_preview)}[/dim]"
            if self._param_preview
            else ""
        )
        header = f"[bold red]? permission[/bold red]  [bold]{tool_safe}[/bold]{preview}"
        if self._diff_preview:
            return f"{header}\n{self._diff_preview}"
        return header

    # 将块收缩为单行摘要并发布 Resolved 消息
    def _resolve(self, decision: str) -> None:
        if self._resolved:
            return
        self._resolved = True
        allowed = decision in ("allow_once", "always_allow")
        icon = "[bold green]✓[/bold green]" if allowed else "[bold red]✗[/bold red]"
        label = escape_markup(self._LABEL_MAP.get(decision, decision))
        tool_safe = escape_markup(self._tool_name)
        preview = (
            f"  [dim]{escape_markup(self._param_preview)}[/dim]"
            if self._param_preview
            else ""
        )
        self.update(
            f"{icon} permission  [bold]{tool_safe}[/bold]{preview}  [dim]{label}[/dim]"
        )
        self.post_message(self.Resolved(self, decision))


class SlashCompleteWidget(Static):
    """斜杠命令自动补全弹出框：输入 / 时显示可用 skill 列表并支持键盘筛选与选择。"""

    can_focus = False

    DEFAULT_CSS = """
    SlashCompleteWidget {
        height: auto;
        padding: 0 1;
        margin: 0 2;
        background: $surface;
        border: round $surface-lighten-2;
    }
    """

    # 用户选中某条命令时发布
    class Selected(Message):
        # 初始化，携带被选中的 skill 名称
        def __init__(self, skill_name: str) -> None:
            self.skill_name = skill_name
            super().__init__()

    # 初始化，接收全量 (name, description) 列表
    def __init__(self, items: list[tuple[str, str]]) -> None:
        super().__init__("")
        self._all_items = items
        self._filtered: list[tuple[str, str]] = list(items)
        self._cursor = 0

    # 根据查询字符串筛选列表，重置光标并重新渲染
    def set_query(self, query: str) -> None:
        q = query.lower()
        self._filtered = [(n, d) for n, d in self._all_items if not q or q in n.lower()]
        self._cursor = min(self._cursor, max(0, len(self._filtered) - 1))
        if self.is_attached:
            self._redraw()

    # 向上移动光标并重新渲染
    def move_up(self) -> None:
        if self._filtered:
            self._cursor = (self._cursor - 1) % len(self._filtered)
            self._redraw()

    # 向下移动光标并重新渲染
    def move_down(self) -> None:
        if self._filtered:
            self._cursor = (self._cursor + 1) % len(self._filtered)
            self._redraw()

    # 选中当前光标项并发布 Selected 消息
    def select_current(self) -> None:
        if self._filtered:
            self.post_message(self.Selected(self._filtered[self._cursor][0]))

    # 返回当前是否有可选项
    def has_selection(self) -> bool:
        return len(self._filtered) > 0

    def on_mount(self) -> None:
        self._redraw()

    # 渲染筛选后的命令列表，高亮当前光标项
    def _redraw(self) -> None:
        if not self._filtered:
            self.update("[dim]  no matching commands[/dim]")
            return
        lines: list[str] = []
        for i, (name, desc) in enumerate(self._filtered):
            name_safe = escape_markup(name)
            desc_part = f"  [dim]{escape_markup(desc)}[/dim]" if desc else ""
            if i == self._cursor:
                lines.append(f"  [bold cyan]❯ /{name_safe}[/bold cyan]{desc_part}")
            else:
                lines.append(f"    [cyan]/{name_safe}[/cyan]{desc_part}")
        lines.append("[dim]  ↑↓ navigate   tab/enter select   esc dismiss[/dim]")
        self.update("\n".join(lines))


class FileCompleteWidget(Static):
    """@file 模糊文件自动补全弹出框：输入 @ 时按相关性列出工作区文件并支持键盘选择。"""

    can_focus = False

    DEFAULT_CSS = """
    FileCompleteWidget {
        height: auto;
        padding: 0 1;
        margin: 0 2;
        background: $surface;
        border: round $surface-lighten-2;
    }
    """

    # 用户选中某条工作区文件路径时发布
    class Selected(Message):
        # 初始化，携带被选中的相对文件路径
        def __init__(self, file_path: str) -> None:
            self.file_path = file_path
            super().__init__()

    # 初始化，接收工作区候选文件列表
    def __init__(self, files: list[str]) -> None:
        super().__init__("")
        self._all_files = files
        self._filtered: list[str] = files[:10]
        self._cursor = 0

    # 按模糊查询字符串筛选候选文件，重置光标并刷新显示
    def set_query(self, query: str) -> None:
        self._filtered = fuzzy_match_files(self._all_files, query, limit=10)
        self._cursor = min(self._cursor, max(0, len(self._filtered) - 1))
        if self.is_attached:
            self._redraw()

    # 向上移动光标并重新渲染
    def move_up(self) -> None:
        if self._filtered:
            self._cursor = (self._cursor - 1) % len(self._filtered)
            self._redraw()

    # 向下移动光标并重新渲染
    def move_down(self) -> None:
        if self._filtered:
            self._cursor = (self._cursor + 1) % len(self._filtered)
            self._redraw()

    # 选中当前光标文件并发布 Selected 消息
    def select_current(self) -> None:
        if self._filtered:
            self.post_message(self.Selected(self._filtered[self._cursor]))

    # 返回当前是否有可选项
    def has_selection(self) -> bool:
        return len(self._filtered) > 0

    # 挂载时渲染初始候选列表
    def on_mount(self) -> None:
        self._redraw()

    # 渲染筛选后的工作区文件列表，对路径中的方括号等字符做 Rich 转义
    def _redraw(self) -> None:
        if not self._filtered:
            self.update("[dim]  no matching files[/dim]")
            return
        lines: list[str] = []
        for i, path in enumerate(self._filtered):
            path_safe = escape_markup(path)
            if i == self._cursor:
                lines.append(f"  [bold cyan]❯ @{path_safe}[/bold cyan]")
            else:
                lines.append(f"    [cyan]@{path_safe}[/cyan]")
        lines.append("[dim]  ↑↓ navigate   tab/enter select   esc dismiss[/dim]")
        self.update("\n".join(lines))


class ChatTextArea(TextArea):
    """支持 Enter 提交、换行、↑↓ 输入历史与 / · @ 自动补全的多行聊天输入框。"""

    _MAX_HISTORY = 200

    DEFAULT_CSS = """
    ChatTextArea {
        height: auto;
        min-height: 3;
        max-height: 12;
        border: round $surface-lighten-2;
        background: $background;
        padding: 0 1;
        margin: 1 2 0 2;
        scrollbar-size-vertical: 1;
    }
    ChatTextArea:focus {
        border: round $accent;
        background: $background;
    }
    """

    # 子类自定义的提交消息，供宿主 App 监听
    class Submitted(Message):
        # 初始化提交事件并快照当前文本内容
        def __init__(self, area: ChatTextArea) -> None:
            self.text_area = area
            self.value = area.text
            super().__init__()

    # 输入内容以 / 开头且无空格时发布，query 为 / 之后的字符串（可为空串）；None 表示收起弹窗
    class SlashChanged(Message):
        # 初始化斜杠补全查询变更消息
        def __init__(self, query: str | None) -> None:
            self.query = query
            super().__init__()

    # 光标位于 @file 片段内时发布，query 为 @ 后的筛选词；None 表示收起文件补全弹窗
    class FileQueryChanged(Message):
        # 初始化 @file 补全查询变更消息
        def __init__(self, query: str | None) -> None:
            self.query = query
            super().__init__()

    # 初始化输入框与会话内输入历史缓冲
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._history: list[str] = []
        self._history_index: int | None = None
        self._draft: str = ""
        self._programmatic_text: str | None = None

    # 将已提交的非空输入记入历史队列（合并相邻重复项并限制上限）
    def record_history(self, content: str) -> None:
        cleaned = content.strip()
        if not cleaned:
            return
        if not self._history or self._history[-1] != cleaned:
            self._history.append(cleaned)
            if len(self._history) > self._MAX_HISTORY:
                del self._history[0]
        self._history_index = None
        self._draft = ""

    # 在输入历史中上下翻页（direction=-1 上一条，+1 下一条并恢复草稿），返回是否消费按键
    def navigate_history(self, direction: int) -> bool:
        if direction < 0:
            if not self._history:
                return False
            if self._history_index is None:
                self._draft = self.text
                self._history_index = len(self._history) - 1
            elif self._history_index > 0:
                self._history_index -= 1
            else:
                return True
            target = self._history[self._history_index]
        else:
            if self._history_index is None:
                return False
            if self._history_index < len(self._history) - 1:
                self._history_index += 1
                target = self._history[self._history_index]
            else:
                self._history_index = None
                target = self._draft
        self._set_text_silently(target)
        return True

    # 静默替换文本并将光标移至末尾，兼容 Textual 异步 Changed 事件而不触发补全或清历史索引
    def _set_text_silently(self, text: str) -> None:
        self._programmatic_text = text
        self.text = text
        self.move_cursor(self.document.end)
        self.post_message(ChatTextArea.SlashChanged(query=None))
        self.post_message(ChatTextArea.FileQueryChanged(query=None))

    # 用选中的工作区路径替换当前光标所在的整个 @token 片段，并移动光标到插入路径之后
    def apply_file_completion(self, file_path: str) -> None:
        row, col = self.cursor_location
        offset = location_to_offset(self.text, row, col)
        match = extract_at_file_query(self.text, offset)
        if match is None:
            return
        start, end, _ = match
        while end < len(self.text) and not self.text[end].isspace():
            end += 1
        suffix = "" if self.text[end : end + 1] == " " else " "
        replacement = f"@{file_path}{suffix}"
        new_text = self.text[:start] + replacement + self.text[end:]
        new_offset = start + len(replacement)
        self._programmatic_text = new_text
        self.text = new_text
        self.move_cursor(offset_to_location(new_text, new_offset))
        self.post_message(ChatTextArea.FileQueryChanged(query=None))

    # 文本变化时检测 / 命令或 @file 片段，通知宿主 App 更新对应自动补全弹窗
    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        text = self.text
        if self._programmatic_text is not None and text == self._programmatic_text:
            return
        self._programmatic_text = None
        self._history_index = None
        if text.startswith("/") and " " not in text and "\n" not in text:
            self.post_message(ChatTextArea.SlashChanged(query=text[1:]))
            self.post_message(ChatTextArea.FileQueryChanged(query=None))
            return
        self.post_message(ChatTextArea.SlashChanged(query=None))
        row, col = self.cursor_location
        offset = location_to_offset(text, row, col)
        match = extract_at_file_query(text, offset)
        self.post_message(ChatTextArea.FileQueryChanged(query=match[2] if match else None))

    # 查询当前处于打开状态的自动补全弹窗（/ 命令或 @file）
    def _active_popup(self) -> SlashCompleteWidget | FileCompleteWidget | None:
        try:
            return self.app.query_one(SlashCompleteWidget)
        except Exception:
            pass
        try:
            return self.app.query_one(FileCompleteWidget)
        except Exception:
            return None

    # Enter 提交；↑↓ 优先操作补全框，无弹窗且在首/末行时翻阅历史；Cmd/Shift/Alt+Enter 换行
    async def _on_key(self, event: events.Key) -> None:
        key = event.key
        popup = self._active_popup()

        if key == "enter":
            event.stop()
            event.prevent_default()
            if popup is not None and popup.has_selection():
                popup.select_current()
                return
            if self.text.strip():
                self.post_message(self.Submitted(self))
            return
        if key in ("alt+enter", "shift+enter", "ctrl+j", "super+enter"):
            event.stop()
            event.prevent_default()
            if not self.read_only:
                self.insert("\n")
            return
        if popup is not None:
            if key == "up":
                event.stop()
                event.prevent_default()
                popup.move_up()
                return
            if key == "down":
                event.stop()
                event.prevent_default()
                popup.move_down()
                return
            if key == "tab":
                event.stop()
                event.prevent_default()
                popup.select_current()
                return
            if key == "escape":
                event.stop()
                event.prevent_default()
                self.post_message(ChatTextArea.SlashChanged(query=None))
                self.post_message(ChatTextArea.FileQueryChanged(query=None))
                return
        if key == "up" and self.cursor_location[0] == 0:
            if self.navigate_history(-1):
                event.stop()
                event.prevent_default()
                return
        if (
            key == "down"
            and self._history_index is not None
            and self.cursor_location[0] >= self.document.line_count - 1
        ):
            if self.navigate_history(1):
                event.stop()
                event.prevent_default()
                return
        await super()._on_key(event)


class KamaTuiApp(App[None]):
    """KamaClaude TUI：终端滚屏风格，实时展示 agent 执行过程。"""

    TITLE = "KamaClaude"
    BINDINGS = [
        Binding("ctrl+q", "quit", "quit"),
        Binding("escape", "cancel_run", "cancel", show=False),
    ]
    CSS = """
    Screen { background: $background; }
    #header {
        height: 1;
        background: $surface;
        color: $text;
        padding: 0 1;
    }
    #status-bar {
        height: 1;
        background: $surface;
        color: $text-muted;
        padding: 0 2;
    }
    #log-view {
        height: 1fr;
        scrollbar-size-vertical: 1;
        scrollbar-size-horizontal: 1;
    }
    #banner { padding: 1 2 0 2; }
    Static.user-turn { color: $text; padding: 1 2 0 2; }
    Static.run-header { color: $text-muted; padding: 1 2 0 2; }
    Static.step-divider { color: $text-muted; padding: 0 2; }
    Static.run-ok { color: green; padding: 0 2 1 2; }
    Static.run-err { color: red; padding: 0 2 1 2; }
    Static.usage { padding: 0 2; }
    Static.log-line { padding: 0 2; }
    """

    _BANNER = (
        "[bold cyan]"
        "██╗  ██╗ █████╗ ███╗   ███╗ █████╗  ██████╗██╗      █████╗ ██╗   ██╗██████╗ ███████╗"
        "[/bold cyan]\n"
        "[bold cyan]"
        "██║ ██╔╝██╔══██╗████╗ ████║██╔══██╗██╔════╝██║     ██╔══██╗██║   ██║██╔══██╗██╔════╝"
        "[/bold cyan]\n"
        "[bold cyan]"
        "█████╔╝ ███████║██╔████╔██║███████║██║     ██║     ███████║██║   ██║██║  ██║█████╗  "
        "[/bold cyan]\n"
        "[bold cyan]"
        "██╔═██╗ ██╔══██║██║╚██╔╝██║██╔══██║██║     ██║     ██╔══██║██║   ██║██║  ██║██╔══╝  "
        "[/bold cyan]\n"
        "[bold cyan]"
        "██║  ██╗██║  ██║██║ ╚═╝ ██║██║  ██║╚██████╗███████╗██║  ██║╚██████╔╝██████╔╝███████╗"
        "[/bold cyan]\n"
        "[bold cyan]"
        "╚═╝  ╚═╝╚═╝  ╚═╝╚═╝     ╚═╝╚═╝  ╚═╝ ╚═════╝╚══════╝╚═╝  ╚═╝ ╚═════╝ ╚═════╝ ╚══════╝"
        "[/bold cyan]\n"
        "[dim]  输入消息开始对话 · / 命令 · @ 引用文件 · ↑↓ 历史 · Esc 中断 · Ctrl+Q 退出[/dim]"
    )

    # 初始化连接参数和 TUI 内部状态
    def __init__(self, host: str, port: int, replay_run_id: str | None = None) -> None:
        super().__init__()
        self._host = host
        self._port = port
        self._replay_run_id = replay_run_id
        self._client: SocketClient | None = None
        self._current_llm: LLMStreamBlock | None = None
        self._current_llm_run_id: str | None = None
        self._pending_tool_blocks: dict[str, ToolCallBlock] = {}
        self._pending_permission_blocks: dict[str, PermissionBlock] = {}
        self._permission_queue: list[str] = []
        self._active_permission_select: PermissionSelect | None = None
        self._session_id: str | None = None
        self._last_session_id: str | None = None
        self._busy = False
        self._last_context_pct: float = 0.0
        self._active_model: str = ""
        self._active_strategy: str = ""
        self._session_cost_usd: float = 0.0
        self._session_input_tokens: int = 0
        self._session_cache_read_tokens: int = 0
        self._session_cache_create_tokens: int = 0
        self._session_output_tokens: int = 0
        self._workspace_files_cache: list[str] = []
        self._workspace_files_ts: float = 0.0
        self._slash_items: list[tuple[str, str]] = []
        self._subagent_run_ids: dict[str, str] = {}  # child run_id -> description
        self._subagent_start_times: dict[str, float] = {}  # child run_id -> start time

    def compose(self) -> ComposeResult:
        yield Label("[bold]KamaClaude[/bold]  [dim]connecting...[/dim]", id="header")
        yield VerticalScroll(id="log-view")
        yield ChatTextArea(id="prompt", show_line_numbers=False)
        yield Label(self._render_status_bar(), id="status-bar")

    def on_mount(self) -> None:
        self._slash_items = self._build_slash_items()
        self._append(Static(self._BANNER, id="banner"))
        self.run_worker(self._socket_loop(), exclusive=True, name="socket")
        prompt = self.query_one("#prompt", ChatTextArea)
        prompt.disabled = True
        prompt.border_title = "connecting..."

    # 构建斜杠命令候选列表：内建命令 + 所有已注册 skill
    def _build_slash_items(self) -> list[tuple[str, str]]:
        items: list[tuple[str, str]] = [
            ("compact", "compress context window"),
            ("sessions", "list saved sessions"),
            ("resume", "resume a saved session (/resume <id>)"),
            ("checkpoints", "list rewindable checkpoints"),
            ("rewind", "rewind code/chat (/rewind [id|last] [both|code|conversation])"),
        ]
        try:
            loader = SkillLoader()
            for skill in loader.list_all_skills():
                desc = skill.description.splitlines()[0] if skill.description else ""
                if len(desc) > 60:
                    desc = desc[:57] + "..."
                items.append((skill.name, desc))
        except Exception:
            pass
        return items

    # 根据 / 前缀查询字符串挂载、更新或移除自动补全弹窗
    def on_chat_text_area_slash_changed(self, event: ChatTextArea.SlashChanged) -> None:
        query = event.query
        if query is None:
            try:
                self.query_one(SlashCompleteWidget).remove()
            except NoMatches:
                pass
            return
        try:
            popup = self.query_one(SlashCompleteWidget)
            popup.set_query(query)
        except NoMatches:
            popup = SlashCompleteWidget(self._slash_items)
            self.mount(popup, before="#prompt")
            popup.set_query(query)

    # 用户选中自动补全项后将 /{name} 填入输入框并移除弹窗
    def on_slash_complete_widget_selected(self, event: SlashCompleteWidget.Selected) -> None:
        prompt = self._prompt()
        if prompt is not None:
            prompt.text = f"/{event.skill_name} "
            prompt.move_cursor(prompt.document.end)
        try:
            self.query_one(SlashCompleteWidget).remove()
        except NoMatches:
            pass

    # 获取带短时缓存（5 秒 TTL）的工作区文件列表，避免按键时高频全盘扫描
    def _get_workspace_files(self) -> list[str]:
        now = time.monotonic()
        if not self._workspace_files_cache or (now - self._workspace_files_ts) >= 5.0:
            self._workspace_files_cache = scan_workspace_files()
            self._workspace_files_ts = now
        return self._workspace_files_cache

    # 根据 @file 查询字符串挂载、更新或移除工作区文件自动补全弹窗
    def on_chat_text_area_file_query_changed(
        self, event: ChatTextArea.FileQueryChanged
    ) -> None:
        query = event.query
        if query is None:
            try:
                self.query_one(FileCompleteWidget).remove()
            except Exception:
                pass
            return
        try:
            popup = self.query_one(FileCompleteWidget)
            popup.set_query(query)
        except NoMatches:
            popup = FileCompleteWidget(self._get_workspace_files())
            self.mount(popup, before="#prompt")
            popup.set_query(query)
        except Exception:
            pass

    # 用户选中 @file 候选项后替换输入框中的 @query 并关闭弹窗
    def on_file_complete_widget_selected(self, event: FileCompleteWidget.Selected) -> None:
        prompt = self._prompt()
        if prompt is not None:
            prompt.apply_file_completion(event.file_path)
        try:
            self.query_one(FileCompleteWidget).remove()
        except Exception:
            pass

    # 记录按键焦点；当 PermissionSelect 失去焦点后作为兜底处理权限快捷键
    def on_key(self, event: events.Key) -> None:
        log.debug("App.on_key  key=%r  focused=%r", event.key, self.focused)
        select = self._active_permission_select
        if select is None:
            return
        try:
            if select.has_focus:
                return  # PermissionSelect 有焦点时自行处理，事件不会冒泡到这里
            key = event.key
            decision = PermissionSelect._KEY_MAP.get(key)
            if decision:
                event.stop()
                select._pick(decision)
            elif key in ("up", "k"):
                event.stop()
                select._cursor = (select._cursor - 1) % len(PermissionSelect._CHOICES)
                select.update(select._render_ui())
            elif key in ("down", "j"):
                event.stop()
                select._cursor = (select._cursor + 1) % len(PermissionSelect._CHOICES)
                select.update(select._render_ui())
            elif key == "enter":
                event.stop()
                select._pick(PermissionSelect._CHOICES[select._cursor][0])
        except Exception:
            pass

    # 退出前尽力关闭当前 session，失败也不阻塞 TUI 退出
    async def action_quit(self) -> None:
        if self._client is not None and self._session_id is not None:
            try:
                await self._client.send_command("session.close", {"session_id": self._session_id})
            except (IpcError, RuntimeError, OSError):
                self._append(Static("[yellow]warning: failed to close session[/yellow]"))
        self.exit()

    # 按 Esc 时取消当前运行中的 agent run
    def action_cancel_run(self) -> None:
        if not self._busy or self._client is None or self._session_id is None:
            return
        self._append(Static("[yellow]⏹ cancelling run...[/yellow]", classes="log-line"))
        self.run_worker(self._do_cancel_run(), name="cancel_run", exclusive=False)

    # 在 worker 中发送 run.cancel 中断当前会话的活跃任务
    async def _do_cancel_run(self) -> None:
        if self._client is None or self._session_id is None:
            return
        try:
            res = await self._client.send_command(
                "run.cancel",
                {"session_id": self._session_id},
            )
            if not res.get("cancelled"):
                self._append(
                    Static("[dim]no active run to cancel[/dim]", classes="log-line")
                )
        except (IpcError, RuntimeError, OSError) as e:
            self._append(
                Static(f"[red]cancel error: {escape_markup(str(e))}[/red]", classes="log-line")
            )

    # 将输入框提交内容发送给当前 chat session；用 worker 发送，避免 await 阻塞 App 消息泵
    async def on_chat_text_area_submitted(self, event: ChatTextArea.Submitted) -> None:
        content = event.value.strip()
        if not content:
            return
        if hasattr(event.text_area, "record_history"):
            event.text_area.record_history(content)
        # 检测 /compact 或 /compact <focus> 指令
        if content == "/compact" or content.startswith("/compact "):
            focus = content[len("/compact"):].strip()
            event.text_area.text = ""
            if self._client is not None and self._session_id is not None and not self._busy:
                self.run_worker(self._do_compact(focus), name="compact", exclusive=False)
            return
        if content == "/sessions" or content.startswith("/sessions "):
            event.text_area.text = ""
            if self._client is not None and not self._busy:
                self.run_worker(self._do_list_sessions(), name="list_sessions", exclusive=False)
            return
        if content == "/resume" or content.startswith("/resume "):
            target = content[len("/resume"):].strip()
            event.text_area.text = ""
            if self._client is not None and not self._busy:
                self.run_worker(
                    self._do_resume_session(target), name="resume_session", exclusive=False
                )
            return
        if content == "/checkpoints" or content.startswith("/checkpoints "):
            event.text_area.text = ""
            if self._client is not None and self._session_id is not None and not self._busy:
                self.run_worker(
                    self._do_list_checkpoints(), name="list_checkpoints", exclusive=False
                )
            return
        if content == "/rewind" or content.startswith("/rewind "):
            arg_str = content[len("/rewind"):].strip()
            event.text_area.text = ""
            if self._client is not None and self._session_id is not None and not self._busy:
                self.run_worker(self._do_rewind(arg_str), name="rewind", exclusive=False)
            return
        if self._client is None or self._session_id is None or self._busy:
            self._append(
                Static("[yellow]agent busy or disconnected[/yellow]", classes="log-line")
            )
            return
        self._busy = True
        prompt = event.text_area
        prompt.text = ""
        prompt.disabled = True
        prompt.read_only = False
        prompt.border_title = "agent is working..."
        self._append(Static(f"[bold]>[/bold] {escape_markup(content)}", classes="user-turn"))
        self._update_header("running")
        self.run_worker(self._do_send_message(content), name="send_message", exclusive=False)

    # 在 worker 中执行手动压缩命令（成功横幅由服务端 ContextCompactedEvent 统一渲染）
    async def _do_compact(self, focus: str = "") -> None:
        if self._client is None or self._session_id is None:
            return
        self._append(Static("[dim]⚡ compacting context...[/dim]", classes="log-line"))
        try:
            await self._client.send_command(
                "session.compact",
                {"session_id": self._session_id, "focus": focus},
            )
            self._last_context_pct = 0.0
            self._update_status_bar()
        except (IpcError, RuntimeError, OSError) as e:
            self._append(
                Static(f"[red]compact error: {escape_markup(str(e))}[/red]", classes="log-line")
            )

    # 在 worker 中列出已持久化会话供用户通过 /resume 切换
    async def _do_list_sessions(self) -> None:
        if self._client is None:
            return
        try:
            res = await self._client.send_command("session.list", {"include_closed": True})
            sessions = res.get("sessions", [])
            if not sessions:
                self._append(Static("[dim]no saved sessions[/dim]", classes="log-line"))
                return
            lines = ["[bold cyan]Saved sessions[/bold cyan]"]
            for item in sessions[:15]:
                sid = escape_markup(str(item.get("session_id", "")))
                status = escape_markup(str(item.get("status", "")))
                title = escape_markup(_preview(str(item.get("title", "")), 48))
                marker = " [green](current)[/green]" if sid == self._session_id else ""
                lines.append(f"  [cyan]{sid}[/cyan]  [dim]{status}[/dim]  {title}{marker}")
            self._append(Static("\n".join(lines), classes="log-line"))
        except (IpcError, RuntimeError, OSError) as e:
            self._append(
                Static(f"[red]sessions error: {escape_markup(str(e))}[/red]", classes="log-line")
            )

    # 在 worker 中恢复指定历史会话（未传 session_id 时列出可恢复会话）
    async def _do_resume_session(self, target_sid: str) -> None:
        if self._client is None:
            return
        if not target_sid:
            await self._do_list_sessions()
            return
        try:
            res = await self._client.send_command("session.resume", {"session_id": target_sid})
            resumed_id = str(res["session_id"])
            msg_count = int(res.get("message_count", 0))
            title = escape_markup(_preview(str(res.get("title", "")), 60))
            self._session_id = resumed_id
            self._last_session_id = resumed_id
            self._reset_session_metrics()
            self._update_header("ready")
            self._update_status_bar()
            self._append(
                Static(
                    f"[bold green]↺ resumed[/bold green] [cyan]{escape_markup(resumed_id)}[/cyan]"
                    f"  [dim]{msg_count} messages[/dim]  {title}",
                    classes="log-line",
                )
            )
        except (IpcError, RuntimeError, OSError) as e:
            self._append(
                Static(f"[red]resume error: {escape_markup(str(e))}[/red]", classes="log-line")
            )

    # 在 worker 中列出当前会话的可回滚检查点
    async def _do_list_checkpoints(self) -> None:
        if self._client is None or self._session_id is None:
            return
        try:
            res = await self._client.send_command(
                "checkpoint.list", {"session_id": self._session_id}
            )
            cps = res.get("checkpoints", [])
            if not cps:
                self._append(
                    Static("[dim]no checkpoints in this session[/dim]", classes="log-line")
                )
                return
            lines = ["[bold cyan]Checkpoints[/bold cyan]"]
            for cp in cps[:15]:
                cid = escape_markup(str(cp.get("checkpoint_id", "")))
                fcount = int(cp.get("file_count", 0))
                label = escape_markup(_preview(str(cp.get("label", "")), 48))
                lines.append(f"  [cyan]{cid}[/cyan]  [dim]{fcount} file(s)[/dim]  {label}")
            self._append(Static("\n".join(lines), classes="log-line"))
        except (IpcError, RuntimeError, OSError) as e:
            self._append(
                Static(f"[red]checkpoints error: {escape_markup(str(e))}[/red]", classes="log-line")
            )

    # 在 worker 中执行回滚（无参数时列出检查点；支持 /rewind <id|last> [both|code|conversation]）
    async def _do_rewind(self, arg_str: str) -> None:
        if self._client is None or self._session_id is None:
            return
        if not arg_str:
            await self._do_list_checkpoints()
            return
        parts = arg_str.split()
        if len(parts) > 2:
            self._append(
                Static(
                    "[red]usage: /rewind [checkpoint_id|last] [both|code|conversation][/red]",
                    classes="log-line",
                )
            )
            return
        checkpoint_id = parts[0]
        mode = parts[1] if len(parts) == 2 else "both"
        if mode not in ("both", "code", "conversation"):
            self._append(
                Static(
                    "[red]invalid rewind mode: use both, code, or conversation[/red]",
                    classes="log-line",
                )
            )
            return
        try:
            await self._client.send_command(
                "checkpoint.rewind",
                {
                    "session_id": self._session_id,
                    "checkpoint_id": checkpoint_id,
                    "mode": mode,
                },
            )
            if mode in ("both", "conversation"):
                self._last_context_pct = 0.0
                self._update_status_bar()
        except (IpcError, RuntimeError, OSError) as e:
            self._append(
                Static(f"[red]rewind error: {escape_markup(str(e))}[/red]", classes="log-line")
            )

    # 在 worker 中执行 IPC 发送，使 App 消息泵在 agent 运行期间仍能处理键盘/焦点等消息
    async def _do_send_message(self, content: str) -> None:
        if self._client is None:
            return
        try:
            await self._client.send_command(
                "session.send_message",
                {"session_id": self._session_id, "content": content},
            )
        except (IpcError, RuntimeError, OSError) as e:
            self._busy = False
            prompt = self._prompt()
            if prompt is not None:
                prompt.disabled = False
                prompt.read_only = False
                prompt.border_title = (
                    "type a message — enter to send, ⌘/⇧/⌥+enter for newline"
                )
            self._update_header("ready")
            self._append(
                Static(f"[red]send error: {escape_markup(str(e))}[/red]", classes="log-line")
            )

    # 清理并按指定原因结清所有残留权限审批控件与等待队列，防止取消或断连后软锁输入框
    def _clear_pending_permissions(self, decision: str) -> None:
        for perm_block in list(self._pending_permission_blocks.values()):
            perm_block._resolve(decision)
        self._pending_permission_blocks.clear()
        self._permission_queue.clear()
        if self._active_permission_select is not None:
            try:
                self._active_permission_select.remove()
            except Exception:
                pass
            self._active_permission_select = None

    # 从权限等待队列挂载下一条待审批选择控件；队列为空时按 busy 状态恢复输入框
    def _advance_permission_queue(self) -> None:
        if self._active_permission_select is not None:
            return
        while self._permission_queue:
            next_id = self._permission_queue.pop(0)
            if next_id in self._pending_permission_blocks:
                select = PermissionSelect(next_id)
                self._active_permission_select = select
                self._mount_permission_select(select)
                return
        self._active_permission_select = None
        p = self._prompt()
        if p is not None:
            if self._busy:
                p.disabled = True
                p.border_title = "agent is working..."
            else:
                p.disabled = False
                p.read_only = False
                p.border_title = "type a message — enter to send, ⌘/⇧/⌥+enter for newline"
                p.focus()

    # 处理内联审批控件的用户决策：先发 IPC 响应再原子切换下一个审批控件，防止 await 窗口竞态
    async def on_permission_select_decided(self, msg: PermissionSelect.Decided) -> None:
        tool_use_id = msg.tool_use_id
        decision = msg.decision
        log.info("permission decided tool_use_id=%s decision=%s", tool_use_id, decision)
        try:
            msg.widget.remove()
            perm_block = self._pending_permission_blocks.pop(tool_use_id, None)
            if perm_block is not None:
                perm_block._resolve(decision)
            if self._client is not None:
                try:
                    await self._client.send_command(
                        "permission.respond",
                        {"tool_use_id": tool_use_id, "decision": decision},
                    )
                except (IpcError, RuntimeError, OSError):
                    pass
            if self._active_permission_select is msg.widget:
                self._active_permission_select = None
            self._advance_permission_queue()
        except Exception:
            log.exception("on_permission_select_decided failed tool_use_id=%s", tool_use_id)

    # 向日志视图追加一个 widget 并滚动到底部
    def _append(self, widget: Widget) -> None:
        log_view = self.query_one("#log-view", VerticalScroll)
        log_view.mount(widget)
        log_view.scroll_end(animate=False)

    # 结束当前 LLM 流式块（下一个 token 将开启新块）
    def _break_llm(self) -> None:
        if self._current_llm is not None:
            self._current_llm.finalize_markdown()
        self._current_llm = None
        self._current_llm_run_id = None

    # 将选择控件挂载到 Screen 顶层（#prompt 之前），避免 VerticalScroll 争抢焦点
    def _mount_permission_select(self, select: PermissionSelect) -> None:
        self.mount(select, before="#prompt")

    # 安全获取输入框，便于组件测试中未挂载时跳过 UI 操作
    def _prompt(self) -> ChatTextArea | None:
        try:
            return self.query_one("#prompt", ChatTextArea)
        except Exception:
            return None

    # 重置当前会话维度的上下文占用、缓存与费用统计（切换或新建会话时调用）
    def _reset_session_metrics(self) -> None:
        self._last_context_pct = 0.0
        self._session_cost_usd = 0.0
        self._session_input_tokens = 0
        self._session_cache_read_tokens = 0
        self._session_cache_create_tokens = 0
        self._session_output_tokens = 0

    # 生成底部实时状态栏文本：展示当前模型、上下文进度条、缓存命中率与累计美元费用
    def _render_status_bar(self) -> str:
        if self._active_model:
            model_safe = escape_markup(self._active_model)
            strat = (
                f"[dim]({escape_markup(self._active_strategy)})[/dim]"
                if self._active_strategy and self._active_strategy != "static"
                else ""
            )
            model_part = f"[cyan]{model_safe}[/cyan]{strat}"
        else:
            model_part = "[dim]model:—[/dim]"

        ctx_part = self._render_ctx_bar(self._last_context_pct)

        total_in = (
            self._session_input_tokens
            + self._session_cache_read_tokens
            + self._session_cache_create_tokens
        )
        if total_in > 0:
            hit_pct = (self._session_cache_read_tokens / total_in) * 100.0
            cache_color = "green" if hit_pct >= 50.0 else ("yellow" if hit_pct >= 20.0 else "dim")
            cache_part = f"[{cache_color}]cache:{hit_pct:.0f}%[/{cache_color}]"
        else:
            cache_part = "[dim]cache:—[/dim]"

        cost_color = "yellow" if self._session_cost_usd > 0 else "dim"
        cost_part = f"[{cost_color}]cost:{format_cost_usd(self._session_cost_usd)}[/{cost_color}]"
        return f"{model_part}  │  {ctx_part}  │  {cache_part}  │  {cost_part}"

    # 刷新底部状态栏（未挂载组件测试中静默跳过）
    def _update_status_bar(self) -> None:
        try:
            bar = self.query_one("#status-bar", Label)
        except Exception:
            return
        bar.update(self._render_status_bar())

    # 生成 context 占用率的彩色进度条字符串（拦截 nan/inf/负数并钳制在 0–20 格）
    def _render_ctx_bar(self, pct: float) -> str:
        safe_pct = pct if math.isfinite(pct) and pct > 0 else 0.0
        filled = max(0, min(20, int(safe_pct * 20)))
        bar = "█" * filled + "░" * (20 - filled)
        label = f"ctx:{safe_pct * 100:.1f}%"
        if safe_pct >= 0.85:
            color = "bold red"
        elif safe_pct >= 0.70:
            color = "yellow"
        else:
            color = "dim"
        return f"[{color}]{label} {bar}[/{color}]"

    # 根据连接和运行状态刷新顶部标题
    def _update_header(self, state: str) -> None:
        try:
            header = self.query_one("#header", Label)
        except NoMatches:
            return
        session = f"  [dim]{self._session_id}[/dim]" if self._session_id else ""
        color = {
            "ready": "green",
            "running": "yellow",
            "disconnected": "red",
            "connecting": "dim",
        }.get(state, "dim")
        header.update(
            f"[bold]KamaClaude[/bold]  [dim]{self._host}:{self._port}[/dim]"
            f"{session}  [{color}]{state}[/{color}]"
        )

    # 管理 SocketClient 生命周期：连接、订阅事件、断线重连
    async def _socket_loop(self) -> None:
        header = self.query_one("#header", Label)

        while True:
            client = SocketClient(self._host, self._port)
            self._client = None
            try:
                await client.connect()
            except (ConnectionRefusedError, OSError):
                log.warning("connection refused %s:%s, retrying", self._host, self._port)
                self._update_header("disconnected")
                await asyncio.sleep(2)
                continue

            log.info("connected to %s:%s", self._host, self._port)
            self._client = client
            self._update_header("connecting")
            loop_task = asyncio.create_task(client.run_event_loop())

            async def on_event(event: dict[str, Any]) -> None:
                self._handle_event(event)

            client.on_event(on_event)

            try:
                loop_task.add_done_callback(
                    lambda t: log.error("loop_task failed: %s", t.exception())
                    if not t.cancelled() and t.exception() is not None
                    else None
                )
                params: dict[str, Any] = {
                    "topics": [
                        "session.*",
                        "run.*",
                        "step.*",
                        "tool.*",
                        "llm.model_selected",
                        "llm.token",
                        "llm.usage",
                        "log.*",
                        "permission.*",
                        "context.*",
                        "checkpoint.*",
                        "subagent.*",
                        "skill.*",
                    ],
                    "scope": "global",
                }
                if self._replay_run_id is not None:
                    params["replay_from_run"] = self._replay_run_id
                await client.send_command("event.subscribe", params)
                resumed_id: str | None = None
                if self._last_session_id is not None:
                    try:
                        resumed = await client.send_command(
                            "session.resume", {"session_id": self._last_session_id}
                        )
                        resumed_id = str(resumed["session_id"])
                        log.info("session auto-resumed session_id=%s", resumed_id)
                    except (IpcError, RuntimeError, OSError):
                        resumed_id = None
                if resumed_id is not None:
                    self._session_id = resumed_id
                else:
                    created = await client.send_command("session.create", {"mode": "chat"})
                    self._session_id = str(created["session_id"])
                    self._reset_session_metrics()
                    log.info("session created session_id=%s", self._session_id)
                self._last_session_id = self._session_id
                prompt = self._prompt()
                if prompt is not None:
                    prompt.disabled = False
                    prompt.read_only = False
                    prompt.border_title = (
                        "type a message — enter to send, ⌘/⇧/⌥+enter for newline"
                    )
                    prompt.focus()
                self._update_header("ready")
                self._update_status_bar()
                await loop_task
            except IpcError as e:
                err_safe = escape_markup(str(e))
                header.update(f"[bold]KamaClaude[/bold]  [red]subscribe error: {err_safe}[/red]")
            finally:
                if not loop_task.done():
                    loop_task.cancel()
                self._client = None
                self._session_id = None
                self._busy = False
                self._clear_pending_permissions("cancelled")
                prompt = self._prompt()
                if prompt is not None:
                    prompt.disabled = True
                    prompt.read_only = False
                    prompt.border_title = "disconnected, retrying..."
                self._break_llm()
                await client.close()

            self._update_header("disconnected")
            await asyncio.sleep(2)

    # 根据事件 type 路由到对应渲染逻辑；捕获异常防止 socket loop 因单个事件崩溃
    def _handle_event(self, event: dict[str, Any]) -> None:
        try:
            self._handle_event_inner(event)
        except Exception:
            log.exception("_handle_event crashed  event_type=%s", event.get("type", "?"))

    # 实际的事件路由逻辑
    def _handle_event_inner(self, event: dict[str, Any]) -> None:
        t = event.get("type", "")

        if t == "llm.token":
            token = str(event.get("token", ""))
            run_id = str(event.get("run_id", ""))
            if self._current_llm is None or self._current_llm_run_id != run_id:
                self._break_llm()
                llm_block = LLMStreamBlock()
                if run_id in self._subagent_run_ids:
                    llm_block.styles.padding = (0, 2, 0, 6)
                self._append(llm_block)
                self._current_llm = llm_block
                self._current_llm_run_id = run_id
            self._current_llm.append_token(token)
            return

        self._break_llm()

        if t == "session.waiting_for_input":
            self._busy = False
            if self._pending_permission_blocks or self._active_permission_select is not None:
                self._clear_pending_permissions("cancelled")
            prompt = self._prompt()
            if prompt is not None:
                prompt.disabled = False
                prompt.read_only = False
                prompt.border_title = (
                    "type a message — enter to send, ⌘/⇧/⌥+enter for newline"
                )
                prompt.focus()
            self._update_header("ready")

        elif t == "session.closed":
            self._busy = False
            self._clear_pending_permissions("cancelled")
            prompt = self._prompt()
            if prompt is not None:
                prompt.disabled = True
                prompt.read_only = False
                prompt.border_title = "session closed"
            self._update_header("disconnected")

        elif t == "run.started":
            run_id = escape_markup(str(event.get("run_id", "")))
            goal = escape_markup(_preview(str(event.get("goal", "")), 96))
            self._append(Static(
                f"[dim]run[/dim]  [cyan]{run_id}[/cyan]  [dim]{goal}[/dim]",
                classes="run-header",
            ))

        elif t == "skill.invoked":
            skill_name = escape_markup(str(event.get("skill_name", "")))
            arguments = str(event.get("arguments", ""))
            args_preview = escape_markup(_preview(arguments, 80)) if arguments else ""
            args_part = f"  [dim]{args_preview}[/dim]" if args_preview else ""
            self._append(Static(
                f"[bold cyan]/{skill_name}[/bold cyan]{args_part}",
                classes="log-line",
            ))

        elif t == "subagent.started":
            run_id = str(event.get("run_id", ""))
            description = str(event.get("description", ""))
            self._subagent_run_ids[run_id] = description
            self._subagent_start_times[run_id] = time.monotonic()
            short_id = escape_markup(run_id[:8] if len(run_id) >= 8 else run_id)
            desc_safe = escape_markup(_preview(description, 72))
            self._append(Static(
                f"[dim]┌─[/dim] [cyan]{desc_safe}[/cyan]  [dim]{short_id}[/dim]",
                classes="log-line",
            ))

        elif t == "subagent.finished":
            run_id = str(event.get("run_id", ""))
            status = str(event.get("status", ""))
            description = self._subagent_run_ids.pop(run_id, str(event.get("description", "")))
            start = self._subagent_start_times.pop(run_id, None)
            elapsed = f"  [dim]{time.monotonic() - start:.1f}s[/dim]" if start is not None else ""
            desc_part = f"[cyan]{escape_markup(_preview(description, 72))}[/cyan]{elapsed}"
            if status == "success":
                self._append(Static(
                    f"[dim]└─[/dim] [bold green]✓[/bold green] {desc_part}",
                    classes="log-line",
                ))
            else:
                self._append(Static(
                    f"[dim]└─[/dim] [bold red]✗[/bold red] {desc_part}",
                    classes="log-line",
                ))

        elif t == "step.started":
            run_id = event.get("run_id", "")
            if run_id in self._subagent_run_ids:
                return
            step = event.get("step", "")
            self._append(Static(
                f"[dim]step {step}[/dim]",
                classes="step-divider",
            ))

        elif t == "tool.call_started":
            tool_use_id = str(event.get("tool_use_id", ""))
            tool_name = str(event.get("tool_name", ""))
            params = event.get("params") or {}
            run_id = event.get("run_id", "")
            tc_block = ToolCallBlock(tool_name, params)
            if run_id in self._subagent_run_ids:
                tc_block.styles.padding = (0, 2, 0, 6)
            self._pending_tool_blocks[tool_use_id] = tc_block
            self._append(tc_block)

        elif t == "tool.call_finished":
            tool_use_id = str(event.get("tool_use_id", ""))
            elapsed_ms = int(event.get("elapsed_ms") or 0)
            output = str(event.get("output") or "")
            if tool_use_id in self._pending_tool_blocks:
                tc_done = self._pending_tool_blocks.pop(tool_use_id)
                tc_done.set_result(output, elapsed_ms)

        elif t == "tool.call_failed":
            tool_use_id = str(event.get("tool_use_id", ""))
            elapsed_ms = int(event.get("elapsed_ms") or 0)
            error_msg = str(event.get("error_message") or "")
            if tool_use_id in self._pending_tool_blocks:
                tc_done = self._pending_tool_blocks.pop(tool_use_id)
                tc_done.set_result(error_msg, elapsed_ms, is_error=True)

        elif t == "run.finished":
            status = event.get("status", "")
            steps = event.get("steps", 0)
            reason = str(event.get("reason") or "")
            if reason == "cancelled":
                self._clear_pending_permissions("cancelled")
            if status == "success":
                self._append(Static(
                    f"[bold green]✓ completed[/bold green]  [dim]{steps} steps[/dim]",
                    classes="run-ok",
                ))
            else:
                detail = f"  [dim]{escape_markup(reason)}[/dim]" if reason else ""
                self._append(Static(
                    f"[bold red]✗ failed[/bold red]{detail}  [dim]{steps} steps[/dim]",
                    classes="run-err",
                ))

        elif t == "llm.model_selected":
            run_id = str(event.get("run_id", ""))
            if run_id in self._subagent_run_ids:
                return
            self._active_model = str(event.get("model") or "")
            self._active_strategy = str(event.get("strategy") or "")
            self._update_status_bar()

        elif t == "llm.usage":
            run_id = str(event.get("run_id", ""))
            raw_cost = float(event.get("cost_usd") or 0.0)
            cost_usd = raw_cost if math.isfinite(raw_cost) and raw_cost > 0 else 0.0
            self._session_cost_usd = round(self._session_cost_usd + cost_usd, 8)
            if run_id in self._subagent_run_ids:
                if cost_usd > 0:
                    self._update_status_bar()
                return
            in_tok = max(0, int(event.get("input_tokens") or 0))
            out_tok = max(0, int(event.get("output_tokens") or 0))
            cache_read = max(0, int(event.get("cache_read_input_tokens") or 0))
            cache_create = max(0, int(event.get("cache_creation_input_tokens") or 0))
            self._session_input_tokens += in_tok
            self._session_output_tokens += out_tok
            self._session_cache_read_tokens += cache_read
            self._session_cache_create_tokens += cache_create
            raw_pct = float(event.get("context_pct") or 0.0)
            pct = raw_pct if math.isfinite(raw_pct) and raw_pct > 0 else 0.0
            self._last_context_pct = pct
            ctx_bar = self._render_ctx_bar(pct)
            cost_suffix = f"  [dim]{format_cost_usd(cost_usd)}[/dim]" if cost_usd > 0 else ""
            self._append(Static(
                f"[dim]  tokens  "
                f"in={in_tok} "
                f"out={out_tok} "
                f"cache={cache_read}[/dim]"
                f"  {ctx_bar}{cost_suffix}",
                classes="usage",
            ))
            self._update_status_bar()

        elif t == "context.compacted":
            run_id = str(event.get("run_id", ""))
            orig = event.get("original_tokens", 0)
            summary = event.get("summary_tokens", 0)
            if run_id in self._subagent_run_ids:
                self._append(Static(
                    f"[dim]  ⚡ Subagent compacted  "
                    f"original≈{orig} tokens → summary={summary} tokens[/dim]",
                    classes="log-line",
                ))
                return
            self._last_context_pct = 0.0
            self._update_status_bar()
            self._append(Static(
                f"[bold cyan]⚡ Context compacted[/bold cyan]"
                f"  [dim]original≈{orig} tokens → summary={summary} tokens[/dim]",
                classes="log-line",
            ))

        elif t == "checkpoint.rewound":
            cid = escape_markup(str(event.get("checkpoint_id", "")))
            mode = escape_markup(str(event.get("mode", "both")))
            restored = event.get("restored_files") or []
            deleted = event.get("deleted_files") or []
            if mode in ("both", "conversation"):
                self._last_context_pct = 0.0
                self._update_status_bar()
            self._append(
                Static(
                    f"[bold magenta]↶ Rewound to {cid}[/bold magenta]"
                    f"  [dim]mode={mode}  restored={len(restored)}  deleted={len(deleted)}[/dim]",
                    classes="log-line",
                )
            )

        elif t == "permission.requested":
            tool_use_id = str(event.get("tool_use_id", ""))
            tool_name = str(event.get("tool_name", ""))
            param_preview = str(event.get("param_preview", ""))
            raw_params = event.get("params")
            params_dict: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
            diff_preview = build_permission_diff_preview(tool_name, params_dict)
            try:
                _focused_repr = repr(self.focused)
            except Exception:
                _focused_repr = "?"
            log.info(
                "permission.requested tool=%s id=%s  app.focused=%s",
                tool_name, tool_use_id, _focused_repr,
            )
            perm_block = PermissionBlock(
                tool_use_id, tool_name, param_preview, diff_preview=diff_preview
            )
            self._pending_permission_blocks[tool_use_id] = perm_block
            prompt = self._prompt()
            if prompt is not None:
                prompt.disabled = True
                prompt.border_title = "permission required"
            self._append(perm_block)
            if self._active_permission_select is None and not self._permission_queue:
                select = PermissionSelect(tool_use_id)
                self._active_permission_select = select
                self._mount_permission_select(select)
            else:
                self._permission_queue.append(tool_use_id)
            log.debug(
                "PermissionSelect scheduled pending=%d queued=%d",
                len(self._pending_permission_blocks),
                len(self._permission_queue),
            )

        elif t == "permission.denied":
            # 处理超时或断连等非用户交互触发的 deny（用户主动 deny 已由上层处理）
            tool_use_id = str(event.get("tool_use_id", ""))
            decision = str(event.get("decision", "denied"))
            if tool_use_id in self._pending_permission_blocks:
                perm_block = self._pending_permission_blocks.pop(tool_use_id)
                perm_block._resolve(decision)
                if tool_use_id in self._permission_queue:
                    self._permission_queue.remove(tool_use_id)
                if (
                    self._active_permission_select is not None
                    and self._active_permission_select._tool_use_id == tool_use_id
                ):
                    try:
                        self._active_permission_select.remove()
                    except Exception:
                        pass
                    self._active_permission_select = None
                    self._advance_permission_queue()

        elif t == "log.line":
            level = str(event.get("level", "INFO"))
            color = (
                "bold red"
                if level == "ERROR"
                else ("yellow" if level == "WARNING" else "dim")
            )
            src_safe = escape_markup(str(event.get("source", "")))
            msg_safe = escape_markup(str(event.get("message", "")))
            self._append(Static(
                f"[{color}]{escape_markup(level)}[/{color}]  "
                f"[dim]{src_safe}[/dim]  {msg_safe}",
                classes="log-line",
            ))


# TUI 入口：读取配置并启动 KamaTuiApp
def run(config: KamaConfig, replay_run_id: str | None = None) -> None:
    app = KamaTuiApp(config.host, config.port, replay_run_id=replay_run_id)
    app.run()
