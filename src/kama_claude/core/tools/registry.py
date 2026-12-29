from __future__ import annotations

from kama_claude.core.tools.base import BaseTool


class ToolRegistry:
    # 初始化工具注册表，维护已激活工具与延迟加载工具两个分区
    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._deferred_tools: dict[str, BaseTool] = {}

    # 注册工具；deferred=True 时仅登记在延迟池中，待按需激活后才暴露给 LLM
    def register(self, tool: BaseTool, *, deferred: bool = False) -> None:
        if deferred:
            self._tools.pop(tool.name, None)
            self._deferred_tools[tool.name] = tool
        else:
            self._deferred_tools.pop(tool.name, None)
            self._tools[tool.name] = tool

    # 按名称查找已激活工具，不存在或尚未激活时返回 None
    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    # 判断指定工具是否处于延迟未激活状态
    def is_deferred(self, name: str) -> bool:
        return name in self._deferred_tools

    # 将指定延迟工具激活并移入已激活表；已激活工具直接返回，未知工具返回 None
    def activate(self, name: str) -> BaseTool | None:
        if name in self._tools:
            return self._tools[name]
        tool = self._deferred_tools.pop(name, None)
        if tool is not None:
            self._tools[name] = tool
        return tool

    # 返回当前所有已激活工具实例列表
    def active_tools(self) -> list[BaseTool]:
        return list(self._tools.values())

    # 返回当前所有延迟未激活工具实例列表
    def deferred_tools(self) -> list[BaseTool]:
        return list(self._deferred_tools.values())

    # 返回所有已激活工具的 Anthropic 格式 schema 列表
    def tool_schemas(self) -> list[dict[str, object]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in self._tools.values()
        ]
