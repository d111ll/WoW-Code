from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from kama_claude.core.skills.loader import SkillLoader
from kama_claude.core.tools.base import BaseTool, ToolResult


class LoadSkillParams(BaseModel):
    name: str
    arguments: str = ""


class LoadSkillTool(BaseTool):
    idempotent = True
    read_only = True
    name = "load_skill"
    description = (
        "Load the full instructions for an available skill by name when the user's task "
        "matches a skill listed in Available Skills."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Name of the skill to load (e.g. 'review', 'init', 'summarize')",
            },
            "arguments": {
                "type": "string",
                "description": "Optional arguments to substitute for $ARGUMENTS in the skill.",
            },
        },
        "required": ["name"],
    }
    params_model = LoadSkillParams

    # 初始化按需技能加载工具，复用或注入 SkillLoader
    def __init__(self, loader: SkillLoader | None = None) -> None:
        self._loader = loader or SkillLoader()

    # 按技能名安全加载并渲染完整 SKILL.md 指令，未知或非法名返回结构化错误
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        p = LoadSkillParams.model_validate(params)
        skill_name = p.name.strip()
        if (
            not skill_name
            or skill_name in (".", "..")
            or any(ch in skill_name for ch in ("/", "\\", ":", "\x00"))
        ):
            return ToolResult(
                content=f"Invalid skill name: {p.name!r}",
                is_error=True,
                error_type="validation_error",
            )
        all_skills = self._loader.list_all_skills()
        skill = next((s for s in all_skills if s.name == skill_name), None)
        if skill is None:
            skill = self._loader.resolve(skill_name)
        if skill is None:
            available = ", ".join(s.name for s in all_skills) or "(none)"
            return ToolResult(
                content=f"Unknown skill '{skill_name}'. Available skills: {available}",
                is_error=True,
                error_type="not_found",
            )
        rendered = self._loader.render_prompt(skill, p.arguments)
        header_lines = [f"# Skill: {skill.name}"]
        if skill.description:
            header_lines.append(f"Description: {skill.description}")
        if skill.allowed_tools:
            header_lines.append("Recommended tools: " + ", ".join(skill.allowed_tools))
        return ToolResult(content="\n".join(header_lines) + "\n\n" + rendered)
