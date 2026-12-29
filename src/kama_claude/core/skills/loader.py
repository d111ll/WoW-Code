from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Skill:
    name: str
    description: str
    system_prompt_template: str
    allowed_tools: list[str] = field(default_factory=list)


_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


# 校验候选技能文件在规范化后仍严格位于对应技能目录内，防符号链接逃逸与符号链接环
def _is_within_dir(candidate: Path, base_dir: Path) -> bool:
    try:
        resolved_base = base_dir.resolve()
        resolved_candidate = candidate.resolve()
        return resolved_candidate.is_relative_to(resolved_base)
    except (OSError, RuntimeError):
        return False


# 解析 Markdown skill 文件，提取 frontmatter 和正文 system prompt
def _parse_skill_file(path: Path) -> Skill:
    text = path.read_text(encoding="utf-8")
    name = path.stem
    description = ""
    allowed_tools: list[str] = []
    body = text

    m = _FRONTMATTER_RE.match(text)
    if m:
        front = m.group(1)
        body = text[m.end():]
        lines = front.splitlines()
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            if stripped.startswith("name:"):
                name = stripped[len("name:"):].strip().strip('"').strip("'")
            elif stripped.startswith("description:"):
                val = stripped[len("description:"):].strip().strip('"').strip("'")
                # YAML 块标量：> (折叠) 或 | (保留换行)，后续缩进行是内容
                if val in (">", "|"):
                    fold = val == ">"
                    parts: list[str] = []
                    i += 1
                    while i < len(lines) and (
                        lines[i].startswith(" ") or lines[i].startswith("\t")
                    ):
                        parts.append(lines[i].strip())
                        i += 1
                    description = (" ".join(parts) if fold else "\n".join(parts)).strip()
                    continue
                else:
                    description = val
            elif stripped.startswith("allowed_tools:"):
                pass
            elif stripped.startswith("- "):
                allowed_tools.append(stripped[2:].strip())
            i += 1

    return Skill(
        name=name,
        description=description,
        system_prompt_template=body.strip(),
        allowed_tools=allowed_tools,
    )


# 按三级优先级（项目本地 > 用户全局 > 内建）查找并解析 skill
class SkillLoader:
    _BUILTIN_DIR = Path(__file__).parent / "builtin"

    # 返回按优先级从高到低排列的三级技能目录
    def _tier_dirs(self) -> list[Path]:
        return [
            Path(".kama/skills"),
            Path("~/.kama/skills").expanduser(),
            self._BUILTIN_DIR,
        ]

    # 遍历单个技能目录内所有合法且未逃逸的 Markdown 技能文件
    def _iter_skill_files(self, base_dir: Path) -> list[Path]:
        if not base_dir.exists():
            return []
        files: list[Path] = []
        for pattern in ("*.md", "*/SKILL.md"):
            for candidate in sorted(base_dir.glob(pattern)):
                if _is_within_dir(candidate, base_dir):
                    files.append(candidate)
        return files

    # 按三层优先级逐层查找技能：每层内支持直达文件名与 frontmatter name 覆盖，且拦截至目录外符号链接
    def resolve(self, name: str) -> Skill | None:
        cleaned = name.strip()
        if (
            not cleaned
            or cleaned in (".", "..")
            or any(ch in cleaned for ch in ("/", "\\", ":", "\x00"))
        ):
            return None

        for base_dir in self._tier_dirs():
            if not base_dir.exists():
                continue
            # 1. 同层快速直达同名文件（若 frontmatter name 匹配则直接命中）
            for direct in (base_dir / f"{cleaned}.md", base_dir / cleaned / "SKILL.md"):
                if direct.exists() and _is_within_dir(direct, base_dir):
                    try:
                        parsed = _parse_skill_file(direct)
                        if parsed.name == cleaned:
                            return parsed
                    except Exception:
                        pass
            # 2. 同层扫描 frontmatter name 覆盖（确保本地别名文件覆盖低优先级内建技能）
            for candidate in self._iter_skill_files(base_dir):
                try:
                    parsed = _parse_skill_file(candidate)
                    if parsed.name == cleaned:
                        return parsed
                except Exception:
                    continue
        return None

    # 返回候选路径列表，同时支持扁平文件（name.md）和目录式（name/SKILL.md）两种格式
    def _search_paths(self, name: str) -> list[Path]:
        paths: list[Path] = []
        for d in self._tier_dirs():
            paths.append(d / f"{name}.md")
            paths.append(d / name / "SKILL.md")
        return paths

    # 列出所有可用 skill 名称（内建 + 用户全局 + 项目本地，去重后以项目本地覆盖为准）
    def list_all(self) -> list[str]:
        return [skill.name for skill in self.list_all_skills()]

    # 列出所有可用 Skill 对象（含描述），项目本地覆盖同名内建，且拦截越界符号链接
    def list_all_skills(self) -> list[Skill]:
        seen: dict[str, Skill] = {}
        for base_dir in reversed(self._tier_dirs()):
            for candidate in self._iter_skill_files(base_dir):
                try:
                    skill = _parse_skill_file(candidate)
                    seen[skill.name] = skill
                except Exception:
                    pass
        return list(seen.values())

    # 将 $ARGUMENTS 替换为用户传入的参数字符串
    def render_prompt(self, skill: Skill, arguments: str) -> str:
        return skill.system_prompt_template.replace("$ARGUMENTS", arguments)
