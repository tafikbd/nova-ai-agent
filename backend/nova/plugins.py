import json
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

ROOT = Path(__file__).resolve().parents[2]
SKILLS_DIR = ROOT / "skills"
PLUGIN_DIR = ROOT / "plugins"
NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


class PluginManifest(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str = Field(min_length=1, max_length=64)
    version: str = Field(min_length=1, max_length=40)
    description: str = Field(min_length=1, max_length=2000)
    permissions: list[str] = Field(default_factory=list)
    skills: str | None = None
    mcpServers: str | None = None
    hooks: str | None = None
    tools: list[dict] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def safe_name(cls, value: str) -> str:
        if not NAME_PATTERN.fullmatch(value):
            raise ValueError("name must be lowercase kebab-case")
        return value

    @field_validator("skills", "mcpServers", "hooks")
    @classmethod
    def safe_relative_path(cls, value: str | None) -> str | None:
        normalized = value.replace("\\", "/") if value is not None else None
        if normalized is not None and (normalized.startswith("/") or ".." in Path(normalized).parts):
            raise ValueError("plugin component paths must be relative and cannot traverse directories")
        return value


def validate_manifest(raw: dict) -> dict:
    if len(json.dumps(raw, ensure_ascii=False)) > 1_000_000:
        raise ValueError("Plugin manifest exceeds 1 MB")
    try:
        return PluginManifest.model_validate(raw).model_dump(mode="json", exclude_none=True)
    except ValidationError as exc:
        raise ValueError(exc.errors(include_input=False)) from exc


def validate_skill_package(skills: list[dict]) -> list[dict]:
    if len(skills) > 50:
        raise ValueError("Plugin package can include at most 50 skills")
    validated = []
    for skill in skills:
        name, description, instructions = skill.get("name"), skill.get("description", ""), skill.get("instructions")
        if not isinstance(name, str) or not NAME_PATTERN.fullmatch(name) or len(name) > 100:
            raise ValueError("Each bundled skill requires a lowercase kebab-case name")
        if not isinstance(description, str) or len(description) > 2000:
            raise ValueError(f"Skill {name} has an invalid description")
        if not isinstance(instructions, str) or not instructions.strip() or len(instructions) > 30000:
            raise ValueError(f"Skill {name} requires non-empty instructions up to 30000 characters")
        validated.append({**skill, "name": name, "description": description, "instructions": instructions})
    return validated
def _parse_skill(path: Path) -> dict | None:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return None
    _, frontmatter, body = text.split("---\n", 2)
    fields = {}
    for line in frontmatter.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip()] = value.strip().strip("\"'")
    if not fields.get("name") or not fields.get("description"):
        return None
    return {
        "name": fields["name"],
        "description": fields["description"],
        "instructions": body.strip(),
        "path": str(path.relative_to(ROOT)),
    }


def discover_skills() -> list[dict]:
    skills = []
    paths = list(SKILLS_DIR.glob("*/SKILL.md")) if SKILLS_DIR.exists() else []
    paths.extend(PLUGIN_DIR.glob("*/skills/*/SKILL.md") if PLUGIN_DIR.exists() else [])
    seen = set()
    for path in sorted(paths):
        skill = _parse_skill(path)
        if skill and skill["name"] not in seen:
            skills.append(skill)
            seen.add(skill["name"])
    return skills


def discover_bundled_plugins() -> list[dict]:
    items = []
    for path in sorted(PLUGIN_DIR.glob("*/.codex-plugin/plugin.json")) if PLUGIN_DIR.exists() else []:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            manifest = validate_manifest(raw)
            items.append({"manifest": manifest, "trusted": True, "source": str(path.relative_to(ROOT))})
        except (OSError, ValueError, json.JSONDecodeError):
            items.append(
                {
                    "manifest": {"name": path.parents[1].name},
                    "trusted": False,
                    "source": str(path.relative_to(ROOT)),
                    "error": "Bundled plugin manifest is invalid or unreadable",
                }
            )
    return items
