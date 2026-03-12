from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _resolve_prompts_dir() -> Path:
    module_dir = Path(__file__).resolve().parent
    candidates: list[Path] = [module_dir.parent / "prompts"]

    if len(module_dir.parents) >= 4:
        candidates.append(module_dir.parents[3] / "prompts")

    candidates.append(Path.cwd() / "prompts")

    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return module_dir.parent / "prompts"


PROMPTS_DIR = _resolve_prompts_dir()


def load_template(name: str) -> str:
    path = PROMPTS_DIR / name
    if not path.is_file():
        raise FileNotFoundError(
            f"Prompt template not found: {path}. Looked under prompts dir `{PROMPTS_DIR}`."
        )
    return path.read_text(encoding="utf-8")


def _render_template(template: str, mapping: dict[str, str]) -> str:
    output = template
    for key, value in mapping.items():
        output = output.replace(f"{{{{{key}}}}}", value)
    return output


def _base_system_mapping(brand_config: dict[str, Any]) -> dict[str, str]:
    return {
        "brand_name": str(brand_config.get("brand_name", "FlirtFix")),
        "product_name": str(brand_config.get("product_name", "FlirtFix")),
        "instagram_handle": str(brand_config.get("instagram_handle", "@flirtfix_app")),
        "audience_default": str(brand_config.get("audience_default", "men-focused dating tips")),
        "tone_default": str(brand_config.get("tone_default", "moderate edgy confidence, respectful")),
        "safety_rules_json": json.dumps(brand_config.get("safety_rules", {}), ensure_ascii=False, indent=2),
    }


def build_prompts(
    *,
    topic: str,
    category: str | None = None,
    candidate_count: int,
    item_count: int,
    brand_config: dict[str, Any],
    feedback: str | None = None,
) -> tuple[str, str]:
    system_template = load_template("candidate_generation_system.txt")
    user_template = load_template("candidate_generation_user.txt")

    schema_hint = {
        "candidates": [
            {
                "template_id": "number_close",
                "topic": topic,
                "hook": "string",
                "wrong_line": "string",
                "steal_line": "string",
                "read_caption_text": brand_config.get("default_read_caption_text", "(Read The Caption)"),
                "item_count": item_count,
                "items": [{"line": "string", "explanation": "string"}],
                "instagram_intro": "string",
                "instagram_outro": "string",
                "instagram_hashtags": ["#tag1", "#tag2"],
                "youtube_title": "string",
                "youtube_intro": "string",
                "youtube_outro": "string",
                "youtube_hashtags": ["#tag1", "#tag2"],
                "compliance_notes": ["string"]
            }
        ]
    }

    feedback_text = feedback.strip() if feedback else "None. This is the first attempt."
    system_prompt = _render_template(system_template, _base_system_mapping(brand_config))
    user_prompt = _render_template(
        user_template,
        {
            "topic": topic,
            "category_context": f"CATEGORY: {category}" if category else "CATEGORY: (not provided)",
            "candidate_count": str(candidate_count),
            "item_count": str(item_count),
            "read_caption_text": str(brand_config.get("default_read_caption_text", "(Read The Caption)")),
            "instagram_cta": str(brand_config.get("instagram_cta", "")),
            "youtube_cta": str(brand_config.get("youtube_cta", "")),
            "instagram_handle": str(brand_config.get("instagram_handle", "@flirtfix_app")),
            "json_schema_example": json.dumps(schema_hint, ensure_ascii=False, indent=2),
            "retry_feedback": feedback_text,
        },
    )

    return system_prompt, user_prompt


def build_category_ideation_prompts(
    *,
    category_count: int,
    brand_config: dict[str, Any],
    recent_history: dict[str, Any],
    feedback: str | None = None,
) -> tuple[str, str]:
    system_template = load_template("candidate_generation_system.txt")
    user_template = load_template("category_generation_user.txt")
    system_prompt = _render_template(system_template, _base_system_mapping(brand_config))
    user_prompt = _render_template(
        user_template,
        {
            "category_count": str(category_count),
            "recent_history_json": json.dumps(recent_history, ensure_ascii=False, indent=2),
            "retry_feedback": feedback.strip() if feedback else "None. This is the first attempt.",
        },
    )
    return system_prompt, user_prompt


def build_topic_ideation_prompts(
    *,
    category: str,
    topic_count: int,
    brand_config: dict[str, Any],
    recent_history: dict[str, Any],
    feedback: str | None = None,
) -> tuple[str, str]:
    system_template = load_template("candidate_generation_system.txt")
    user_template = load_template("topic_ideation_user.txt")
    system_prompt = _render_template(system_template, _base_system_mapping(brand_config))
    user_prompt = _render_template(
        user_template,
        {
            "category": category,
            "topic_count": str(topic_count),
            "recent_history_json": json.dumps(recent_history, ensure_ascii=False, indent=2),
            "retry_feedback": feedback.strip() if feedback else "None. This is the first attempt.",
        },
    )
    return system_prompt, user_prompt
