from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .models import ReelCandidate


class CandidateValidationError(ValueError):
    pass


@dataclass(frozen=True)
class SlideTextLimits:
    hook_max: int = 70
    wrong_line_max: int = 95
    steal_line_max: int = 48
    read_caption_max: int = 32
    youtube_title_max: int = 90


def extract_json_from_llm_text(text: str) -> Any:
    text = text.strip()
    if not text:
        raise CandidateValidationError("Model returned empty text.")

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    # Find a JSON object/array if the model adds prose around it.
    candidates = []
    first_obj = text.find("{")
    first_arr = text.find("[")
    for idx in (first_obj, first_arr):
        if idx != -1:
            candidates.append(idx)
    if candidates and min(candidates) > 0:
        text = text[min(candidates) :].strip()
    # Trim trailing code fence or prose after final bracket.
    for closing in ("}", "]"):
        pos = text.rfind(closing)
        if pos != -1:
            try_text = text[: pos + 1]
            try:
                return json.loads(try_text)
            except json.JSONDecodeError:
                continue

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise CandidateValidationError(f"Invalid JSON from model: {exc}") from exc


def normalize_hashtags(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for tag in items:
        value = tag.strip()
        if not value:
            continue
        if not value.startswith("#"):
            value = "#" + value.lstrip("#").replace(" ", "")
        if value.lower() in seen:
            continue
        seen.add(value.lower())
        result.append(value)
    return result


def _pick(data: dict[str, Any], *keys: str, default: Any = "") -> Any:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return default


def _normalize_candidate_dict(data: dict[str, Any], *, item_count: int, read_caption_default: str) -> dict[str, Any]:
    normalized = {
        "template_id": _pick(data, "template_id", default="number_close"),
        "topic": _pick(data, "topic", default=""),
        "hook": _pick(data, "hook", "headline", default=""),
        "wrong_line": _pick(data, "wrong_line", "wrong", "wrong_example", default=""),
        "steal_line": _pick(data, "steal_line", "sub", "cta_line", default=""),
        "read_caption_text": _pick(data, "read_caption_text", default=read_caption_default),
        "item_count": _pick(data, "item_count", default=item_count),
        "items": _pick(data, "items", "lines", default=[]),
        "instagram_intro": _pick(data, "instagram_intro", default=""),
        "instagram_outro": _pick(data, "instagram_outro", default=""),
        "instagram_hashtags": _pick(data, "instagram_hashtags", "ig_hashtags", default=[]),
        "youtube_title": _pick(data, "youtube_title", "yt_title", default=""),
        "youtube_intro": _pick(data, "youtube_intro", default=""),
        "youtube_outro": _pick(data, "youtube_outro", default=""),
        "youtube_hashtags": _pick(data, "youtube_hashtags", "yt_hashtags", default=[]),
        "compliance_notes": _pick(data, "compliance_notes", default=[]),
    }
    if isinstance(normalized["items"], list):
        items = []
        for idx, item in enumerate(normalized["items"], start=1):
            if isinstance(item, dict):
                items.append(
                    {
                        "line": str(_pick(item, "line", "text", default="")).strip(),
                        "explanation": str(_pick(item, "explanation", "why_it_works", default="")).strip(),
                    }
                )
            else:
                text = str(item).strip()
                items.append({"line": text, "explanation": ""})
        normalized["items"] = items
    return normalized


def validate_candidates_payload(
    payload: Any,
    *,
    expected_count: int,
    item_count: int,
    read_caption_default: str,
    limits: SlideTextLimits | None = None,
) -> tuple[list[ReelCandidate], list[str]]:
    limits = limits or SlideTextLimits()
    if isinstance(payload, list):
        raw_candidates = payload
    elif isinstance(payload, dict):
        raw_candidates = (
            payload.get("candidates")
            or payload.get("ideas")
            or payload.get("reels")
            or payload.get("results")
        )
    else:
        raw_candidates = None

    if not isinstance(raw_candidates, list):
        raise CandidateValidationError("Expected a top-level JSON object with a `candidates` array.")
    if len(raw_candidates) != expected_count:
        raise CandidateValidationError(
            f"Expected {expected_count} candidates, got {len(raw_candidates)}."
        )

    warnings: list[str] = []
    candidates: list[ReelCandidate] = []

    for i, raw in enumerate(raw_candidates, start=1):
        if not isinstance(raw, dict):
            raise CandidateValidationError(f"Candidate {i} is not an object.")

        normalized = _normalize_candidate_dict(
            raw,
            item_count=item_count,
            read_caption_default=read_caption_default,
        )
        candidate = ReelCandidate.from_dict(normalized)

        if candidate.item_count != item_count:
            raise CandidateValidationError(
                f"Candidate {i} item_count is {candidate.item_count}, expected {item_count}."
            )
        if len(candidate.items) != item_count:
            raise CandidateValidationError(
                f"Candidate {i} has {len(candidate.items)} items, expected {item_count}."
            )
        _require_text(candidate.hook, f"Candidate {i} missing hook.")
        _require_text(candidate.wrong_line, f"Candidate {i} missing wrong_line.")
        _require_text(candidate.steal_line, f"Candidate {i} missing steal_line.")
        _require_text(candidate.instagram_intro, f"Candidate {i} missing instagram_intro.")
        _require_text(candidate.instagram_outro, f"Candidate {i} missing instagram_outro.")
        _require_text(candidate.youtube_title, f"Candidate {i} missing youtube_title.")
        _require_text(candidate.youtube_intro, f"Candidate {i} missing youtube_intro.")
        _require_text(candidate.youtube_outro, f"Candidate {i} missing youtube_outro.")

        if len(candidate.hook) > limits.hook_max:
            raise CandidateValidationError(
                f"Candidate {i} hook too long ({len(candidate.hook)}>{limits.hook_max})."
            )
        _validate_hook_semantics(candidate.hook, i)
        _validate_wrong_line_semantics(candidate.wrong_line, i)
        if len(candidate.wrong_line) > limits.wrong_line_max:
            raise CandidateValidationError(
                f"Candidate {i} wrong_line too long ({len(candidate.wrong_line)}>{limits.wrong_line_max})."
            )
        if len(candidate.steal_line) > limits.steal_line_max:
            raise CandidateValidationError(
                f"Candidate {i} steal_line too long ({len(candidate.steal_line)}>{limits.steal_line_max})."
            )
        if len(candidate.read_caption_text) > limits.read_caption_max:
            raise CandidateValidationError(
                f"Candidate {i} read_caption_text too long ({len(candidate.read_caption_text)}>{limits.read_caption_max})."
            )
        if len(candidate.youtube_title) > limits.youtube_title_max:
            warnings.append(
                f"Candidate {i} youtube_title is long ({len(candidate.youtube_title)} chars)."
            )

        candidate.instagram_hashtags = normalize_hashtags(candidate.instagram_hashtags)
        candidate.youtube_hashtags = normalize_hashtags(candidate.youtube_hashtags)

        for j, item in enumerate(candidate.items, start=1):
            _require_text(item.line, f"Candidate {i} item {j} missing line.")
            _require_text(item.explanation, f"Candidate {i} item {j} missing explanation.")

        candidates.append(candidate)

    return candidates, warnings


def validate_category_ideas_payload(payload: Any, *, expected_count: int) -> list[dict[str, str]]:
    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, dict):
        raw_items = payload.get("categories") or payload.get("category_ideas") or payload.get("ideas")
    else:
        raw_items = None

    if not isinstance(raw_items, list):
        raise CandidateValidationError("Expected a `categories` array in the JSON response.")
    if len(raw_items) != expected_count:
        raise CandidateValidationError(
            f"Expected {expected_count} categories, got {len(raw_items)}."
        )

    seen: set[str] = set()
    categories: list[dict[str, str]] = []
    for idx, raw in enumerate(raw_items, start=1):
        if isinstance(raw, str):
            category = raw.strip()
            description = ""
        elif isinstance(raw, dict):
            category = str(_pick(raw, "category", "name", "label", default="")).strip()
            description = str(_pick(raw, "description", "why", "reason", default="")).strip()
        else:
            raise CandidateValidationError(f"Category {idx} is not a string/object.")

        _require_text(category, f"Category {idx} is empty.")
        if len(category) > 80:
            raise CandidateValidationError(f"Category {idx} is too long ({len(category)} chars).")
        key = category.lower()
        if key in seen:
            raise CandidateValidationError(f"Duplicate category detected: {category}")
        seen.add(key)
        categories.append({"category": category, "description": description})
    return categories


def validate_topic_ideas_payload(payload: Any, *, expected_count: int) -> list[dict[str, str]]:
    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, dict):
        raw_items = payload.get("topics") or payload.get("topic_ideas") or payload.get("ideas")
    else:
        raw_items = None

    if not isinstance(raw_items, list):
        raise CandidateValidationError("Expected a `topics` array in the JSON response.")
    if len(raw_items) != expected_count:
        raise CandidateValidationError(
            f"Expected {expected_count} topics, got {len(raw_items)}."
        )

    seen: set[str] = set()
    topics: list[dict[str, str]] = []
    for idx, raw in enumerate(raw_items, start=1):
        if isinstance(raw, str):
            topic = raw.strip()
            reason = ""
        elif isinstance(raw, dict):
            topic = str(_pick(raw, "topic", "title", "idea", default="")).strip()
            reason = str(_pick(raw, "reason", "why", "description", default="")).strip()
        else:
            raise CandidateValidationError(f"Topic {idx} is not a string/object.")

        _require_text(topic, f"Topic {idx} is empty.")
        if len(topic) > 120:
            raise CandidateValidationError(f"Topic {idx} is too long ({len(topic)} chars).")
        key = topic.lower()
        if key in seen:
            raise CandidateValidationError(f"Duplicate topic detected: {topic}")
        seen.add(key)
        topics.append({"topic": topic, "reason": reason})
    return topics


def _require_text(value: str, message: str) -> None:
    if not value or not value.strip():
        raise CandidateValidationError(message)


def _validate_hook_semantics(hook: str, candidate_index: int) -> None:
    hook_clean = " ".join(hook.strip().split())
    if not hook_clean.lower().startswith("stop "):
        raise CandidateValidationError(
            f"Candidate {candidate_index} hook must be an anti-pattern slide line that starts with 'Stop '."
        )

    title_like_patterns = [
        r"^\d+\b",
        r"^how\s+to\b",
        r"^\d+\s*(ways?|texts?|examples?)\b",
        r"\b\d+\s+(ways?|texts?|examples?)\b",
    ]
    for pattern in title_like_patterns:
        if re.search(pattern, hook_clean, flags=re.IGNORECASE):
            raise CandidateValidationError(
                f"Candidate {candidate_index} hook looks like a list/title, not the slide anti-pattern line."
            )


def _validate_wrong_line_semantics(wrong_line: str, candidate_index: int) -> None:
    text = wrong_line.strip()
    if not text:
        return

    text_no_quotes = text.strip("\"'“”‘’").strip()
    if len(text_no_quotes.split()) < 2:
        raise CandidateValidationError(
            f"Candidate {candidate_index} wrong_line must be a literal example message, not a label."
        )

    title_like_patterns = [
        r"^\d+\b",
        r"^how\s+to\b",
        r"^\d+\s*(ways?|texts?|examples?)\b",
        r"^(best|top)\s+\d+\b",
    ]
    for pattern in title_like_patterns:
        if re.search(pattern, text_no_quotes, flags=re.IGNORECASE):
            raise CandidateValidationError(
                f"Candidate {candidate_index} wrong_line looks like a topic/title, not a literal message example."
            )


def build_retry_feedback(error: Exception) -> str:
    return (
        "The previous response failed validation.\n"
        f"Error: {error}\n"
        "Fix the issue and return only valid JSON in the required schema."
    )
