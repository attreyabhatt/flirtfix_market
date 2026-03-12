"""
End-to-end FlirtFix reel generation CLI (v1).

Workflow:
1) Generate 3 AI content candidates from a topic (Gemini)
2) Let user choose one
3) Fill `templates/slide.html`
4) Render PNG + 6s reel video
5) Export IG + YouTube copy files
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from flirtfix_market.automation.gemini_client import GeminiClient, GeminiError
from flirtfix_market.automation.html_filler import HtmlFillError, fill_slide_template
from flirtfix_market.automation.models import ReelCandidate
from flirtfix_market.automation.packaging import RunPaths, create_run_paths, write_json, write_text
from flirtfix_market.automation.prompt_builder import (
    build_category_ideation_prompts,
    build_prompts,
    build_topic_ideation_prompts,
)
from flirtfix_market.automation.validators import (
    CandidateValidationError,
    build_retry_feedback,
    extract_json_from_llm_text,
    validate_category_ideas_payload,
    validate_candidates_payload,
    validate_topic_ideas_payload,
)


DEFAULT_PRO_MODEL = "gemini-3.1-pro-preview"
DEFAULT_DEBUG_FLASH_MODEL = "gemini-3-flash-preview"
GEMINI_DEBUG_FLASH_ENV = "GEMINI_DEBUG_FLASH"
DEFAULT_CANDIDATE_COUNT = 3
DEFAULT_CATEGORY_COUNT = 5
DEFAULT_TOPIC_IDEA_COUNT = 5
DEFAULT_HISTORY_WINDOW = 50
DEFAULT_HISTORY_STORE = ".flirtfix/history.json"
MAX_HISTORY_STORE_ITEMS = 1000
DEFAULT_ITEM_COUNT = 10
DEFAULT_TEMPLATE = "number_close"


def zero_token_usage() -> dict[str, int]:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "total_tokens": 0,
    }


def token_usage_from_response_json(response_json: dict[str, Any] | None) -> dict[str, int]:
    if not isinstance(response_json, dict):
        return zero_token_usage()
    usage = response_json.get("usageMetadata")
    if not isinstance(usage, dict):
        return zero_token_usage()

    input_tokens = int(usage.get("promptTokenCount") or 0)
    output_tokens = int(usage.get("candidatesTokenCount") or 0)
    thinking_tokens = int(usage.get("thoughtsTokenCount") or 0)

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thinking_tokens": thinking_tokens,
        "total_tokens": input_tokens + output_tokens + thinking_tokens,
    }


def add_token_usage(target: dict[str, int], usage: dict[str, Any] | None) -> None:
    if not isinstance(usage, dict):
        return
    target["input_tokens"] += int(usage.get("input_tokens") or 0)
    target["output_tokens"] += int(usage.get("output_tokens") or 0)
    target["thinking_tokens"] += int(usage.get("thinking_tokens") or 0)
    target["total_tokens"] += int(usage.get("total_tokens") or 0)


def load_dotenv_file(env_path: Path) -> None:
    """
    Minimal .env loader (no external dependency).

    - Ignores blank lines and comments
    - Supports `KEY=value` and `export KEY=value`
    - Does not overwrite already-set environment variables
    """
    if not env_path.is_file():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue

        value = value.strip()
        if (
            len(value) >= 2
            and ((value[0] == value[-1] == '"') or (value[0] == value[-1] == "'"))
        ):
            value = value[1:-1]
        os.environ[key] = value


def env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on", "y"}


def resolve_default_model_from_env() -> str:
    if env_flag(GEMINI_DEBUG_FLASH_ENV, default=False):
        return DEFAULT_DEBUG_FLASH_MODEL
    return DEFAULT_PRO_MODEL


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate FlirtFix reel packages end-to-end.")
    parser.add_argument(
        "--topic",
        required=False,
        help="Topic/angle for the reel. If omitted, AI will ideate categories/topics first.",
    )
    parser.add_argument(
        "--category",
        default=None,
        help="Optional category bucket (skip AI category ideation and ideate topics inside this category).",
    )
    parser.add_argument(
        "--input-html",
        default="templates/slide.html",
        help="Path to the reel slide HTML template (default: templates/slide.html)",
    )
    parser.add_argument(
        "--brand-config",
        default="config/brand_config.json",
        help="Path to brand config JSON (default: config/brand_config.json)",
    )
    parser.add_argument(
        "--output-root",
        default="outputs",
        help="Root output folder for generated run packages (default: outputs)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Gemini model override. If omitted, uses .env flag "
            f"{GEMINI_DEBUG_FLASH_ENV} to choose between "
            f"`{DEFAULT_DEBUG_FLASH_MODEL}` and `{DEFAULT_PRO_MODEL}`."
        ),
    )
    parser.add_argument(
        "--count",
        type=int,
        default=DEFAULT_CANDIDATE_COUNT,
        help=f"Number of candidates to generate (default: {DEFAULT_CANDIDATE_COUNT})",
    )
    parser.add_argument(
        "--category-count",
        type=int,
        default=DEFAULT_CATEGORY_COUNT,
        help=f"Number of AI-generated categories when --topic is omitted (default: {DEFAULT_CATEGORY_COUNT})",
    )
    parser.add_argument(
        "--topic-idea-count",
        type=int,
        default=DEFAULT_TOPIC_IDEA_COUNT,
        help=f"Number of AI-generated topics in the chosen category (default: {DEFAULT_TOPIC_IDEA_COUNT})",
    )
    parser.add_argument(
        "--history-window",
        type=int,
        default=DEFAULT_HISTORY_WINDOW,
        help=f"Number of recent runs to consider for repeat avoidance (default: {DEFAULT_HISTORY_WINDOW})",
    )
    parser.add_argument(
        "--history-store",
        default=DEFAULT_HISTORY_STORE,
        help=(
            "Persistent history JSON path used for repeat avoidance across runs "
            f"(default: {DEFAULT_HISTORY_STORE})"
        ),
    )
    parser.add_argument(
        "--item-count",
        type=int,
        default=DEFAULT_ITEM_COUNT,
        help=f"Numbered content items per candidate (default: {DEFAULT_ITEM_COUNT})",
    )
    parser.add_argument(
        "--template",
        default=DEFAULT_TEMPLATE,
        help=f"Template id (v1 supports only `{DEFAULT_TEMPLATE}`)",
    )
    parser.add_argument(
        "--select",
        type=int,
        default=None,
        help="Preselect candidate number (1-based) and skip interactive prompt",
    )
    parser.add_argument(
        "--select-category",
        type=int,
        default=None,
        help="Preselect AI-generated category number (1-based)",
    )
    parser.add_argument(
        "--select-topic",
        type=int,
        default=None,
        help="Preselect AI-generated topic number (1-based)",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help=(
            "Fully unattended mode: auto-select generated category/topic/candidate "
            "(defaults to the first option unless --select-* overrides are provided)."
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.9,
        help="Gemini temperature (default: 0.9)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Retries for invalid model output / API issues (default: 2)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate/select/fill/export copy but skip PNG/video rendering",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Alias for --dry-run",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print extra debug details",
    )
    return parser.parse_args()


def load_brand_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Brand config not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Brand config must be a JSON object.")
    return data


def print_candidate_summaries(candidates: list[ReelCandidate]) -> None:
    print("\nGenerated candidates:")
    for idx, c in enumerate(candidates, start=1):
        print(f"\n[{idx}] Hook: {c.hook}")
        print(f"    Wrong: {c.wrong_line}")
        print(f"    Sub:   {c.steal_line}")
        print(f"    YT:    {c.youtube_title}")


def print_category_summaries(categories: list[dict[str, str]]) -> None:
    print("\nGenerated categories:")
    for idx, item in enumerate(categories, start=1):
        print(f"\n[{idx}] {item['category']}")
        desc = item.get("description", "").strip()
        if desc:
            print(f"    {desc}")


def print_topic_summaries(topics: list[dict[str, str]], category: str) -> None:
    print(f"\nGenerated topics in category: {category}")
    for idx, item in enumerate(topics, start=1):
        print(f"\n[{idx}] {item['topic']}")
        reason = item.get("reason", "").strip()
        if reason:
            print(f"    {reason}")


def choose_index(
    *,
    count: int,
    preselected: int | None,
    prompt_label: str,
    arg_name: str,
    auto: bool = False,
) -> int:
    if preselected is not None:
        if not (1 <= preselected <= count):
            raise ValueError(f"{arg_name} must be between 1 and {count}.")
        return preselected - 1

    if auto:
        idx = 0
        print(f"[auto] Selected {prompt_label} {idx + 1}/{count}")
        return idx

    if not sys.stdin.isatty():
        raise RuntimeError(f"No interactive terminal detected. Use {arg_name} <n> or --auto.")

    while True:
        raw = input(f"\nChoose {prompt_label} (1-{count}): ").strip()
        if not raw:
            continue
        if raw.isdigit():
            value = int(raw)
            if 1 <= value <= count:
                return value - 1
        print("Invalid selection. Try again.")


def choose_candidate(
    candidates: list[ReelCandidate], preselected: int | None, *, auto: bool = False
) -> tuple[int, ReelCandidate]:
    idx = choose_index(
        count=len(candidates),
        preselected=preselected,
        prompt_label="candidate",
        arg_name="--select",
        auto=auto,
    )
    return idx, candidates[idx]


def choose_category(
    categories: list[dict[str, str]], preselected: int | None, *, auto: bool = False
) -> tuple[int, dict[str, str]]:
    idx = choose_index(
        count=len(categories),
        preselected=preselected,
        prompt_label="category",
        arg_name="--select-category",
        auto=auto,
    )
    return idx, categories[idx]


def choose_topic(
    topics: list[dict[str, str]], preselected: int | None, *, auto: bool = False
) -> tuple[int, dict[str, str]]:
    idx = choose_index(
        count=len(topics),
        preselected=preselected,
        prompt_label="topic",
        arg_name="--select-topic",
        auto=auto,
    )
    return idx, topics[idx]


def _normalize_history_values(raw_values: Any) -> list[str]:
    if not isinstance(raw_values, list):
        return []
    values: list[str] = []
    for value in raw_values:
        text = str(value).strip()
        if text:
            values.append(text)
    return values


def _dedupe_case_insensitive(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = value.casefold()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(value)
    return deduped


def _prepend_unique(items: list[str], value: str, *, limit: int) -> list[str]:
    value = value.strip()
    if not value:
        return items[:limit]

    merged: list[str] = [value]
    seen: set[str] = {value.casefold()}
    for item in items:
        key = item.casefold()
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
        if len(merged) >= limit:
            break
    return merged


def _prepend_unique_many(items: list[str], values: list[str], *, limit: int) -> list[str]:
    merged = items[:]
    for value in reversed(values):
        merged = _prepend_unique(merged, value, limit=limit)
    return merged


def load_history_store(history_store_path: Path) -> dict[str, list[str]]:
    if not history_store_path.is_file():
        return {"topics": [], "categories": []}

    try:
        payload = json.loads(history_store_path.read_text(encoding="utf-8"))
    except Exception:
        return {"topics": [], "categories": []}
    if not isinstance(payload, dict):
        return {"topics": [], "categories": []}

    topics_raw = payload.get("topics")
    if topics_raw is None:
        topics_raw = payload.get("recent_topics")
    categories_raw = payload.get("categories")
    if categories_raw is None:
        categories_raw = payload.get("recent_categories")

    return {
        "topics": _dedupe_case_insensitive(_normalize_history_values(topics_raw)),
        "categories": _dedupe_case_insensitive(_normalize_history_values(categories_raw)),
    }


def write_history_store(history_store_path: Path, *, topics: list[str], categories: list[str]) -> None:
    payload = {
        "version": 1,
        "updated_at_unix": int(time.time()),
        "topics": topics[:MAX_HISTORY_STORE_ITEMS],
        "categories": categories[:MAX_HISTORY_STORE_ITEMS],
    }
    write_json(history_store_path, payload)


def merge_recent_history_into_store(
    history_store_path: Path,
    *,
    recent_history: dict[str, list[str]],
) -> dict[str, list[str]]:
    stored = load_history_store(history_store_path)
    merged_topics = _prepend_unique_many(
        stored["topics"],
        _normalize_history_values(recent_history.get("recent_topics", [])),
        limit=MAX_HISTORY_STORE_ITEMS,
    )
    merged_categories = _prepend_unique_many(
        stored["categories"],
        _normalize_history_values(recent_history.get("recent_categories", [])),
        limit=MAX_HISTORY_STORE_ITEMS,
    )
    write_history_store(history_store_path, topics=merged_topics, categories=merged_categories)
    return {"topics": merged_topics, "categories": merged_categories}


def append_history_entry(
    history_store_path: Path,
    *,
    topic: str,
    category: str | None,
) -> dict[str, list[str]]:
    stored = load_history_store(history_store_path)
    topics = _prepend_unique(stored["topics"], topic, limit=MAX_HISTORY_STORE_ITEMS)
    categories = stored["categories"]
    if category:
        categories = _prepend_unique(categories, category, limit=MAX_HISTORY_STORE_ITEMS)
    write_history_store(history_store_path, topics=topics, categories=categories)
    return {"topics": topics, "categories": categories}


def load_recent_history(
    output_root: Path,
    *,
    history_window: int,
    history_store_path: Path | None = None,
) -> dict[str, list[str]]:
    if history_window <= 0:
        return {"recent_topics": [], "recent_categories": []}

    topics: list[str] = []
    categories: list[str] = []
    seen_topics: set[str] = set()
    seen_categories: set[str] = set()

    if history_store_path is not None:
        stored = load_history_store(history_store_path)
        for topic in stored["topics"]:
            key = topic.casefold()
            if key in seen_topics:
                continue
            seen_topics.add(key)
            topics.append(topic)
            if len(topics) >= history_window:
                break
        for category in stored["categories"]:
            key = category.casefold()
            if key in seen_categories:
                continue
            seen_categories.add(key)
            categories.append(category)
            if len(categories) >= history_window:
                break

    if output_root.exists() and (len(topics) < history_window or len(categories) < history_window):
        manifest_paths = sorted(
            output_root.rglob("manifest.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        for manifest_path in manifest_paths:
            try:
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue

            topic = str(payload.get("topic", "")).strip()
            category = str(payload.get("category", "")).strip()
            if topic:
                key = topic.casefold()
                if key not in seen_topics:
                    seen_topics.add(key)
                    topics.append(topic)
            if category:
                key = category.casefold()
                if key not in seen_categories:
                    seen_categories.add(key)
                    categories.append(category)

            if len(topics) >= history_window and len(categories) >= history_window:
                break

    return {
        "recent_topics": topics[:history_window],
        "recent_categories": categories[:history_window],
    }


def _clean_multiline_block(text: str) -> str:
    lines = [line.rstrip() for line in text.splitlines()]
    cleaned: list[str] = []
    previous_blank = False
    for line in lines:
        line = line.strip()
        if not line:
            if not previous_blank and cleaned:
                cleaned.append("")
            previous_blank = True
            continue
        cleaned.append(line)
        previous_blank = False
    return "\n".join(cleaned).strip()


def _format_items_body(candidate: ReelCandidate) -> str:
    blocks: list[str] = []
    for idx, item in enumerate(candidate.items, start=1):
        line = item.line.strip().strip('"')
        explanation = item.explanation.strip()
        item_lines = [f"{idx}.", "", f"\"{line}\""]
        if explanation:
            item_lines.append(f"({explanation})")
        blocks.append("\n".join(item_lines).strip())
    return "\n\n".join(blocks).strip()


def format_ig_caption(candidate: ReelCandidate, brand_config: dict[str, Any]) -> tuple[str, str]:
    hashtags_line = " ".join(candidate.instagram_hashtags).strip()
    save_header = str(brand_config.get("ig_save_header", "SAVE THIS POST FOR LATER")).strip()
    outro = _clean_multiline_block(candidate.instagram_outro or str(brand_config.get("instagram_cta", "")))
    items_body = _format_items_body(candidate)

    sections = [section for section in [save_header, items_body, outro] if section]
    caption = "\n\n".join(sections).strip()
    if hashtags_line:
        caption = f"{caption}\n\n{hashtags_line}".strip()
    return caption, hashtags_line


def format_yt_description(candidate: ReelCandidate, brand_config: dict[str, Any]) -> tuple[str, str]:
    hashtags_line = " ".join(candidate.youtube_hashtags).strip()
    save_header = str(brand_config.get("yt_save_header", "SAVE THIS POST FOR LATER")).strip()
    outro = _clean_multiline_block(candidate.youtube_outro or str(brand_config.get("youtube_cta", "")))
    items_body = _format_items_body(candidate)

    sections = [section for section in [save_header, items_body, outro] if section]
    description = "\n\n".join(sections).strip()
    if hashtags_line:
        description = f"{description}\n\n{hashtags_line}".strip()
    return description, hashtags_line


def build_summary_text(
    *,
    category: str | None,
    topic: str,
    selected_index: int,
    candidate: ReelCandidate,
    run_paths: RunPaths,
    dry_run: bool,
) -> str:
    lines = [
        "FlirtFix Reel Generation Summary",
        "==============================",
        f"Category: {category or '(not tracked)'}",
        f"Topic: {topic}",
        f"Selected candidate: {selected_index + 1}",
        f"Hook: {candidate.hook}",
        f"Wrong line: {candidate.wrong_line}",
        f"Steal line: {candidate.steal_line}",
        f"Run folder: {run_paths.root}",
        f"Dry run: {dry_run}",
        "",
        "Files",
        "-----",
        f"Candidates JSON: {run_paths.ai / 'candidates.json'}",
        f"Selected candidate JSON: {run_paths.ai / 'selected_candidate.json'}",
        f"Filled HTML: {run_paths.media / 'slide_filled.html'}",
        f"PNG: {run_paths.media / 'slide.png'}",
        f"Video: {run_paths.media / 'reel_instagram.mp4'}",
        f"IG Caption: {run_paths.copy / 'ig_caption.txt'}",
        f"YT Title: {run_paths.copy / 'yt_title.txt'}",
        f"YT Description: {run_paths.copy / 'yt_description.txt'}",
    ]
    return "\n".join(lines)


def generate_candidates(
    *,
    client: GeminiClient,
    topic: str,
    category: str | None,
    candidate_count: int,
    item_count: int,
    brand_config: dict[str, Any],
    run_paths: RunPaths,
    temperature: float,
    max_retries: int,
    verbose: bool,
) -> tuple[list[ReelCandidate], list[str], dict[str, Any]]:
    feedback: str | None = None
    last_error: Exception | None = None
    attempt_records: list[dict[str, Any]] = []
    token_usage = zero_token_usage()

    for attempt in range(1, max_retries + 2):
        system_prompt, user_prompt = build_prompts(
            topic=topic,
            category=category,
            candidate_count=candidate_count,
            item_count=item_count,
            brand_config=brand_config,
            feedback=feedback,
        )

        write_text(run_paths.prompts / f"attempt_{attempt:02d}_system_prompt.txt", system_prompt)
        write_text(run_paths.prompts / f"attempt_{attempt:02d}_user_prompt.txt", user_prompt)

        if verbose:
            print(f"[ai] Attempt {attempt}: calling Gemini model `{client.model}`")

        try:
            response = client.generate_text(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
            )
            add_token_usage(token_usage, token_usage_from_response_json(response.response_json))
            raw_text = response.text
            write_text(run_paths.ai / f"attempt_{attempt:02d}_raw_response.txt", raw_text)
            write_json(run_paths.ai / f"attempt_{attempt:02d}_response.json", response.response_json)

            parsed = extract_json_from_llm_text(raw_text)
            candidates, warnings = validate_candidates_payload(
                parsed,
                expected_count=candidate_count,
                item_count=item_count,
                read_caption_default=str(brand_config.get("default_read_caption_text", "(Read The Caption)")),
            )

            meta = {
                "attempt": attempt,
                "prompt_files": {
                    "system": str(run_paths.prompts / f"attempt_{attempt:02d}_system_prompt.txt"),
                    "user": str(run_paths.prompts / f"attempt_{attempt:02d}_user_prompt.txt"),
                },
                "response_files": {
                    "raw_text": str(run_paths.ai / f"attempt_{attempt:02d}_raw_response.txt"),
                    "json": str(run_paths.ai / f"attempt_{attempt:02d}_response.json"),
                },
                "token_usage": token_usage,
            }
            write_text(run_paths.ai / "raw_response.txt", raw_text)
            write_json(run_paths.ai / "response.json", response.response_json)
            return candidates, warnings, meta

        except (GeminiError, CandidateValidationError, json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            attempt_record = {"attempt": attempt, "error": str(exc)}
            attempt_records.append(attempt_record)
            write_json(run_paths.ai / "attempt_errors.json", attempt_records)
            if attempt > max_retries:
                break
            feedback = build_retry_feedback(exc)
            if verbose:
                print(f"[ai] Attempt {attempt} failed: {exc}")
                print("[ai] Retrying with validation feedback...")
            time.sleep(min(2 * attempt, 5))

    raise RuntimeError(f"Failed to generate valid candidates after retries. Last error: {last_error}")


def generate_categories(
    *,
    client: GeminiClient,
    category_count: int,
    brand_config: dict[str, Any],
    recent_history: dict[str, list[str]],
    temperature: float,
    max_retries: int,
    verbose: bool,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    feedback: str | None = None
    last_error: Exception | None = None
    attempt_logs: list[dict[str, Any]] = []

    for attempt in range(1, max_retries + 2):
        system_prompt, user_prompt = build_category_ideation_prompts(
            category_count=category_count,
            brand_config=brand_config,
            recent_history=recent_history,
            feedback=feedback,
        )

        if verbose:
            print(f"[ai] Category ideation attempt {attempt}: calling Gemini model `{client.model}`")

        attempt_log: dict[str, Any] = {
            "attempt": attempt,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        }

        try:
            response = client.generate_text(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
            )
            raw_text = response.text
            attempt_log.update(
                {
                    "raw_text": raw_text,
                    "response_json": response.response_json,
                    "token_usage": token_usage_from_response_json(response.response_json),
                }
            )
            parsed = extract_json_from_llm_text(raw_text)
            categories = validate_category_ideas_payload(parsed, expected_count=category_count)

            attempt_log.update({"error": None})
            attempt_logs.append(attempt_log)
            return categories, attempt_logs
        except (GeminiError, CandidateValidationError, json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            attempt_log.update({"error": str(exc)})
            attempt_logs.append(attempt_log)
            if attempt > max_retries:
                break
            feedback = build_retry_feedback(exc)
            if verbose:
                print(f"[ai] Category ideation attempt {attempt} failed: {exc}")
                print("[ai] Retrying category ideation with validation feedback...")
            time.sleep(min(2 * attempt, 5))

    raise RuntimeError(f"Failed to generate valid categories after retries. Last error: {last_error}")


def generate_topics_for_category(
    *,
    client: GeminiClient,
    category: str,
    topic_count: int,
    brand_config: dict[str, Any],
    recent_history: dict[str, list[str]],
    temperature: float,
    max_retries: int,
    verbose: bool,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    feedback: str | None = None
    last_error: Exception | None = None
    attempt_logs: list[dict[str, Any]] = []

    for attempt in range(1, max_retries + 2):
        system_prompt, user_prompt = build_topic_ideation_prompts(
            category=category,
            topic_count=topic_count,
            brand_config=brand_config,
            recent_history=recent_history,
            feedback=feedback,
        )

        if verbose:
            print(f"[ai] Topic ideation attempt {attempt}: calling Gemini model `{client.model}`")

        attempt_log: dict[str, Any] = {
            "attempt": attempt,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "category": category,
        }

        try:
            response = client.generate_text(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
            )
            raw_text = response.text
            attempt_log.update(
                {
                    "raw_text": raw_text,
                    "response_json": response.response_json,
                    "token_usage": token_usage_from_response_json(response.response_json),
                }
            )
            parsed = extract_json_from_llm_text(raw_text)
            topics = validate_topic_ideas_payload(parsed, expected_count=topic_count)

            attempt_log.update({"error": None})
            attempt_logs.append(attempt_log)
            return topics, attempt_logs
        except (GeminiError, CandidateValidationError, json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            attempt_log.update({"error": str(exc)})
            attempt_logs.append(attempt_log)
            if attempt > max_retries:
                break
            feedback = build_retry_feedback(exc)
            if verbose:
                print(f"[ai] Topic ideation attempt {attempt} failed: {exc}")
                print("[ai] Retrying topic ideation with validation feedback...")
            time.sleep(min(2 * attempt, 5))

    raise RuntimeError(f"Failed to generate valid topics after retries. Last error: {last_error}")


def persist_ideation_logs(run_paths: RunPaths, prefix: str, attempts: list[dict[str, Any]]) -> dict[str, Any]:
    file_refs: dict[str, Any] = {"attempts": []}
    for log in attempts:
        attempt = int(log.get("attempt", 0))
        attempt_ref: dict[str, Any] = {"attempt": attempt}

        system_path = run_paths.prompts / f"{prefix}_attempt_{attempt:02d}_system_prompt.txt"
        user_path = run_paths.prompts / f"{prefix}_attempt_{attempt:02d}_user_prompt.txt"
        write_text(system_path, str(log.get("system_prompt", "")))
        write_text(user_path, str(log.get("user_prompt", "")))
        attempt_ref["system_prompt"] = str(system_path)
        attempt_ref["user_prompt"] = str(user_path)

        if "raw_text" in log:
            raw_path = run_paths.ai / f"{prefix}_attempt_{attempt:02d}_raw_response.txt"
            write_text(raw_path, str(log.get("raw_text", "")))
            attempt_ref["raw_response"] = str(raw_path)

        if "response_json" in log:
            resp_path = run_paths.ai / f"{prefix}_attempt_{attempt:02d}_response.json"
            write_json(resp_path, log.get("response_json"))
            attempt_ref["response_json"] = str(resp_path)

        if log.get("error"):
            attempt_ref["error"] = str(log["error"])

        file_refs["attempts"].append(attempt_ref)

    return file_refs


def write_copy_outputs(
    run_paths: RunPaths, candidate: ReelCandidate, brand_config: dict[str, Any]
) -> dict[str, str]:
    ig_caption, ig_hashtags = format_ig_caption(candidate, brand_config)
    yt_description, yt_hashtags = format_yt_description(candidate, brand_config)

    files = {
        "ig_caption": str(run_paths.copy / "ig_caption.txt"),
        "ig_hashtags": str(run_paths.copy / "ig_hashtags.txt"),
        "yt_title": str(run_paths.copy / "yt_title.txt"),
        "yt_description": str(run_paths.copy / "yt_description.txt"),
        "yt_hashtags": str(run_paths.copy / "yt_hashtags.txt"),
    }
    write_text(Path(files["ig_caption"]), ig_caption + "\n")
    write_text(Path(files["ig_hashtags"]), ig_hashtags + "\n")
    write_text(Path(files["yt_title"]), candidate.youtube_title.strip() + "\n")
    write_text(Path(files["yt_description"]), yt_description + "\n")
    write_text(Path(files["yt_hashtags"]), yt_hashtags + "\n")
    return files


def main() -> int:
    args = parse_args()
    args.dry_run = bool(args.dry_run or args.no_render)

    # Auto-load local .env so GEMINI_API_KEY can be stored in the project root.
    load_dotenv_file(Path(__file__).resolve().with_name(".env"))
    if not args.model:
        args.model = resolve_default_model_from_env()

    if args.template != DEFAULT_TEMPLATE:
        print(f"[error] v1 only supports --template {DEFAULT_TEMPLATE}", file=sys.stderr)
        return 2
    if args.count < 1:
        print("[error] --count must be >= 1", file=sys.stderr)
        return 2
    if args.category_count < 1:
        print("[error] --category-count must be >= 1", file=sys.stderr)
        return 2
    if args.topic_idea_count < 1:
        print("[error] --topic-idea-count must be >= 1", file=sys.stderr)
        return 2
    if args.history_window < 0:
        print("[error] --history-window must be >= 0", file=sys.stderr)
        return 2
    if args.item_count < 1:
        print("[error] --item-count must be >= 1", file=sys.stderr)
        return 2

    input_html = Path(args.input_html).resolve()
    if not input_html.is_file():
        print(f"[error] HTML template not found: {input_html}", file=sys.stderr)
        return 2

    brand_config_path = Path(args.brand_config).resolve()
    output_root = Path(args.output_root).resolve()
    history_store_path = Path(args.history_store).resolve()

    run_paths: RunPaths | None = None
    try:
        brand_config = load_brand_config(brand_config_path)
        client = GeminiClient(model=args.model)
        recent_history = load_recent_history(
            output_root,
            history_window=args.history_window,
            history_store_path=history_store_path,
        )
        try:
            merge_recent_history_into_store(history_store_path, recent_history=recent_history)
        except Exception as exc:
            print(f"[warn] Failed to sync history store `{history_store_path}`: {exc}", file=sys.stderr)

        chosen_category: str | None = args.category.strip() if args.category else None
        chosen_topic: str | None = args.topic.strip() if args.topic else None
        category_ideation_attempts: list[dict[str, Any]] = []
        topic_ideation_attempts: list[dict[str, Any]] = []
        category_options: list[dict[str, str]] = []
        topic_options: list[dict[str, str]] = []
        selected_category_index: int | None = None
        selected_topic_index: int | None = None
        category_source = "manual" if chosen_category else "ai"
        topic_source = "manual" if chosen_topic else "ai"

        if not chosen_topic:
            if not chosen_category:
                category_options, category_ideation_attempts = generate_categories(
                    client=client,
                    category_count=args.category_count,
                    brand_config=brand_config,
                    recent_history=recent_history,
                    temperature=args.temperature,
                    max_retries=args.max_retries,
                    verbose=args.verbose,
                )
                print_category_summaries(category_options)
                selected_category_index, selected_category = choose_category(
                    category_options, args.select_category, auto=args.auto
                )
                chosen_category = selected_category["category"]
            else:
                if args.verbose:
                    print(f"[ai] Skipping category ideation, using provided category: {chosen_category}")

            topic_options, topic_ideation_attempts = generate_topics_for_category(
                client=client,
                category=chosen_category,
                topic_count=args.topic_idea_count,
                brand_config=brand_config,
                recent_history=recent_history,
                temperature=args.temperature,
                max_retries=args.max_retries,
                verbose=args.verbose,
            )
            print_topic_summaries(topic_options, chosen_category)
            selected_topic_index, selected_topic = choose_topic(
                topic_options, args.select_topic, auto=args.auto
            )
            chosen_topic = selected_topic["topic"]

        if not chosen_topic:
            raise RuntimeError("No topic available after ideation.")

        run_paths = create_run_paths(output_root, chosen_topic)
        write_text(run_paths.root / "topic.txt", chosen_topic + "\n")
        if chosen_category:
            write_text(run_paths.root / "category.txt", chosen_category + "\n")
        write_json(run_paths.root / "brand_config_snapshot.json", brand_config)

        ideation_files: dict[str, Any] = {}
        if category_ideation_attempts:
            ideation_files["category_generation"] = persist_ideation_logs(
                run_paths, "category_ideation", category_ideation_attempts
            )
            write_json(run_paths.ai / "category_ideas.json", {"categories": category_options})
            if selected_category_index is not None:
                write_json(
                    run_paths.ai / "selected_category.json",
                    {
                        "selected_index": selected_category_index,
                        "selected_number": selected_category_index + 1,
                        "selected_category": chosen_category,
                    },
                )
        if topic_ideation_attempts:
            ideation_files["topic_generation"] = persist_ideation_logs(
                run_paths, "topic_ideation", topic_ideation_attempts
            )
            write_json(run_paths.ai / "topic_ideas.json", {"topics": topic_options, "category": chosen_category})
            if selected_topic_index is not None:
                write_json(
                    run_paths.ai / "selected_topic.json",
                    {
                        "selected_index": selected_topic_index,
                        "selected_number": selected_topic_index + 1,
                        "selected_topic": chosen_topic,
                        "category": chosen_category,
                    },
                )

        candidates, warnings, generation_meta = generate_candidates(
            client=client,
            topic=chosen_topic,
            category=chosen_category,
            candidate_count=args.count,
            item_count=args.item_count,
            brand_config=brand_config,
            run_paths=run_paths,
            temperature=args.temperature,
            max_retries=args.max_retries,
            verbose=args.verbose,
        )
        write_json(run_paths.ai / "candidates.json", {"candidates": [c.to_dict() for c in candidates]})

        print_candidate_summaries(candidates)
        selected_index, selected = choose_candidate(candidates, args.select, auto=args.auto)
        # `.rtc` is a fixed template line, not AI-generated content.
        selected.read_caption_text = str(
            brand_config.get("default_read_caption_text", "(Read The Caption)")
        )
        write_json(run_paths.ai / "selected_candidate.json", selected.to_dict())

        filled_html = run_paths.media / "slide_filled.html"
        fill_slide_template(template_path=input_html, output_path=filled_html, candidate=selected)

        media_files = {
            "filled_html": str(filled_html),
            "png": str(run_paths.media / "slide.png"),
            "video": str(run_paths.media / "reel_instagram.mp4"),
        }
        if not args.dry_run:
            if args.verbose:
                print("[render] Rendering PNG and Instagram-ready reel video...")
            from flirtfix_market.automation.renderer import render_instagram_reel, render_png

            render_png(html_path=filled_html, png_path=Path(media_files["png"]))
            render_instagram_reel(html_path=filled_html, mp4_path=Path(media_files["video"]))
        else:
            print("[render] Dry run enabled: skipping PNG/video render.")

        copy_files = write_copy_outputs(run_paths, selected, brand_config)

        manifest = {
            "category": chosen_category,
            "topic": chosen_topic,
            "template": args.template,
            "model": args.model,
            "history_store": str(history_store_path),
            "category_count": args.category_count,
            "topic_idea_count": args.topic_idea_count,
            "history_window": args.history_window,
            "candidate_count": args.count,
            "item_count": args.item_count,
            "selected_candidate_index": selected_index,
            "selected_candidate_number": selected_index + 1,
            "selected_category_index": selected_category_index,
            "selected_topic_index": selected_topic_index,
            "topic_source": topic_source,
            "category_source": category_source if chosen_category else None,
            "auto_mode": args.auto,
            "dry_run": args.dry_run,
            "warnings": warnings,
            "inputs": {
                "input_html": str(input_html),
                "brand_config": str(brand_config_path),
            },
            "ideation": {
                "recent_history_counts": {
                    "topics": len(recent_history.get("recent_topics", [])),
                    "categories": len(recent_history.get("recent_categories", [])),
                },
                "recent_history_preview": {
                    "topics": recent_history.get("recent_topics", [])[:10],
                    "categories": recent_history.get("recent_categories", [])[:10],
                },
                "files": ideation_files,
            },
            "generation": generation_meta,
            "files": {
                "run_root": str(run_paths.root),
                "topic_file": str(run_paths.root / "topic.txt"),
                "category_file": str(run_paths.root / "category.txt") if chosen_category else None,
                "ai_candidates": str(run_paths.ai / "candidates.json"),
                "ai_selected_candidate": str(run_paths.ai / "selected_candidate.json"),
                "media": media_files,
                "copy": copy_files,
            },
        }
        total_token_usage = zero_token_usage()
        add_token_usage(total_token_usage, generation_meta.get("token_usage"))
        for attempt in category_ideation_attempts:
            add_token_usage(total_token_usage, attempt.get("token_usage"))
        for attempt in topic_ideation_attempts:
            add_token_usage(total_token_usage, attempt.get("token_usage"))
        manifest["token_usage"] = total_token_usage
        write_json(run_paths.root / "manifest.json", manifest)
        try:
            append_history_entry(
                history_store_path,
                topic=chosen_topic,
                category=chosen_category,
            )
        except Exception as exc:
            print(f"[warn] Failed to persist history store `{history_store_path}`: {exc}", file=sys.stderr)
        write_text(
            run_paths.root / "summary.txt",
            build_summary_text(
                category=chosen_category,
                topic=chosen_topic,
                selected_index=selected_index,
                candidate=selected,
                run_paths=run_paths,
                dry_run=args.dry_run,
            )
            + "\n",
        )

        print(f"\n[done] Run package created: {run_paths.root}")
        print(f"[done] Selected candidate: {selected_index + 1}")
        print(
            "[done] Tokens used: "
            f"input={total_token_usage['input_tokens']} + "
            f"output={total_token_usage['output_tokens']} + "
            f"thinking={total_token_usage['thinking_tokens']} "
            f"= total={total_token_usage['total_tokens']}"
        )
        if warnings:
            print("[warn] Warnings:")
            for w in warnings:
                print(f"  - {w}")
        return 0

    except (FileNotFoundError, ValueError, GeminiError, CandidateValidationError, HtmlFillError, RuntimeError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        if run_paths is not None:
            try:
                write_text(run_paths.root / "error.txt", str(exc) + "\n")
            except Exception:
                pass
        return 1
    except KeyboardInterrupt:
        print("\n[error] Cancelled by user.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
