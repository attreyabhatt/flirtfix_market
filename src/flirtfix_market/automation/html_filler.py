from __future__ import annotations

import html
import re
from pathlib import Path

from .models import ReelCandidate


class HtmlFillError(RuntimeError):
    pass


H1_PATTERN = re.compile(r"(<h1\b[^>]*>)(.*?)(</h1>)", re.IGNORECASE | re.DOTALL)
CLASS_P_PATTERN_TEMPLATE = r'(<p\b[^>]*class=(["\'])[^"\']*\b{cls}\b[^"\']*\2[^>]*>)(.*?)(</p>)'
READ_CAPTION_INLINE_PATTERN = re.compile(
    r"\s*[\-–—:|]?\s*\(?\s*read\s+the\s+caption\s*\)?\s*",
    re.IGNORECASE,
)


def _replace_first(pattern: re.Pattern[str], html_text: str, new_text: str, label: str) -> str:
    escaped = html.escape(new_text, quote=False)

    def _repl(match: re.Match[str]) -> str:
        # Patterns in this module are structured as:
        #   group 1 = opening tag
        #   last group = closing tag
        # Some patterns include extra internal capture groups (e.g. class quote char),
        # so we must not hardcode the closing tag group index.
        closing_tag = match.group(match.re.groups)
        return f"{match.group(1)}{escaped}{closing_tag}"

    updated, count = pattern.subn(_repl, html_text, count=1)
    if count == 0:
        raise HtmlFillError(f"Could not find expected element for {label}.")
    return updated


def _class_p_pattern(class_name: str) -> re.Pattern[str]:
    return re.compile(
        CLASS_P_PATTERN_TEMPLATE.format(cls=re.escape(class_name)),
        re.IGNORECASE | re.DOTALL,
    )


def _ensure_present(pattern: re.Pattern[str], html_text: str, label: str) -> None:
    if not pattern.search(html_text):
        raise HtmlFillError(f"Could not find expected element for {label}.")


def normalize_slide_text(candidate: ReelCandidate) -> dict[str, str]:
    wrong = candidate.wrong_line.strip()
    if wrong and not (wrong.startswith('"') and wrong.endswith('"')):
        wrong = f'"{wrong}"'
    steal_line = candidate.steal_line.strip()
    # `Read The Caption` is rendered separately in the `.rtc` line.
    # If the model includes it in `steal_line`, remove it to avoid duplicates.
    steal_line = READ_CAPTION_INLINE_PATTERN.sub(" ", steal_line).strip()
    steal_line = re.sub(r"\s{2,}", " ", steal_line).strip()
    steal_line = re.sub(r"\s+([.!?,])", r"\1", steal_line)
    return {
        "hook": candidate.hook.strip(),
        "wrong_line": wrong,
        "steal_line": steal_line,
        "read_caption_text": candidate.read_caption_text.strip(),
    }


def fill_slide_template(
    *,
    template_path: Path,
    output_path: Path,
    candidate: ReelCandidate,
) -> None:
    html_text = template_path.read_text(encoding="utf-8")
    texts = normalize_slide_text(candidate)

    html_text = _replace_first(H1_PATTERN, html_text, texts["hook"], "h1")
    html_text = _replace_first(_class_p_pattern("quote"), html_text, texts["wrong_line"], ".quote")
    # Keep `.sub` text exactly as authored in the HTML template (same approach as `.rtc`).
    _ensure_present(_class_p_pattern("sub"), html_text, ".sub")
    # Keep `.rtc` text exactly as authored in the HTML template; only assert it exists.
    _ensure_present(_class_p_pattern("rtc"), html_text, ".rtc")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_text, encoding="utf-8")
