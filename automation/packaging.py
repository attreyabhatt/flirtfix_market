from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunPaths:
    root: Path
    prompts: Path
    ai: Path
    media: Path
    copy: Path


def slugify(text: str, max_len: int = 64) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = text.strip("-")
    return (text[:max_len].rstrip("-")) or "run"


def create_run_paths(output_root: Path, topic: str) -> RunPaths:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    folder = output_root / f"{timestamp}_{slugify(topic)}"
    prompts = folder / "prompts"
    ai = folder / "ai"
    media = folder / "media"
    copy = folder / "copy"
    for path in (folder, prompts, ai, media, copy):
        path.mkdir(parents=True, exist_ok=True)
    return RunPaths(root=folder, prompts=prompts, ai=ai, media=media, copy=copy)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

