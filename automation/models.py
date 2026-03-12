from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ReelItem:
    line: str
    explanation: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReelItem":
        return cls(
            line=str(data.get("line", "")).strip(),
            explanation=str(data.get("explanation", "")).strip(),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReelCandidate:
    template_id: str
    topic: str
    hook: str
    wrong_line: str
    steal_line: str
    read_caption_text: str
    item_count: int
    items: list[ReelItem] = field(default_factory=list)
    instagram_intro: str = ""
    instagram_outro: str = ""
    instagram_hashtags: list[str] = field(default_factory=list)
    youtube_title: str = ""
    youtube_intro: str = ""
    youtube_outro: str = ""
    youtube_hashtags: list[str] = field(default_factory=list)
    compliance_notes: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReelCandidate":
        items = [ReelItem.from_dict(x) for x in (data.get("items") or [])]
        return cls(
            template_id=str(data.get("template_id", "number_close")).strip() or "number_close",
            topic=str(data.get("topic", "")).strip(),
            hook=str(data.get("hook", "")).strip(),
            wrong_line=str(data.get("wrong_line", "")).strip(),
            steal_line=str(data.get("steal_line", "")).strip(),
            read_caption_text=str(data.get("read_caption_text", "")).strip(),
            item_count=int(data.get("item_count", len(items) or 0)),
            items=items,
            instagram_intro=str(data.get("instagram_intro", "")).strip(),
            instagram_outro=str(data.get("instagram_outro", "")).strip(),
            instagram_hashtags=[str(x).strip() for x in (data.get("instagram_hashtags") or []) if str(x).strip()],
            youtube_title=str(data.get("youtube_title", "")).strip(),
            youtube_intro=str(data.get("youtube_intro", "")).strip(),
            youtube_outro=str(data.get("youtube_outro", "")).strip(),
            youtube_hashtags=[str(x).strip() for x in (data.get("youtube_hashtags") or []) if str(x).strip()],
            compliance_notes=[str(x).strip() for x in (data.get("compliance_notes") or []) if str(x).strip()],
        )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["items"] = [item.to_dict() for item in self.items]
        return result
