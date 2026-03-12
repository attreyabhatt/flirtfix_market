from __future__ import annotations

from pathlib import Path


def render_png(*, html_path: Path, png_path: Path) -> None:
    from scripts.html_to_reels_png import REELS_HEIGHT, REELS_WIDTH, convert

    convert(str(html_path), str(png_path), width=REELS_WIDTH, height=REELS_HEIGHT)


def render_instagram_reel(*, html_path: Path, mp4_path: Path) -> None:
    from scripts.make_caption_reveal_video import (
        INSTAGRAM_CRF,
        INSTAGRAM_FPS,
        INSTAGRAM_PRESET,
        INSTAGRAM_TUNE,
        create_caption_reveal_video,
    )
    from scripts.html_to_reels_png import REELS_HEIGHT, REELS_WIDTH

    create_caption_reveal_video(
        input_html=html_path,
        output_video=mp4_path,
        width=REELS_WIDTH,
        height=REELS_HEIGHT,
        first_seconds=3.0,
        second_seconds=3.0,
        fps=INSTAGRAM_FPS,
        crf=INSTAGRAM_CRF,
        preset=INSTAGRAM_PRESET,
        tune=INSTAGRAM_TUNE,
        lossless=False,
    )
