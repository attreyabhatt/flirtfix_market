"""
Create a 6-second video from `templates/slide.html` using the existing HTML->PNG pipeline.

Timeline (default):
  - First 3 seconds: caption text hidden (`.rtc`)
  - Next 3 seconds: caption text visible (original slide)

This script does not modify the source HTML. It creates temporary HTML/PNG files,
uses `html_to_reels_png.py`'s `convert()` function to render images, then builds
an MP4 via `ffmpeg`.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    from .html_to_reels_png import REELS_HEIGHT, REELS_WIDTH, convert
except ImportError:
    # Allows direct execution: `python scripts/make_caption_reveal_video.py`
    from html_to_reels_png import REELS_HEIGHT, REELS_WIDTH, convert


DEFAULT_FIRST_SECONDS = 3.0
DEFAULT_SECOND_SECONDS = 3.0
DEFAULT_FPS = 30
DEFAULT_CRF = 14
DEFAULT_PRESET = "slow"
DEFAULT_TUNE = "stillimage"
LOSSY_PIX_FMT = "yuv420p"
LOSSLESS_PIX_FMT = "rgb24"
INSTAGRAM_FPS = 30
INSTAGRAM_CRF = 12
INSTAGRAM_PRESET = "slow"
INSTAGRAM_TUNE = "stillimage"

RTC_PARAGRAPH_PATTERN = re.compile(
    r"(<p\b[^>]*class=[\"'][^\"']*\brtc\b[^\"']*[\"'][^>]*>)(.*?)(</p>)",
    re.IGNORECASE | re.DOTALL,
)


def build_no_caption_html(original_html: str) -> str:
    """
    Replace the visible contents of the `.rtc` paragraph with a non-breaking
    space so layout stays stable while the text is visually absent.
    """
    new_html, count = RTC_PARAGRAPH_PATTERN.subn(r"\1&nbsp;\3", original_html, count=1)
    if count == 0:
        raise ValueError("Could not find a `<p class=\"rtc\">...</p>` block in the HTML.")
    return new_html


def write_temp_html_without_caption(source_html: Path, dest_html: Path) -> None:
    original = source_html.read_text(encoding="utf-8")
    modified = build_no_caption_html(original)
    dest_html.write_text(modified, encoding="utf-8")


def build_video_with_ffmpeg(
    first_image: Path,
    second_image: Path,
    output_video: Path,
    first_seconds: float,
    second_seconds: float,
    fps: int,
    width: int,
    height: int,
    crf: int,
    preset: str,
    tune: str,
    lossless: bool,
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Install ffmpeg, then rerun this script."
        )

    if lossless:
        print(
            "[video] Lossless mode enabled: using libx264rgb + rgb24 + CRF 0 "
            "(large file, lower playback compatibility)."
        )

    output_video.parent.mkdir(parents=True, exist_ok=True)

    # Avoid resampling the PNGs in ffmpeg: `convert()` already renders at the
    # target size, and an unnecessary scale pass can soften the whole frame.
    filter_input_pix_fmt = LOSSLESS_PIX_FMT if lossless else "rgb24"
    filter_complex = (
        f"[0:v]setsar=1,format={filter_input_pix_fmt},setpts=PTS-STARTPTS[v0];"
        f"[1:v]setsar=1,format={filter_input_pix_fmt},setpts=PTS-STARTPTS[v1];"
        f"[v0][v1]concat=n=2:v=1:a=0[v]"
    )

    codec = "libx264rgb" if lossless else "libx264"
    output_pix_fmt = LOSSLESS_PIX_FMT if lossless else LOSSY_PIX_FMT
    effective_crf = 0 if lossless else crf

    cmd = [
        ffmpeg,
        "-y",
        "-loop",
        "1",
        "-framerate",
        str(fps),
        "-t",
        str(first_seconds),
        "-i",
        str(first_image),
        "-loop",
        "1",
        "-framerate",
        str(fps),
        "-t",
        str(second_seconds),
        "-i",
        str(second_image),
        "-filter_complex",
        filter_complex,
        "-map",
        "[v]",
        "-r",
        str(fps),
        "-c:v",
        codec,
        "-preset",
        preset,
        "-crf",
        str(effective_crf),
    ]

    if tune:
        cmd.extend(["-tune", tune])

    cmd.extend(
        [
            "-pix_fmt",
            output_pix_fmt,
            "-movflags",
            "+faststart",
            str(output_video),
        ]
    )

    print(f"[video] Running ffmpeg -> {output_video}")
    subprocess.run(cmd, check=True)
    print(f"[video] Saved: {output_video}")


def create_caption_reveal_video(
    input_html: Path,
    output_video: Path,
    width: int,
    height: int,
    first_seconds: float,
    second_seconds: float,
    fps: int,
    crf: int,
    preset: str,
    tune: str,
    lossless: bool,
) -> None:
    if not input_html.is_file():
        raise FileNotFoundError(f"Input HTML not found: {input_html}")

    with tempfile.TemporaryDirectory(prefix="caption_reveal_") as tmpdir:
        tmp = Path(tmpdir)
        hidden_html = tmp / "slide_no_caption.html"
        first_png = tmp / "frame_no_caption.png"
        second_png = tmp / "frame_with_caption.png"

        print(f"[temp] Creating temporary HTML without visible caption: {hidden_html}")
        write_temp_html_without_caption(input_html, hidden_html)

        print(f"[render] Rendering first frame ({first_seconds}s, caption hidden)")
        convert(str(hidden_html), str(first_png), width=width, height=height)

        print(f"[render] Rendering second frame ({second_seconds}s, caption visible)")
        convert(str(input_html), str(second_png), width=width, height=height)

        build_video_with_ffmpeg(
            first_image=first_png,
            second_image=second_png,
            output_video=output_video,
            first_seconds=first_seconds,
            second_seconds=second_seconds,
            fps=fps,
            width=width,
            height=height,
            crf=crf,
            preset=preset,
            tune=tune,
            lossless=lossless,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a video where the caption appears after 3 seconds."
    )
    parser.add_argument(
        "--input",
        default="templates/slide.html",
        help="Source HTML file (default: templates/slide.html)",
    )
    parser.add_argument(
        "--output", default="caption_reveal.mp4", help="Output video path (default: caption_reveal.mp4)"
    )
    parser.add_argument("--width", type=int, default=REELS_WIDTH, help=f"Render width (default: {REELS_WIDTH})")
    parser.add_argument("--height", type=int, default=REELS_HEIGHT, help=f"Render height (default: {REELS_HEIGHT})")
    parser.add_argument(
        "--first-seconds",
        type=float,
        default=DEFAULT_FIRST_SECONDS,
        help=f"Duration of the no-caption frame (default: {DEFAULT_FIRST_SECONDS})",
    )
    parser.add_argument(
        "--second-seconds",
        type=float,
        default=DEFAULT_SECOND_SECONDS,
        help=f"Duration of the caption-visible frame (default: {DEFAULT_SECOND_SECONDS})",
    )
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help=f"Output video FPS (default: {DEFAULT_FPS})")
    parser.add_argument(
        "--crf",
        type=int,
        default=DEFAULT_CRF,
        help=f"x264 CRF quality (lower is better, larger file). Default: {DEFAULT_CRF}",
    )
    parser.add_argument(
        "--preset",
        default=DEFAULT_PRESET,
        help=f"x264 preset (e.g. veryfast, medium, slow). Default: {DEFAULT_PRESET}",
    )
    parser.add_argument("--tune", default=DEFAULT_TUNE, help=f"x264 tune (default: {DEFAULT_TUNE})")
    parser.add_argument(
        "--lossless",
        action="store_true",
        help=(
            "Use a lossless master export (libx264rgb + rgb24 + CRF 0). "
            "Much larger file and lower compatibility than standard MP4 exports."
        ),
    )
    parser.add_argument(
        "--instagram",
        action="store_true",
        help=(
            "Apply recommended Instagram upload settings "
            f"(fps={INSTAGRAM_FPS}, crf={INSTAGRAM_CRF}, "
            f"preset={INSTAGRAM_PRESET}, tune={INSTAGRAM_TUNE})."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        if args.instagram and args.lossless:
            raise ValueError("`--instagram` cannot be combined with `--lossless`.")

        if args.instagram:
            args.fps = INSTAGRAM_FPS
            args.crf = INSTAGRAM_CRF
            args.preset = INSTAGRAM_PRESET
            args.tune = INSTAGRAM_TUNE
            print(
                "[preset] Applied Instagram settings: "
                f"fps={args.fps}, crf={args.crf}, preset={args.preset}, tune={args.tune}"
            )

        create_caption_reveal_video(
            input_html=Path(args.input).resolve(),
            output_video=Path(args.output).resolve(),
            width=args.width,
            height=args.height,
            first_seconds=args.first_seconds,
            second_seconds=args.second_seconds,
            fps=args.fps,
            crf=args.crf,
            preset=args.preset,
            tune=args.tune,
            lossless=args.lossless,
        )
    except subprocess.CalledProcessError as exc:
        print(f"[error] Command failed with exit code {exc.returncode}", file=sys.stderr)
        return exc.returncode
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
