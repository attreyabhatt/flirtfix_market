"""
html_to_reels_png.py
--------------------
Converts an HTML file to a 1080x1920 Instagram Reels PNG.

Features:
  - Embeds Google Fonts (Cormorant Garamond, Montserrat, Bebas Neue) locally
    via @fontsource npm packages — no internet required at render time.
  - Replaces stacked blur text-shadows with a single tight pixel-based shadow
    to avoid smudging.
  - Renders with Playwright/Chromium at native Reels resolution.

Requirements:
    pip install playwright pillow
    python -m playwright install chromium
    npm install @fontsource/cormorant-garamond @fontsource/montserrat @fontsource/bebas-neue

Usage:
    python scripts/html_to_reels_png.py input.html output.png

    # Or import and call directly:
    from scripts.html_to_reels_png import convert
    convert("input.html", "output.png")
"""

import argparse
import base64
import os
import re
import subprocess
import sys
import tempfile


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Width x Height for Instagram Reels
REELS_WIDTH = 1080
REELS_HEIGHT = 1920

# Fonts to embed: (npm package name, font-family CSS name, list of (filename, style, weight))
FONTS_CONFIG = [
    (
        "@fontsource/cormorant-garamond",
        "Cormorant Garamond",
        [
            ("cormorant-garamond-latin-300-normal.woff2",  "normal", 300),
            ("cormorant-garamond-latin-300-italic.woff2",  "italic", 300),
            ("cormorant-garamond-latin-600-normal.woff2",  "normal", 600),
        ],
    ),
    (
        "@fontsource/montserrat",
        "Montserrat",
        [
            ("montserrat-latin-200-normal.woff2", "normal", 200),
            ("montserrat-latin-400-normal.woff2", "normal", 400),
            ("montserrat-latin-600-normal.woff2", "normal", 600),
        ],
    ),
    (
        "@fontsource/bebas-neue",
        "Bebas Neue",
        [
            ("bebas-neue-latin-400-normal.woff2", "normal", 400),
        ],
    ),
]

# Text-shadow substitutions: (old pattern regex, replacement)
# Replaces stacked/blurry em-based shadows with a single tight px shadow.
SHADOW_SUBSTITUTIONS = [
    (
        # Matches the specific stacked glow keyframes from this template
        r"0%\s*,\s*100%\s*\{text-shadow:[^}]+\}(\s*)50%\s*\{text-shadow:[^}]+\}",
        r"0%,100%{text-shadow:0 0 4px rgba(212,175,55,0.6);}\g<1>50%{text-shadow:0 0 8px rgba(212,175,55,0.9);}",
    ),
]


# ---------------------------------------------------------------------------
# Step 1: Install npm font packages if missing
# ---------------------------------------------------------------------------

def ensure_fonts_installed(npm_packages: list[str], install_dir: str) -> str:
    """
    Installs @fontsource npm packages into `install_dir` if not already present.
    Returns the path to the node_modules directory.
    """
    node_modules = os.path.join(install_dir, "node_modules")

    missing = [
        pkg for pkg in npm_packages
        if not os.path.isdir(os.path.join(node_modules, pkg))
    ]

    if missing:
        print(f"[fonts] Installing missing npm packages: {missing}")
        subprocess.run(
            ["npm", "install"] + missing,
            cwd=install_dir,
            check=True,
            capture_output=True,
        )
    else:
        print("[fonts] All font packages already installed.")

    return node_modules


# ---------------------------------------------------------------------------
# Step 2: Build embedded @font-face CSS
# ---------------------------------------------------------------------------

def build_font_face_css(node_modules: str, fonts_config: list) -> str:
    """
    Reads woff2 font files from node_modules, base64-encodes them,
    and returns a CSS string of @font-face declarations.
    """
    css_blocks = []

    for package, family, variants in fonts_config:
        files_dir = os.path.join(node_modules, package, "files")

        for filename, style, weight in variants:
            font_path = os.path.join(files_dir, filename)

            if not os.path.isfile(font_path):
                print(f"[fonts] WARNING: Font file not found: {font_path}")
                continue

            with open(font_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")

            css_blocks.append(
                f"@font-face {{\n"
                f"  font-family: '{family}';\n"
                f"  font-style: {style};\n"
                f"  font-weight: {weight};\n"
                f"  src: url('data:font/woff2;base64,{b64}') format('woff2');\n"
                f"}}"
            )
            print(f"[fonts] Embedded: {family} {weight} {style}")

    return "\n".join(css_blocks)


# ---------------------------------------------------------------------------
# Step 3: Patch the HTML
# ---------------------------------------------------------------------------

def patch_html(html: str, font_face_css: str, shadow_subs: list) -> str:
    """
    Patches an HTML string by:
      1. Removing Google Fonts @import statements.
      2. Injecting embedded @font-face CSS.
      3. Replacing stacked text-shadows with clean single-layer shadows.
    """
    # Remove Google Fonts @import
    html = re.sub(
        r"@import\s+url\(['\"]?https://fonts\.googleapis\.com[^)]*['\"]?\)\s*;?\s*",
        "",
        html,
    )

    # Inject embedded fonts right after the opening <style> tag
    html = html.replace("<style>", f"<style>\n{font_face_css}\n", 1)

    # Clean up text-shadows
    for pattern, replacement in shadow_subs:
        html = re.sub(pattern, replacement, html)

    return html


# ---------------------------------------------------------------------------
# Step 4: Render with Playwright
# ---------------------------------------------------------------------------

def render_html_to_png(html: str, output_path: str, width: int, height: int) -> None:
    """
    Renders an HTML string to a PNG file at the specified dimensions
    using Playwright's Chromium.
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        sys.exit(
            "[render] ERROR: playwright is not installed.\n"
            "Run: pip install playwright && python -m playwright install chromium"
        )

    print(f"[render] Launching Chromium at {width}x{height}...")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": height})
        page.set_content(html, wait_until="networkidle")
        page.wait_for_timeout(2000)  # Allow fonts/animations to settle
        page.screenshot(
            path=output_path,
            full_page=False,
            clip={"x": 0, "y": 0, "width": width, "height": height},
        )
        browser.close()

    print(f"[render] Saved: {output_path} ({os.path.getsize(output_path):,} bytes)")


# ---------------------------------------------------------------------------
# Main conversion function
# ---------------------------------------------------------------------------

def convert(
    input_html: str,
    output_png: str,
    width: int = REELS_WIDTH,
    height: int = REELS_HEIGHT,
    fonts_config: list = FONTS_CONFIG,
    shadow_subs: list = SHADOW_SUBSTITUTIONS,
    npm_install_dir: str = None,
) -> None:
    """
    Full pipeline: HTML file → patched HTML → rendered PNG.

    Args:
        input_html:      Path to the source HTML file.
        output_png:      Path to write the output PNG.
        width:           Output width in pixels (default 1080).
        height:          Output height in pixels (default 1920).
        fonts_config:    Font embedding config (see FONTS_CONFIG).
        shadow_subs:     Text-shadow substitution rules (see SHADOW_SUBSTITUTIONS).
        npm_install_dir: Directory to install npm packages into.
                         Defaults to a temp directory, or reuses if already installed.
    """
    # Resolve npm install directory
    if npm_install_dir is None:
        # Default: same directory as this script
        npm_install_dir = os.path.dirname(os.path.abspath(__file__))

    # Collect npm package names
    npm_packages = [pkg for pkg, _, _ in fonts_config]

    # Step 1: Ensure fonts are installed
    node_modules = ensure_fonts_installed(npm_packages, npm_install_dir)

    # Step 2: Build embedded font CSS
    font_face_css = build_font_face_css(node_modules, fonts_config)

    # Step 3: Read and patch the HTML
    print(f"[html] Reading: {input_html}")
    with open(input_html, encoding="utf-8") as f:
        html = f.read()

    patched_html = patch_html(html, font_face_css, shadow_subs)

    # Step 4: Render to PNG
    render_html_to_png(patched_html, output_png, width, height)

    print(f"\n✅ Done! Output: {output_png}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert an HTML slide to a 1080x1920 Instagram Reels PNG."
    )
    parser.add_argument("input",  help="Path to the input HTML file")
    parser.add_argument("output", help="Path to the output PNG file")
    parser.add_argument("--width",  type=int, default=REELS_WIDTH,  help="Output width  (default: 1080)")
    parser.add_argument("--height", type=int, default=REELS_HEIGHT, help="Output height (default: 1920)")
    parser.add_argument("--npm-dir", default=None,
                        help="Directory to install npm font packages into (default: script directory)")

    args = parser.parse_args()

    convert(
        input_html=args.input,
        output_png=args.output,
        width=args.width,
        height=args.height,
        npm_install_dir=args.npm_dir,
    )
