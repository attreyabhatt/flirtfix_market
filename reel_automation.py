from __future__ import annotations

import sys
from pathlib import Path


def _bootstrap_src_on_path() -> None:
    repo_root = Path(__file__).resolve().parent
    src_dir = repo_root / "src"
    src_str = str(src_dir)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)


_bootstrap_src_on_path()

from flirtfix_market.cli.reel_automation import main


if __name__ == "__main__":
    raise SystemExit(main())
