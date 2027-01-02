#!/usr/bin/env python3
"""Standalone CLI entrypoint to verify all MI210 portfolio receipts & claims in < 2s on CPU."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mi210_longctx.verify_receipts import main


if __name__ == "__main__":
    raise SystemExit(main())
