"""GESTRA entry point (wiring only): python main.py [--no-control] [--show-video]."""

from __future__ import annotations

import argparse
import sys

from core.app import run
from core.config import ConfigError, load_config
from utils.log import setup_logging


def main() -> int:
    """Parse arguments, load config, and run the M1 HUD loop."""
    parser = argparse.ArgumentParser(description="GESTRA M1: kursor kepala + gestur + HUD")
    parser.add_argument(
        "--no-control", action="store_true", help="hanya pantau; jangan gerakkan kursor"
    )
    parser.add_argument(
        "--show-video", action="store_true", help="tampilkan video kamera di HUD (tidak disimpan)"
    )
    args = parser.parse_args()

    try:
        cfg = load_config()
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    setup_logging(cfg.log_level)
    return run(cfg, control=not args.no_control, show_video=args.show_video)


if __name__ == "__main__":
    sys.exit(main())
