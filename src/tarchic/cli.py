"""Command line utilities for Tarchic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .colors import build_palette
from .theme import create_theme, save_theme


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tarchic")
    subparsers = parser.add_subparsers(dest="command", required=True)

    theme_parser = subparsers.add_parser("theme", help="Generate a JSON theme from seed colors.")
    theme_parser.add_argument("--name", required=True)
    theme_parser.add_argument("--colors", nargs="+", required=True)
    theme_parser.add_argument("--out", default=None)
    theme_parser.add_argument("--preview", action="store_true", help="Print generated palette JSON.")

    args = parser.parse_args(argv)
    if args.command == "theme":
        theme = create_theme(args.name, args.colors)
        if args.preview:
            print(json.dumps(build_palette(args.colors), indent=2))
        if args.out:
            save_theme(theme, Path(args.out))
        elif not args.preview:
            print(json.dumps(theme.to_dict(), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
