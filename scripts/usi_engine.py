#!/usr/bin/env python3
"""ShogiGUI 向け USI（標準入出力）。既定は合法手モック（先頭の一手）。"""

from __future__ import annotations

import argparse

from shogi_llm.usi.engine import run_usi_loop


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="ShogiLLM-Mock", help="エンジン表示名")
    p.add_argument("--author", default="shogi-llm")
    args = p.parse_args()
    run_usi_loop(name=args.name, author=args.author)


if __name__ == "__main__":
    main()
