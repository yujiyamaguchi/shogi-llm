#!/usr/bin/env python3
"""やねうら王形式の定跡（.db）を学習用 JSONL に変換する。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from shogi_llm.book.pipeline import load_book_and_convert, write_jsonl


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("book", type=Path, help=".db ファイルのパス")
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data/processed/book.jsonl"),
        help="出力 JSONL",
    )
    ap.add_argument(
        "--policy",
        choices=["shortest_moves", "all_paths"],
        default="shortest_moves",
        help="トランスポジション方針（all_paths はデータ量が爆発しうる）",
    )
    ap.add_argument(
        "--all-lines",
        action="store_true",
        help="各局面の先頭行だけでなく、ブロック内の全行を出力する",
    )
    ap.add_argument(
        "--log-every-blocks",
        type=int,
        default=None,
        metavar="N",
        help="パース進捗ログを N ブロックごとに出す（未指定時はライブラリ既定）",
    )
    args = ap.parse_args()

    recs = load_book_and_convert(
        args.book,
        only_best_line=not args.all_lines,
        policy=args.policy,
        parse_log_every_blocks=args.log_every_blocks,
    )
    write_jsonl(args.output, recs)
    print(f"{len(recs)} 件を {args.output.resolve()} に書き出しました")


if __name__ == "__main__":
    main()
