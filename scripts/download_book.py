#!/usr/bin/env python3
"""やねうら王リリースの定跡アーカイブ（.7z または生 .db）を取得し、必要なら展開する。"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

DEFAULT_BOOK_URL = (
    "https://github.com/yaneurao/YaneuraOu/releases/download/"
    "new_petabook233/new_petabook_20250505c.7z"
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "url",
        nargs="?",
        default=DEFAULT_BOOK_URL,
        help="取得 URL（省略時: 公式 new_petabook .7z）",
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="保存先パス（省略時: data/raw/<ファイル名>）",
    )
    p.add_argument(
        "--no-extract",
        action="store_true",
        help="7z の場合でも展開しない（ダウンロードのみ）",
    )
    args = p.parse_args()
    out = args.output
    if out is None:
        out = Path("data/raw") / Path(args.url).name
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"ダウンロード中: {args.url}")
    urllib.request.urlretrieve(args.url, out)
    print(f"保存: {out.resolve()}")

    if out.suffix.lower() == ".7z" and not args.no_extract:
        import py7zr  # noqa: PLC0415

        extract_root = out.parent / out.stem
        extract_root.mkdir(parents=True, exist_ok=True)
        print(f"展開先: {extract_root.resolve()}")
        with py7zr.SevenZipFile(out, mode="r") as archive:
            archive.extractall(path=extract_root)
        db_files = sorted(extract_root.rglob("*.db"))
        if db_files:
            print("見つかった .db ファイル:")
            for f in db_files:
                print(f"  {f.resolve()}")
        else:
            print("警告: 展開先に .db が見つかりませんでした。手動で確認してください。")


if __name__ == "__main__":
    main()
