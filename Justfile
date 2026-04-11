# just がインストールされている場合のショートカット（uv run と同等）
# 使用例: just download-book

set shell := ["bash", "-eu", "-o", "pipefail", "-c"]

default:
	just --list

# 既定 URL の new_petabook .7z を取得して展開
download-book:
	uv run python scripts/download_book.py

# サンプル fixture から JSONL を生成（パスは環境に合わせて変更）
book-to-jsonl:
	uv run python scripts/book_to_jsonl.py tests/fixtures/wiki_sample.db -o data/processed/book.jsonl

train-dry:
	uv run python scripts/train_sft.py --dry-run

test:
	uv run pytest tests/ -q
	uv run ruff check src scripts tests
