# 作業の流れ（コマンド順）

規約・ライセンス・Git の運用は [README](../README.md) と [`.cursor/rules/shogi-llm.mdc`](../.cursor/rules/shogi-llm.mdc) を参照。

## 処理パイプライン（推奨の順序）

```mermaid
flowchart LR
  download[download_book.py]
  db[(.db 定跡)]
  jsonl[(book.jsonl)]
  train[train_sft.py]
  adapter[(LoRA 等 outputs/)]
  usi[usi_engine.py]

  download --> db
  db --> book_to_jsonl[book_to_jsonl.py]
  book_to_jsonl --> jsonl
  jsonl --> train
  train --> adapter
  adapter --> usi
```

| 段階 | 役割 | 主な入出力 |
|------|------|------------|
| 定跡取得 | リリースの `.7z` を取得・展開 | `data/raw/.../*.db`（gitignore） |
| JSONL 変換 | `.db` を解析し学習用レコードへ | `data/processed/book.jsonl`（gitignore） |
| 学習 | Unsloth SFT、設定は YAML | [`configs/train.yaml`](../configs/train.yaml) → `outputs/...`（gitignore） |
| USI | stdin/stdout ループ | [`scripts/usi_engine.py`](../scripts/usi_engine.py)（`--policy mock` または `--policy hf` + `--base-model` / `--adapter`） |

## コマンド一覧

1. 環境: `uv sync --extra dev --extra train`
2. 定跡取得: `uv run python scripts/download_book.py`
3. JSONL 変換: `uv run python scripts/book_to_jsonl.py data/raw/.../book.db -o data/processed/book.jsonl`
4. 学習: [`configs/train.yaml`](../configs/train.yaml) を編集 → `uv run python scripts/train_sft.py --config configs/train.yaml`（データ確認のみなら `--dry-run`、短い動作確認なら `--smoke`）
5. USI: モックは `uv run python scripts/usi_engine.py`、学習済みを使う場合は `--policy hf` と `--base-model` / `--adapter`（`train_sft` の `output_dir`）
6. 試行内容は [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) に追記

手順の順番は目的に応じて入れ替えてよい（例: まず USI モックだけ試す）。
