# shogi-llm プロジェクト整理（今後の進め方）

## ゴール（何を作っているか）

やねうら王形式の定跡（`.db`）から **教師データ（JSONL）** を作り、**任意の LLM**（設定上は Unsloth + Hugging Face の Gemma 系を想定）で **SFT ファインチューン**し、最終的に **USI エンジン**として GUI から指せるようにする。将棋の合法手・局面は **cshogi**、手の表記は **USI** で統一する（`.cursor/rules/shogi-llm.mdc`）。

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
| 学習 | Unsloth SFT、設定は YAML | `configs/train.yaml` → `outputs/...`（gitignore） |
| USI | stdin/stdout ループ | `scripts/usi_engine.py`（`--policy mock` または `--policy hf` + `--base-model` / `--adapter`） |

コアロジックは `src/shogi_llm/` にあり、**定跡グラフ・パース**（`book/`）、**JSONL スキーマ**（`data/schema.py`）、**学習用データ**（`training/dataset.py`）、**USI**（`usi/`）に分かれている。

## 環境・再現性

- **uv**: `uv sync --extra dev --extra train`、`uv run ...`（ルート `README.md`）
- **`uv.lock`**: 常にコミット、手編集しない
- **実験ログ**: `docs/EXPERIMENT_LOG.md` にコマンド・結果・次の一手を追記

## Git / ブランチ運用（規約）

- 作業ブランチ: `feature/<概要>`
- コミット: `feat:` / `fix:` などプレフィックス、**機能単位で細かく PR**
- コメント・コミット・PR 説明は **日本語**

## ライセンス（公開リポジトリの前提）

- 本リポジトリ: **GPL-3.0-only**（`LICENSE`、README のライセンス節）
- **cshogi**: GPLv3 依存
- **train 依存**（Unsloth 等）・**定跡データ**・**ベースモデル/学習済み重み**: 各配布元の条項に従う

## テスト

`tests/` でパーサ・パイプライン・データセット・USI を検証。`uv run python -m pytest`

## 今後「順に進める」ときの目安

1. **データ経路**: 定跡取得 → JSONL が期待どおりか（行数・1 手グラフ・USI 合法手）
2. **学習**: `train.yaml` のモデル名・`chat_template`・VRAM に合わせた batch/seq/量子化
3. **USI**: `--policy hf` で学習済み `output_dir`（`lora_adapter/` と `tokenizer/`）を指定
4. **記録**: 試行ごとに `EXPERIMENT_LOG.md` を更新し、再現に必要なコミットハッシュ・定跡ファイル名を残す

この順は固定ではなく、目的に応じて入れ替えてよい。
