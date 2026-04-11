# 実験・試行ログ

再現性のため、**試したコマンド・設定・結果・次に試すこと**を日付順に追記してください。

## テンプレート

```text
## YYYY-MM-DD

### 目的
（何を確認したか）

### 環境
- OS / GPU / CUDA / Python / uv ロックのコミットハッシュ（任意）

### 手順
```bash
# 実行したコマンドをそのまま貼る
```

### 結果
（成功・失敗・メトリクス・所感）

### 次
（フォローアップ案）
```

## 記録

### 2026-04-11（追記）

- データ経路の確認: `tests/fixtures/wiki_sample.db` を `book_to_jsonl.py` で JSONL 化（2 行）、`train_sft.py --dry-run` で読み込み成功。
- USI: `scripts/usi_engine.py --policy hf --base-model ... --adapter <train_sft の output_dir>` で Hugging Face + LoRA 方針を指定可能にした（`src/shogi_llm/usi/llm_policy.py`）。
- 進め方の整理を `docs/WORKFLOW.md` に記載。開発は `feature/<概要>` ブランチ・細かい PR・試行は本ログに残す。

### 2026-04-11

- プロジェクト名を `shogi-llm`、Python パッケージを `shogi_llm` に統一。`configs/train.yaml` で `llm_model_name` / `chat_template` / 学習マスク境界を設定可能にした。
- 定跡取得: `scripts/download_book.py` の既定 URL に `new_petabook_20250505c.7z`、展開に `py7zr` を使用。

<!-- 以下に新しいエントリを上に追記 -->
