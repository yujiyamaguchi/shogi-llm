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

### 2026-04-11

- プロジェクト名を `shogi-llm`、Python パッケージを `shogi_llm` に統一。`configs/train.yaml` で `llm_model_name` / `chat_template` / 学習マスク境界を設定可能にした。
- 定跡取得: `scripts/download_book.py` の既定 URL に `new_petabook_20250505c.7z`、展開に `py7zr` を使用。

<!-- 以下に新しいエントリを上に追記 -->
