# 作業の流れ（コマンド順）

規約・ライセンス・Git の運用は [README](../README.md) と [`.cursor/rules/shogi-llm.mdc`](../.cursor/rules/shogi-llm.mdc) を参照。

## 処理パイプライン（推奨の順序）

```mermaid
flowchart LR
  download[download_book.py]
  db[(.db 定跡)]
  csa[(floodgate .csa)]
  jsonl[(book_or_csa.jsonl)]
  train[train_sft.py]
  adapter[(LoRA 等 outputs/)]
  usi[usi_engine.py]

  download --> db
  db --> book_to_jsonl[book_to_jsonl.py]
  download_csa[shogi-util download-floodgate] --> csa
  csa --> csa_to_jsonl[csa_to_jsonl.py]
  book_to_jsonl --> jsonl
  csa_to_jsonl --> jsonl
  jsonl --> train
  train --> adapter
  adapter --> usi
```

| 段階 | 役割 | 主な入出力 |
|------|------|------------|
| 定跡取得 | リリースの `.7z` を取得・展開 | `data/raw/.../*.db`（gitignore） |
| JSONL 変換（book） | `.db` を解析し学習用レコードへ | `data/processed/book.jsonl`（gitignore） |
| JSONL 変換（floodgate） | `.csa` をフィルタして学習用レコードへ | `data/processed/floodgate_*.jsonl`（gitignore） |
| 学習 | Unsloth SFT、設定は YAML | [`configs/train.yaml`](../configs/train.yaml) → `outputs/...`（gitignore） |
| USI | stdin/stdout ループ | [`scripts/usi_engine.py`](../scripts/usi_engine.py)（`--policy mock` または `--policy hf` + `--base-model` / `--adapter`） |

## コマンド一覧

1. 環境: `uv sync --extra dev --extra train`
2. 定跡取得: `uv run python scripts/download_book.py`
3. JSONL 変換: `uv run python scripts/book_to_jsonl.py data/raw/.../book.db -o data/processed/book.jsonl`  
   定跡グラフの局面識別子は **SFEN 文字列全体ではなく、cshogi の局面キー（`Board.zobrist_hash()`）**です。SFEN の手数表記（例: `b - 0` と `b - 1`）の違いで同一盤面が分断されません。BFS は **初回訪問のみ記録**するため、合流局面には **最短手数（USI 手列の長さ）**の経路が付きます。進捗の間隔は `--log-every-blocks N` で調整可能です。  
   **new_petabook 級（数百 MiB）**では、パースとグラフ BFS に **数十分〜** かかることがあります。止まったように見えても CPU が忙しい状態です。INFO ログにパース・BFS（一定間隔および約 30 秒ごとのサマリ）／書き込みの進捗が出ます（`ps` では `python` の CPU 使用率を確認）。  
   旧実装のように **全文をメモリに載せる**と OOM でプロセスが消えることがあったため、パースは **行ストリーム**に変更済みです。それでも BFS・レコード列は重いです。異常終了時は `dmesg | grep -i oom` や `journalctl -k -b | grep -i oom` でカーネルの OOM ログを確認してください。
4. floodgate 取得（任意）: `uv run shogi-util download-floodgate --start 2019 --end 2019 --output data/raw/floodgate_csa`
5. floodgate JSONL 化（任意）: `uv run python scripts/csa_to_jsonl.py data/raw/floodgate_csa/2019 -o data/processed/floodgate_2019_r3800.jsonl --min-rating 3800`
6. 学習: 本番は [`configs/train.yaml`](../configs/train.yaml) で `uv run python scripts/train_sft.py --config configs/train.yaml`、短時間試行は [`configs/train_dev.yaml`](../configs/train_dev.yaml) で `uv run python scripts/train_sft.py --config configs/train_dev.yaml`（データ確認のみなら `--dry-run`、短い動作確認なら `--smoke`）
7. USI: モックは `uv run python scripts/usi_engine.py`、学習済みを使う場合は `--policy hf` と `--base-model` / `--adapter`（`train_sft` の `output_dir`）
8. 試行の記録は **Pull Request の説明やコメント**に書く（下記「試行・再現性の記録」参照）。

手順の順番は目的に応じて入れ替えてよい（例: まず USI モックだけ試す）。

## 試行・再現性の記録

試したコマンド・設定・結果・次に試すことは、専用ファイルではなく **PR の本文・コメント**に残す（マージコミットと SHA で変更と対応づけしやすい）。定跡の取得日やファイル名・`uv.lock` のコミットなど、再現に効く情報も PR に書いておく。

### 本番定跡と JSONL（規模の目安）

`new_petabook` に同梱の `user_book1.db` は SFEN ブロックが **数百万行規模**です。現行の `book_to_jsonl` はパース結果を **一覧としてメモリに載せる**ため、フル変換は **時間と RAM の両方が大きい**場合があります。進捗は `--log-every-blocks` で調整可能です。

### 学習（GPU）

`train_sft` は **ホストのターミナル**から `uv run ...` する（IDE のサンドボックス内では GPU が認識されないことがある）。**超大規模モデル**（例: `configs/train.yaml` の 31B 級）は重みの mmap で **主記憶不足**になりうる。VRAM だけでなく RAM・モデル種別・量子化設定を検討すること。


### floodgate 2019 の再現性メモ

- 取得は `shogi-util` の CLI を使う（本リポジトリではダウンローダーを持たない）。
- `uv.lock` に `shogi-util` の Git リビジョンが固定されるため、`uv sync` で同じ取得ロジックを再現できる。
- ベースラインの入力は `data/raw/floodgate_csa/2019`、出力は `data/processed/floodgate_2019_r3800.jsonl` とする。
