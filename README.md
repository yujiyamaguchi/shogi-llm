# shogi-llm

公開された将棋の指し手データをもとに学習用 JSONL を作成し、**任意の LLM**（現状は Unsloth + Hugging Face 上の重みを想定）をファインチューンして、USI エンジンとして ShogiGUI から利用できるようにするためのプロジェクトです。

学習データの作り方としては、大きく **やねうら王形式の定跡テキストを利用する方法** と **floodgate の CSA 棋譜を利用する方法** の 2 通りを想定しています。

**スタック**: パッケージ管理は **uv**（`uv.lock` で固定）、将棋ロジックは **cshogi**、学習は **Unsloth**（CUDA 必須）。

## クイックスタート

```bash
uv sync --extra dev --extra train
```

### 定跡の取得（既定は new_petabook .7z）

```bash
uv run python scripts/download_book.py
# data/raw/new_petabook_20250505c/ 以下に展開され、.db のパスが表示されます
```

別 URL を使う場合:

```bash
uv run python scripts/download_book.py "https://..."
```

### JSONL 変換（定跡 .db から）

```bash
uv run python scripts/book_to_jsonl.py data/raw/.../book.db -o data/processed/book.jsonl
```

### floodgate CSA の取得と JSONL 変換

```bash
# 2019年アーカイブを取得（再現用ベースライン）
uv run shogi-util download-floodgate --start 2019 --end 2019 --output data/raw/floodgate_csa

# レート条件でフィルタして JSONL 化（既定: --min-rating 3800）
uv run python scripts/csa_to_jsonl.py data/raw/floodgate_csa/2019 -o data/processed/floodgate_2019_r3800.jsonl --min-rating 3800
```

### 学習

- 設定: [`configs/train.yaml`](configs/train.yaml)（`llm_model_name`、`chat_template`、LoRA、学習率など）
- GPU 上でスモーク: `uv run python scripts/train_sft.py --config configs/train.yaml --smoke`
- 短時間試行: `uv run python scripts/train_sft.py --config configs/train_dev.yaml`
- 本番学習: `uv run python scripts/train_sft.py --config configs/train.yaml`
- 設定とデータだけ確認（GPU 不要）: `uv run python scripts/train_sft.py --dry-run`

### USI（モック）

```bash
uv run python scripts/usi_engine.py
```

### USI（学習済みモデル）

```bash
uv run python scripts/usi_engine.py \
  --policy hf \
  --base-model unsloth/gemma-4-31B-it-unsloth-bnb-4bit \
  --adapter outputs/llm-lora-floodgate-2019-dev
```

`--adapter` には `train_sft.py` の `output_dir` を渡します。内部の `lora_adapter/` と
`tokenizer/` を読みます。まずはターミナルで `usi` / `isready` / `position startpos moves 7g7f`
/ `go` を順に送って `bestmove` が返ることを確認し、その後 ShogiGUI などの USI 対応 GUI から
同じコマンドラインで起動して対戦テストします。

`policy=hf` の既定では、各 `go` のあと **モデル生成テキストの抜粋・抽出候補・採用／フォールバック理由**を
`info string` で出します（長い行は分割）。不要なら `--no-hf-info`、ログに残すなら
`--hf-log-file logs/usi_hf.log` など。ログには **ターミナルと同じ `info string` 行**に加え、
`model_output_raw` として **省略なしの生成全文**が続きます。

## 再現性

- **作業の流れ（コマンド順）**: [`docs/WORKFLOW.md`](docs/WORKFLOW.md)
- **依存関係**: `uv.lock` を常にコミットし、同じ `uv sync` で環境を再現する。
- **試行の記録**: コマンド・結果・次の一手は **Pull Request** の説明やコメントに書く（[`docs/WORKFLOW.md`](docs/WORKFLOW.md) の「試行・再現性の記録」参照）。
- **定跡**: 既定の取得元は [YaneuraOu releases の new_petabook](https://github.com/yaneurao/YaneuraOu/releases)（スクリプト内 `DEFAULT_BOOK_URL` 参照）。取得日やファイル名は PR やメモに残すと比較しやすい。

## よく使うコマンド（Just）

[`Justfile`](Justfile) を使う場合（[`just`](https://github.com/casey/just) を別途インストール）:

```bash
just download-book
just book-to-jsonl
```

## リポジトリ名について

クローン先のディレクトリ名は **`shogi-llm`** を推奨します（パッケージ名 `shogi-llm` / モジュール `shogi_llm` と対応）。

## ライセンス・帰属

### このリポジトリのソースコード

**GNU General Public License v3.0 only（GPL-3.0-only）** — 詳細はリポジトリ直下の [`LICENSE`](LICENSE) を参照してください。

将棋の合法手・局面処理には **[cshogi](https://github.com/TadaoYamaoka/cshogi)** を利用しており、cshogi は **GPLv3** で配布されています。本プロジェクトをビルド・実行する場合も、GPL に基づく条件（ソースの提供など）に留意してください。

### オプション依存（`uv sync --extra train`）

学習スタック（**Unsloth**、**transformers**、**trl** 等）は各パッケージのライセンスに従います。商用利用や再配布を検討する場合は、利用するバージョンごとの条項（例: Unsloth の表示義務、ベースモデルの利用規約）を確認してください。

### 定跡・棋譜データ

定跡データのライセンスは **配布元**（やねうら王プロジェクトのリリース等）に従ってください。本リポジトリには大容量データを同梱していません（取得は `scripts/download_book.py` 等で行います）。

### 学習済みモデル・ベースモデル

Hugging Face 等から取得する **ベースモデル** および、ここでファインチューンした **成果物の重み** については、各モデルカード・リポジトリのライセンスと利用条件に従ってください。README に記載のモデル名は設定例であり、再配布可否はモデル側の条項で決まります。
