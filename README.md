# SIGNATE Drive RAG

SIGNATE「AI Engineering Challenge ～煩雑な社内ドライブをハックせよ～」向けの、
ローカル完結型RAGシステムです。

共有ドライブ内の多形式ファイルを汎用的に抽出・チャンク化し、BM25・Dense・Hybrid検索で
根拠を取得したうえで、ローカルOSS LLMから回答を生成します。質問CSVを一括処理し、
コンペ提出形式の`predictions.csv`とzipを生成できます。

特定の質問、会社、案件、ファイル名に依存する回答や分岐は持ちません。

## 現在の実装

実装済みの主要機能は以下です。

| 領域 | 実装内容 |
| --- | --- |
| ファイル探索 | 再帰探索、技術ディレクトリ除外、決定的な並び順 |
| 文書抽出 | TXT、Python、TOML、LOCK、Markdown、JSON、Notebook、CSV、TSV |
| Office・PDF | DOCX、PPTX、XLSX、テキストPDF |
| OCR | PNG、OCR候補PDFページ、EasyOCR、GPU/CPU切替 |
| 正規化 | 原本相対パス、ページ・スライド・シート・セル位置の保持 |
| チャンク化 | 文書・表向け分割、重複幅、文字数上限 |
| Sparse検索 | BM25、複数検索チャネル、RRF |
| Dense検索 | BGE-M3、FAISS `IndexFlatIP`、ローカルモデル |
| Hybrid検索 | DenseとBM25のRRF統合、原本手掛かりによる加点・限定 |
| 回答生成 | Qwen3-8B-AWQ、vLLM OpenAI互換API、3段階信頼度・回答再検証 |
| 評価 | 検索評価、Retriever比較、複数質問RAG評価 |
| コンペ提出 | 質問CSV一括回答、1000token安全上限、CSV・zip・監査成果物 |

現在は「抽出からDense RAG回答、提出物生成まで」の再現可能なベースラインです。
質問意図に応じた計算・集計ツール選択や再ランキングは今後の改善対象です。

## 処理フロー

```text
share/共有ドライブ
  ↓ discover_files
形式別Parser + OCR
  ↓
ExtractedDocument
  ↓ chunk
chunks.jsonl
  ↓
BM25 index / Dense FAISS index
  ↓
質問CSV
  ↓ retrieve → context selection → local LLM → citation validation
  ↓
predictions.csv + submission.zip + 監査成果物
```

抽出・検索・回答の詳細成果物は`artifacts/`へ保存し、原本は変更しません。

## 動作環境

- Python 3.11
- `uv`
- Windows + WSL2を主な実行環境として想定
- NVIDIA GPU推奨
- Docker Desktop
- NVIDIA Container Toolkit

RTX 4060 Laptop GPU 8GBでは、vLLM V0エンジン、AWQ Marlin、CPUオフロードを使う
構成を`docker-compose.llm.yml`へ設定しています。

## データ配置

コンペ提供データを次の位置へ配置します。

```text
share/
├── 共有ドライブ/
└── 質問回答/
    ├── questions_valid.csv
    └── questions_test.csv
```

質問CSVは次の列を使用します。

```csv
index,question
0,質問文
```

`questions_valid.csv`に`answer`列が存在しても、提出処理は`index`と`question`だけを読み、
正解列を回答生成へ使用しません。

## セットアップ

```bash
uv sync
```

利用可能なコマンドを確認します。

```bash
uv run signate-drive-rag --help
```

## 1. コーパス再構築

OCRを使用する場合、モデルを先に準備します。この工程だけ外部通信を使用します。

```bash
uv run signate-drive-rag prepare-ocr-models \
  --model-dir ./artifacts/models/easyocr \
  --languages ja,en
```

共有ドライブ全体を探索し、抽出、監査、チャンク化、検証、BM25 index構築まで実行します。

```bash
uv run signate-drive-rag rebuild-corpus \
  --source ./share/共有ドライブ \
  --output-dir ./artifacts/corpus \
  --enable-ocr \
  --ocr-model-dir ./artifacts/models/easyocr \
  --ocr-device auto \
  --overwrite
```

途中から再開する場合は`--resume`を使用します。

```bash
uv run signate-drive-rag rebuild-corpus \
  --source ./share/共有ドライブ \
  --output-dir ./artifacts/corpus \
  --enable-ocr \
  --resume
```

主要成果物は次のとおりです。

```text
artifacts/corpus/
├── manifest.json
├── stage_status.json
├── report.md
├── scan/summary.json
├── extraction/documents.jsonl
├── extraction/failures.jsonl
├── extraction/unsupported.jsonl
├── chunks/chunks.jsonl
├── validation/summary.json
└── indexes/bm25/
```

## 2. Dense index構築

BGE-M3をローカルへ準備します。この工程だけHugging Faceへ接続します。

```bash
uv run signate-drive-rag prepare-embedding-model \
  --model-dir ./artifacts/models/embeddings/bge-m3
```

全文書チャンクからDense indexを構築します。

```bash
uv run signate-drive-rag build-dense-index \
  --chunks ./artifacts/corpus/chunks/chunks.jsonl \
  --model-dir ./artifacts/models/embeddings/bge-m3 \
  --output-dir ./artifacts/indexes/dense \
  --device auto \
  --batch-size 8 \
  --overwrite
```

GPUメモリ不足時は`--batch-size`を下げてください。検索時のquery埋め込みは、vLLMとの
GPU競合を避けるため既定でCPUを使用します。

検索確認:

```bash
uv run signate-drive-rag dense-search \
  --index-dir ./artifacts/indexes/dense \
  --model-dir ./artifacts/models/embeddings/bge-m3 \
  --query "確認したい質問" \
  --top-k 10 \
  --device cpu
```

DenseとBM25をRRF統合し、質問に明示されたファイル名を優先する検索:

```bash
uv run signate-drive-rag hybrid-search \
  --dense-index-dir ./artifacts/indexes/dense \
  --bm25-index-dir ./artifacts/corpus_builds/full-corpus-v1/indexes/bm25 \
  --model-dir ./artifacts/models/embeddings/bge-m3 \
  --query "確認したい質問" \
  --top-k 10 \
  --device cpu
```

両indexは同一の`chunks.jsonl`から構築されている必要があります。manifestの入力
SHA-256が異なる場合、誤った順位統合を防ぐためコマンドは失敗します。

## 3. ローカルLLM起動

Qwen3-8B-AWQを準備します。この工程だけHugging Faceへ接続します。

```bash
uv run signate-drive-rag prepare-llm-model \
  --model-name Qwen/Qwen3-8B-AWQ \
  --output-dir ./artifacts/models/llm/qwen3-8b-awq \
  --overwrite
```

初回だけvLLM設定を作成します。

```bash
cp --update=none .env.llm.example .env.llm
```

vLLMを起動します。

```bash
docker compose \
  --env-file .env.llm \
  -f docker-compose.llm.yml \
  up -d

docker compose \
  --env-file .env.llm \
  -f docker-compose.llm.yml \
  logs -f llm
```

`Application startup complete.`が表示されたら、`Ctrl+C`でログ表示だけ終了できます。
コンテナは停止しません。

ヘルスチェックと生成スモークテスト:

```bash
uv run signate-drive-rag llm-health \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen3-8b-awq \
  --generate-smoke-test
```

8GB VRAM向けの既定値は以下です。

```text
VLLM_USE_V1=0
LLM_MAX_MODEL_LEN=4096
LLM_GPU_MEMORY_UTILIZATION=0.98
LLM_CPU_OFFLOAD_GB=1
LLM_MAX_NUM_SEQS=1
```

詳細は[`docs/local_llm_rag.md`](docs/local_llm_rag.md)を参照してください。

## 4. 単発RAG確認

```bash
uv run signate-drive-rag answer \
  --retriever dense \
  --index-dir ./artifacts/indexes/dense \
  --embedding-model-dir ./artifacts/models/embeddings/bge-m3 \
  --embedding-device cpu \
  --llm-tokenizer-dir ./artifacts/models/llm/qwen3-8b-awq/model \
  --query "確認したい質問" \
  --context-token-budget 2800 \
  --max-tokens 512 \
  --output ./artifacts/answers/smoke-test.json
```

回答JSONには、提出回答だけでなく、引用、検索順位、原本相対パス、locator、処理時間、
token使用量、検出した問題、根拠信頼度の判定理由を保存します。

Hybrid検索は質問先頭の組織表現と明示ファイル名を候補パスへ照合します。片方だけが
一致した場合はpathチャネルでソフト加点し、他候補は残します。組織名とファイル名が
同じ原本へ一致した場合だけ、その原本集合へ限定してからRRFを適用します。

回答信頼度は`high`、`medium`、`low`の3段階です。初回の具体回答は`medium`として
追加のLLM検証を1回行い、質問が求める対象・属性・関係・範囲と根拠が一致した
`accept`または`revise`だけを`high`へ昇格します。`reject`、検証失敗、明示ソースとの
不一致、決定的な処理で未検証の計算・複数資料比較は根拠不足回答へ置き換えます。
候補回答と検証結果は`evidence_assessment.candidate_answer`と`answer_verification`へ
残るため、提出内容と監査内容を分離できます。

## 5. コンペ提出物生成

`submit`は質問CSVをindex順で一括処理します。1問で例外が発生しても後続を継続し、
空回答の代わりに根拠不足回答を保存します。通常の根拠付き回答とは分離した短答用
`competition_answer_v1`プロンプトを使用し、既定の生成上限は256tokenです。

valid質問での事前確認:

```bash
uv run signate-drive-rag submit \
  --questions ./share/質問回答/questions_valid.csv \
  --retriever hybrid \
  --index-dir ./artifacts/indexes/dense \
  --bm25-index-dir ./artifacts/corpus_builds/full-corpus-v1/indexes/bm25 \
  --embedding-model-dir ./artifacts/models/embeddings/bge-m3 \
  --embedding-device cpu \
  --llm-tokenizer-dir ./artifacts/models/llm/qwen3-8b-awq/model \
  --context-token-budget 2800 \
  --max-tokens 256 \
  --output ./predictions.csv \
  --zip-output ./valid_submission.zip \
  --run-dir ./artifacts/runs/valid-submission \
  --overwrite
```

test質問から提出物を生成:

```bash
uv run signate-drive-rag submit \
  --questions ./share/質問回答/questions_test.csv \
  --retriever hybrid \
  --index-dir ./artifacts/indexes/dense \
  --bm25-index-dir ./artifacts/corpus_builds/full-corpus-v1/indexes/bm25 \
  --embedding-model-dir ./artifacts/models/embeddings/bge-m3 \
  --embedding-device cpu \
  --llm-tokenizer-dir ./artifacts/models/llm/qwen3-8b-awq/model \
  --context-token-budget 2800 \
  --max-tokens 256 \
  --max-answer-tokens 1000 \
  --timeout-seconds 180 \
  --output ./predictions.csv \
  --zip-output ./rag_submission.zip \
  --run-dir ./artifacts/runs/test-submission \
  --overwrite
```

生成物:

```text
predictions.csv
rag_submission.zip
artifacts/runs/test-submission/
├── manifest.json
├── summary.json
└── answers.jsonl
```

`predictions.csv`はヘッダーなしの2列です。

```csv
0,回答文
1,回答文
```

提出回答からは内部引用IDと改行を除去します。`--llm-tokenizer-dir`のtokenizerで
回答token数を計測し、1000token以内に制限します。根拠、引用、生成失敗、信頼度判定、
追加検証、切り詰め有無は`answers.jsonl`へ残ります。`summary.json`では
`low_confidence_abstention_count`に加え、`answer_verification_attempt_count`と
`answer_verification_revised_count`で追加検証の実行数と修正数を確認できます。

提出前の最低限の確認:

```bash
python - <<'PY'
import csv
import json
import zipfile
from pathlib import Path

questions = list(csv.DictReader(
    Path("share/質問回答/questions_test.csv").open(encoding="utf-8-sig")
))
with Path("predictions.csv").open(encoding="utf-8", newline="") as file:
    predictions = list(csv.reader(file))
summary = json.loads(
    Path("artifacts/runs/test-submission/summary.json").read_text(encoding="utf-8")
)
with zipfile.ZipFile("rag_submission.zip") as archive:
    zip_files = archive.namelist()

print("質問数:", len(questions))
print("回答数:", len(predictions))
print("空回答:", sum(not row[1].strip() for row in predictions))
print("重複index:", len(predictions) - len({row[0] for row in predictions}))
print("zip内容:", zip_files)
print("生成失敗:", summary["generation_failed_count"])
print("信頼度判定による棄権:", summary["low_confidence_abstention_count"])
print("追加検証:", summary["answer_verification_attempt_count"])
print("追加検証による修正:", summary["answer_verification_revised_count"])
print("切り詰め:", summary["truncated_answer_count"])
PY
```

提出するzip内には`predictions.csv`だけが含まれます。

## 複数質問RAG評価

検索評価用JSONLを使う場合:

```bash
uv run signate-drive-rag evaluate-rag \
  --retriever dense \
  --index-dir ./artifacts/indexes/dense \
  --embedding-model-dir ./artifacts/models/embeddings/bge-m3 \
  --llm-tokenizer-dir ./artifacts/models/llm/qwen3-8b-awq/model \
  --queries ./configs/search_queries.jsonl \
  --context-token-budget 2800 \
  --max-tokens 512 \
  --output-dir ./artifacts/evaluation/rag-dense-qwen3 \
  --overwrite
```

`answers.jsonl`、`summary.json`、`report.md`、`review.csv`、`manifest.json`を生成します。

## 主なCLI

| コマンド | 用途 |
| --- | --- |
| `scan` | 原本ファイル探索と拡張子集計 |
| `extract` | 形式別抽出とJSONL保存 |
| `rebuild-corpus` | 探索からBM25 indexまで一括再構築 |
| `audit` | 抽出済み文書の品質監査 |
| `chunk` | 検索用チャンク生成 |
| `index` | BM25 index構築 |
| `build-dense-index` | BGE-M3 + FAISS index構築 |
| `search` | BM25検索 |
| `dense-search` | Dense検索 |
| `hybrid-search` | Dense・BM25・明示ファイル名一致のRRF統合検索 |
| `answer` | 単発の根拠付きRAG回答 |
| `evaluate-search` | 複数質問による検索評価 |
| `compare-retrievers` | Retriever評価比較 |
| `evaluate-rag` | 複数質問による回答生成評価 |
| `submit` | コンペ提出CSV・zip生成 |
| `diagnose-documents` | Office/PDF/OCR入力診断 |
| `docling-poc` | Docling形式別PoC |

各オプションは次の形式で確認できます。

```bash
uv run signate-drive-rag <command> --help
```

## コンペ制約への対応

- 原本と質問文だけを回答生成入力として使用する
- `questions_valid.csv`の正解列を読み込まない
- 特定質問、record_id、案件名、会社名による固定回答を持たない
- 原本ファイルを変更しない
- 外部Web情報を回答根拠に使用しない
- モデル取得後の抽出・検索・回答はローカルで実行する
- temperature `0`、seed `42`を記録する
- 回答は非空、1行、1000token以下となる安全上限を適用する
- 全質問のindexをヘッダーなしCSVへ保存する
- 検索根拠、locator、生成設定、失敗理由を監査成果物へ保存する

## 品質チェック

```bash
uv run ruff format .
uv run ruff check .
uv run mypy src
uv run pytest
```

実モデルを使用する低頻度テストは通常の`pytest`から除外されています。

```bash
uv run pytest -m llm_real
uv run pytest -m embedding_real
uv run pytest -m ocr_real
```

## 既知の制約

- Hybrid検索はRRFと原本手掛かりによる加点・限定までで、Cross Encoderは未実装
- 数値計算、表集計、複数資料比較を質問意図から自動実行するAgent機能は未実装
- 計算・複数資料比較は決定的な検証処理が未実装のため、信頼度判定で棄権する
- 具体回答には追加のLLM検証を1回行うため、生成時間とtoken使用量が増える
- OCRは文字抽出が中心で、グラフの視覚的意味理解は限定的
- 8GB GPUではCPUオフロードを使うため、LLM生成速度が低下する
- 回答品質は検索結果とチャンク粒度に強く依存する
- `submit`は提出形式を保証するが、回答の正しさ自体を保証するものではない

## Git管理

以下はGit管理対象外です。

- `share/`のコンペ提供データ
- `artifacts/`の抽出結果・index・実行結果
- `logs/`
- `.env`、`.env.llm`
- `predictions.csv`
- 提出zip
- モデルファイル

commitやpushの前に、原本、モデル、回答、秘密情報が含まれていないことを確認してください。
