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
| Hybrid検索 | 原本先行特定、構造化処理、DenseとBM25のRRF統合、Cross-Encoder再ランキング |
| 回答生成 | Qwen3-8B-AWQ、vLLM OpenAI互換API、3段階信頼度・回答再検証 |
| 評価 | 検索評価、Retriever比較、複数質問RAG評価、valid提出回答の代理評価 |
| コンペ提出 | 質問CSV一括回答、1000token安全上限、CSV・zip・監査成果物 |

現在は「抽出からHybrid + Cross-Encoder RAG回答、提出物生成まで」の再現可能な
ベースラインです。安全に解釈できる表のフィルター・集計・日数・所属判定も、検索候補と
同じ原本位置付きの根拠として扱います。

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

同じBM25世代から、軽量文書関係グラフと型付きEvidence Graphを構築します。前者は版違い、
Notebookと生成画像、同一stem、本文中の明示参照を保持します。後者はさらに
`source_scope -> document -> section/sheet/slide/page/table/cell/code/figure -> chunk`
の抽出構造と、各edgeの原本相対パス・locatorを保持します。チャンク内容が変わっていなければ
BM25・Dense indexの再構築は不要です。

```bash
uv run signate-drive-rag build-relation-graph \
  --bm25-index-dir ./artifacts/corpus_builds/full-corpus-v4/indexes/bm25 \
  --output-dir ./artifacts/corpus_builds/full-corpus-v4/indexes/relation-graph \
  --overwrite
```

型付きグラフは`relation-graph/evidence/`へ保存されます。構築時にはBM25 recordのパス、
locator、抽出metadata、本文内の原本参照だけを使用し、質問、正解回答、評価ラベルは使用しません。
この制約は`evidence/manifest.json`の`construction_inputs`へ記録され、読込時にも検証されます。
組織名・ファイル名の置換、本文値の変更、record順の変更、無関係文書の追加に対する不変性を
テストしているため、valid質問に合わせたグラフ構築にはなっていません。

再ランキングを行わないHybrid基本検索:

```bash
uv run signate-drive-rag hybrid-search \
  --dense-index-dir ./artifacts/corpus_builds/full-corpus-v4/indexes/dense \
  --bm25-index-dir ./artifacts/corpus_builds/full-corpus-v4/indexes/bm25 \
  --model-dir ./artifacts/models/embeddings/bge-m3 \
  --query "確認したい質問" \
  --top-k 10 \
  --device cpu
```

両indexは同一の`chunks.jsonl`から構築されている必要があります。manifestの入力
SHA-256が異なる場合、誤った順位統合を防ぐためコマンドは失敗します。

BM25とDenseは共通の検索索引ポリシーを使用します。原本の探索・抽出・`chunks.jsonl`は
変更せず、`.lock`、ページ・スライド位置と同じ単独番号、同一抽出位置に包含される
重複チャンクだけを索引対象外にします。入力件数、索引件数、除外理由別件数は各indexの
`manifest.json`に記録されます。

### Cross-Encoder再ランキング

多言語Cross-Encoderをローカルへ準備します。外部接続するのはこの準備工程だけです。

```bash
uv run signate-drive-rag prepare-reranker-model \
  --model-name BAAI/bge-reranker-v2-m3 \
  --output-dir ./artifacts/models/rerankers/bge-reranker-v2-m3
```

RRF上位候補を再採点する検索:

```bash
uv run signate-drive-rag hybrid-search \
  --dense-index-dir ./artifacts/corpus_builds/full-corpus-v4/indexes/dense \
  --bm25-index-dir ./artifacts/corpus_builds/full-corpus-v4/indexes/bm25 \
  --relation-graph-dir ./artifacts/corpus_builds/full-corpus-v4/indexes/relation-graph \
  --model-dir ./artifacts/models/embeddings/bge-m3 \
  --query "確認したい質問" \
  --top-k 10 \
  --device cpu \
  --rerank \
  --reranker-model-dir ./artifacts/models/rerankers/bge-reranker-v2-m3 \
  --reranker-device cpu \
  --rerank-candidate-multiplier 3
```

`top-k 10`ではHybrid上位30件をCross-Encoderへ渡し、最終10件を選び直します。候補本文の
前には原本パス、locator、見出し、スライド、シート等を付加します。再ランキング前の順位と
scoreも各結果のmetadataへ保持します。`--relation-graph-dir`に型付きEvidence Graphが
あればそれを優先し、旧成果物では軽量文書関係グラフへフォールバックします。どちらの関係候補も
`--rerank`または`hybrid-rerank`の候補生成時だけ使用します。

RAG評価で使用する場合は`--retriever hybrid-rerank`を指定します。

```bash
uv run signate-drive-rag evaluate-rag \
  --retriever hybrid-rerank \
  --index-dir ./artifacts/corpus_builds/full-corpus-v4/indexes/dense \
  --bm25-index-dir ./artifacts/corpus_builds/full-corpus-v4/indexes/bm25 \
  --relation-graph-dir ./artifacts/corpus_builds/full-corpus-v4/indexes/relation-graph \
  --embedding-model-dir ./artifacts/models/embeddings/bge-m3 \
  --reranker-model-dir ./artifacts/models/rerankers/bge-reranker-v2-m3 \
  --reranker-device cpu \
  --llm-tokenizer-dir ./artifacts/models/llm/qwen3-8b-awq/model \
  --queries ./configs/search_queries.jsonl \
  --output-dir ./artifacts/evaluation/rag-hybrid-rerank-v4 \
  --overwrite
```

vLLMがGPUメモリを確保する構成では、再ランキングの既定`cpu`を維持します。vLLMを停止して
検索だけ確認する場合は`--reranker-device gpu`へ変更できます。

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

Hybrid検索は、Dense・BM25候補を取得する前に全索引recordから明示ファイル名を解決し、
解決した原本内部を独立した`source_file`チャネルで検索します。Notebook本文から参照
された生成画像と、同一原本名の最新版・`old`配下の旧版も関連原本として候補へ含めます。
パスに略称が含まれない場合は、BM25索引内の用語集や本文で略称と同じ行に現れる組織名を
候補パスへ対応付けます。組織名とファイル名が同じ原本へ一致した場合だけ、その原本集合へ
限定します。また、path上位の強い一致をRRF後にも優先します。

明示原本がない通常質問では、Dense・BM25それぞれの最上位チャンクを原本単位へ集約し、
`document`チャネルで上位原本を選択してから、その内部を`document_internal`チャネルで
再検索します。同一原本のチャンク数は原本順位へ加算せず、長い文書だけが有利になることを
避けます。さらに上位候補の直前・直後recordを`neighbor`チャネルへ追加します。異なる
シートや見出しルートは連結せず、展開元chunk IDと前後方向をmetadataへ保持します。
関係を求める質問では、型付きEvidence Graphから得た原本のチャンクをRRFへ直接加点せず、
Cross-Encoderへ渡す候補だけに追加します。質問中の比較・版・集計などの操作語と、表・シート・
スライドなどの構造語から探索条件を作り、固有の質問文や正解値では分岐しません。通常質問の順位を
変えずに、複数原本をまたぐ比較やNotebook画像参照の取りこぼしを補います。グラフとBM25の入力
SHA-256が異なる場合は世代混在を防ぐため検索を開始しません。

明示されたCSV・XLSX原本については、安全に解釈できる完全一致・数値閾値条件と、平均、
グループ別平均最大、平均への最近傍IDを決定的に計算し、`structured_data`チャネルへ根拠位置
付きで追加します。XLSXのAutoFilterとPivot定義もopenpyxl型からJSON互換metadataへ変換し、
Pivotの行・値フィールドに従う元表の再集計へ使用します。文書内の用語対応表から案件・会議・
文書種別の略称を展開し、日程表のイベント間日数と担当者表の所属有無も決定的に判定します。
旧版・最新版を明示した質問では、対応する表の同一行を比較し、一意に確定したセル差分を
変更前・変更後の短答へ変換します。Python条件解析では、正規化用の代入をASTで追跡し、
質問中の変数と条件式中の別名を安全に対応付けます。

LLMへ渡す各根拠では、`heading_path`、スライド名、シート名を本文の前へ表示します。
これらを持たない本文チャンクだけは、直前が同一原本の見出し相当チャンクである場合に
限って、その見出しを構造文脈として補完します。直前文脈の付与を既存コーパスへ
反映するには、`rebuild-corpus`の後にDense indexも再構築してください。
DOCX・PPTXの文字色とハイライト、XLSXセルの文字色と塗りつぶしも本文と結び付けて検索・
回答文脈へ含めます。Notebook出力に対応するコードセルは、コードや判定条件を尋ねる質問に
限って表示し、出力値・図・グラフを尋ねる質問では表示しません。

回答信頼度は`high`、`medium`、`low`の3段階です。初回の具体回答は`medium`として
追加のLLM検証を1回行い、質問が求める対象・属性・構造・関係と根拠が一致した
`accept`または`revise`だけを`high`へ昇格します。`reject`、検証失敗、明示ソースとの
不一致、決定的な処理で未検証の計算・複数資料比較は根拠不足回答へ置き換えます。章番号は
`heading_path`、見出し、同一構造本文をページ番号や孤立数値より優先し、コード側でも見出し
metadataに存在しない短い章番号回答を棄却します。
候補回答と検証結果は`evidence_assessment.candidate_answer`と`answer_verification`へ
残るため、提出内容と監査内容を分離できます。

生成回答には、明示ソースの一致、回答文字列の根拠内支持、質問語と根拠の一致、
質問と回答が同じ根拠内にあるか、追加検証結果から算出した`completeness_score`も保存します。
`--evidence-completeness-threshold`を指定すると、閾値未満の具体回答だけを根拠不足回答へ
置き換えます。既定値の`0`ではこの抑制を行いません。閾値はvalid全体へ直接合わせず、
後述の組織ホールドアウト評価で選んだ値を使用します。

質問から単一値、完全一覧、項目対応、短い説明、明示単位、小数桁を回答契約として導出し、
回答生成と追加検証へ同じ契約を渡します。全件列挙での省略表現、明示単位や小数桁の欠落など
文字列だけで確定できる違反は採用しません。使用した契約とpolicy IDは回答JSONの
`answer_contract`へ保存されます。

## 5. コンペ提出物生成

`submit`は質問CSVをindex順で一括処理します。1問で例外が発生しても後続を継続し、
空回答の代わりに根拠不足回答を保存します。通常の根拠付き回答とは分離した短答用
`competition_answer_v1`プロンプトを使用し、既定の生成上限は256tokenです。

valid質問での事前確認:

```bash
uv run signate-drive-rag submit \
  --questions ./share/質問回答/questions_valid.csv \
  --retriever hybrid-rerank \
  --index-dir ./artifacts/corpus_builds/full-corpus-v4/indexes/dense \
  --bm25-index-dir ./artifacts/corpus_builds/full-corpus-v4/indexes/bm25 \
  --relation-graph-dir ./artifacts/corpus_builds/full-corpus-v4/indexes/relation-graph \
  --embedding-model-dir ./artifacts/models/embeddings/bge-m3 \
  --embedding-device cpu \
  --reranker-model-dir ./artifacts/models/rerankers/bge-reranker-v2-m3 \
  --reranker-device cpu \
  --rerank-candidate-multiplier 3 \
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
  --retriever hybrid-rerank \
  --index-dir ./artifacts/corpus_builds/full-corpus-v4/indexes/dense \
  --bm25-index-dir ./artifacts/corpus_builds/full-corpus-v4/indexes/bm25 \
  --relation-graph-dir ./artifacts/corpus_builds/full-corpus-v4/indexes/relation-graph \
  --embedding-model-dir ./artifacts/models/embeddings/bge-m3 \
  --embedding-device cpu \
  --reranker-model-dir ./artifacts/models/rerankers/bge-reranker-v2-m3 \
  --reranker-device cpu \
  --rerank-candidate-multiplier 3 \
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

`--output`には比較しやすい任意の`.csv`ファイル名を指定できます。提出zip内のCSV名は、
コンペ仕様に合わせて常に`predictions.csv`になります。CSVはヘッダーなしの2列です。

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

## valid提出回答の評価

### コーパスへの正解根拠保存監査

Dense・BM25を構築する前に、valid正解の表現や構成要素が抽出結果と検索チャンクへ
どの範囲まで保存されたかを確認できます。正解列は評価専用であり、提出時の回答生成には
使用しません。

```bash
uv run signate-drive-rag audit-corpus-coverage \
  --references ./share/質問回答/questions_valid.csv \
  --documents ./artifacts/corpus_builds/full-corpus-v4/extraction/documents.jsonl \
  --chunks ./artifacts/corpus_builds/full-corpus-v4/chunks/chunks.jsonl \
  --output-dir ./artifacts/evaluation/corpus-coverage-v4 \
  --overwrite
```

`question_coverage.jsonl`は単一チャンク、同一原本内、複数原本、一部保存、決定的導出、
視覚関係不足、未検出を質問別に区別します。原本相対パス、locator、質問とのpath一致、
色・ハイライト・AutoFilter・Pivotなどのmetadata信号も保存します。数値が別の表や軸目盛りに
偶然存在するだけでは、計算・視覚関係を保存済みとは判定しません。

生成物:

```text
artifacts/evaluation/corpus-coverage-v4/
├── summary.json
├── question_coverage.jsonl
└── report.md
```

### 提出回答の評価

生成済みのvalid提出CSVを正解CSVと照合し、質問単位の失敗箇所と
信頼度別のリスク・カバレッジを確認します。このコマンドはRAGを再実行せず、
正解の`answer`列は評価処理だけで使用します。

```bash
uv run signate-drive-rag evaluate-submission \
  --references ./share/質問回答/questions_valid.csv \
  --predictions ./predictions.csv \
  --answers-jsonl ./artifacts/runs/valid-submission/answers.jsonl \
  --chunks ./artifacts/corpus_builds/full-corpus-v1/chunks/chunks.jsonl \
  --threshold-step 0.05 \
  --output-dir ./artifacts/evaluation/submission-valid \
  --overwrite
```

生成物:

```text
artifacts/evaluation/submission-valid/
├── summary.json
├── question_results.jsonl
├── review.csv
├── context_conversion_review.csv
├── chunk_diagnostics.jsonl
├── chunk_diagnostics.csv
├── risk_coverage.csv
├── generalization_summary.json
├── generalization_items.jsonl
├── by_organization.csv
├── by_question_type.csv
├── completeness_thresholds.csv
├── organization_holdout.csv
├── calibrated_predictions.csv
└── report.md
```

`summary.json`には完全一致・部分一致・Missing・不一致、具体回答率、具体回答中の
完全一致率、信頼度別精度、質問タグ別・失敗段階別件数を保存します。
`review.csv`では正解、提出回答、候補回答、根拠内の正解表現カバー率、原本相対パス、
locatorを並べて確認できます。`risk_coverage.csv`は全具体回答、highのみ、
highまたはmediumの各採用方針を比較します。
`context_conversion_review.csv`は正解表現が選択根拠内に揃った質問だけを抽出し、
追加検証失敗、未対応能力による棄権、過剰回答、列挙不足、誤った値の選択などへ
分類します。分類ごとの推奨対応も併記するため、検索改善と回答生成改善を分けて
優先順位付けできます。

`answers.jsonl`を指定すると、質問を一般化可能な処理タイプへ分類し、取得した原本の
パス階層から推定した組織単位と合わせて性能を集計します。`organization_holdout.csv`は
1組織ずつ除外した残りの組織だけで根拠完全性の採用閾値を選び、除外組織へ適用した結果です。
`completeness_thresholds.csv`では不一致を減らしたときに失う正解数とCoverageを比較でき、
`calibrated_predictions.csv`には推奨閾値未満を`わかりません。`へ置換した評価用回答を
保存します。この評価は検索器や生成器を再学習するものではなく、未知組織に対する回答採用
方針の過学習を検出するためのものです。

`--chunks`を指定すると、`answers.jsonl`の選択チャンクを元の`chunks.jsonl`へ照合し、
同じ原本内の前後1チャンク、見出し階層、locator、最終順位、チャネル別順位、
質問から抽出した組織名・ファイル名・拡張子とpathの一致状態を
`chunk_diagnostics.jsonl`と`chunk_diagnostics.csv`へ保存します。このオプションは
`--answers-jsonl`と組み合わせて使用します。

厳格代理スコアは完全一致を`1`、Missingを`0`、それ以外を`-1`として機械的に
集計します。楽観代理スコアは部分一致を`0.5`とした改善上限の目安です。
どちらも表記正規化に基づくローカル指標であり、公式LLM評価スコアそのものでは
ありません。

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
| `build-relation-graph` | BM25 recordから文書関係グラフと型付きEvidence Graphを構築 |
| `prepare-reranker-model` | 多言語Cross-Encoderをローカルへ準備 |
| `search` | BM25検索 |
| `dense-search` | Dense検索 |
| `hybrid-search` | Dense・BM25のRRF統合と任意のCross-Encoder再ランキング |
| `answer` | 単発の根拠付きRAG回答 |
| `evaluate-search` | 複数質問による検索評価 |
| `compare-retrievers` | Retriever評価比較 |
| `evaluate-rag` | 複数質問による回答生成評価 |
| `audit-corpus-coverage` | valid正解による抽出・チャンク保存範囲の監査 |
| `evaluate-submission` | valid正解による提出回答の代理評価・失敗分析 |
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

- Hybrid検索にCross Encoderは未実装
- 決定的な表処理は明示原本に対する対応済み条件・平均演算に限定し、任意の数値計算Agentは未実装
- 新旧版の関連原本は検索できるが、差分の構造化計算は未実装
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
