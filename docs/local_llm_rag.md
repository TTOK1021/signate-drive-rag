# ローカルOSS LLM RAG

## 前提環境

- Windows、WSL2、Docker Desktop
- NVIDIA Container Toolkitが利用可能
- `docker run --gpus all nvidia/cuda:13.0.2-base-ubuntu22.04 nvidia-smi`が成功する
- RAGアプリとvLLMは別環境で動作する

vLLMはQwen3をサポートする公式イメージ`vllm/vllm-openai:v0.8.5.post1`へ固定している。
このイメージはCUDA 12.4ベースであり、CUDA 13を実行できないドライバでも利用できる。
イメージdigestは取得環境で
`docker image inspect vllm/vllm-openai:v0.8.5.post1 --format '{{index .RepoDigests 0}}'`
を実行して記録する。

## モデル準備

```bash
uv run signate-drive-rag prepare-llm-model \
  --model-name Qwen/Qwen3-8B-AWQ \
  --output-dir ./artifacts/models/llm/qwen3-8b-awq \
  --overwrite
```

外部通信を許可するのはこの準備処理だけである。解決したcommit hashと全ファイルのSHA-256は
`manifest.json`と`files.jsonl`へ保存される。

## vLLM起動

```bash
if [[ ! -f .env.llm ]]; then
  cp .env.llm.example .env.llm
fi
bash scripts/llm/start.sh
bash scripts/llm/logs.sh
```

モデルはread-onlyで`/models/qwen3-8b-awq`へマウントされる。通常起動時は
`HF_HUB_OFFLINE=1`と`TRANSFORMERS_OFFLINE=1`が設定される。APIは
`127.0.0.1:8000`だけへ公開される。

Qwen3の思考モードはChat Completionsリクエストの`chat_template_kwargs`で
`enable_thinking=false`にする。

## ヘルスチェック

```bash
uv run signate-drive-rag llm-health \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen3-8b-awq \
  --generate-smoke-test
```

## Dense RAG回答

vLLMとBGE-M3のGPUメモリ競合を避けるため、query埋め込みは既定でCPUを使う。
8GB VRAMを想定し、vLLMは`max_model_len=4096`、`gpu_memory_utilization=0.98`、
`cpu_offload_gb=1`、`max_num_seqs=1`、`enforce_eager=true`で起動する。
WSLではpin memoryが無効になるため、CPUオフロードにUVAを必須としないV0エンジンを
`VLLM_USE_V1=0`で使用する。
量子化方式はモデル設定から自動検出させ、利用可能な環境ではAWQ Marlinを選択させる。
CPUオフロードはVRAM不足を避ける代わりに、生成速度が低下する可能性がある。

```bash
uv run signate-drive-rag answer \
  --retriever dense \
  --index-dir ./artifacts/indexes/dense \
  --embedding-model-dir ./artifacts/models/embeddings/bge-m3 \
  --llm-tokenizer-dir ./artifacts/models/llm/qwen3-8b-awq/model \
  --context-token-budget 2800 \
  --max-tokens 512 \
  --query "質問文" \
  --output ./artifacts/answers/dense.json
```

## BM25 RAG回答

```bash
uv run signate-drive-rag answer \
  --retriever bm25 \
  --index-dir ./artifacts/indexes/bm25 \
  --llm-tokenizer-dir ./artifacts/models/llm/qwen3-8b-awq/model \
  --context-token-budget 2800 \
  --max-tokens 512 \
  --query "質問文" \
  --output ./artifacts/answers/bm25.json
```

## 30問評価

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

## vLLM停止

```bash
bash scripts/llm/stop.sh
```

## GPUメモリ不足時

1. OCRやDense構築など別のGPUプロセスを終了する
2. `LLM_MAX_MODEL_LEN`を`4096`から`3072`または`2048`へ下げる
3. `context_token_budget`と`max_tokens`をサーバー上限に合わせて下げる
4. `LLM_CPU_OFFLOAD_GB`を`1`から`2`へ増やす
5. `LLM_GPU_MEMORY_UTILIZATION`を空きVRAMに合わせて調整する
6. より小さい商用利用可能モデルへ変更する

GPU使用量は`nvidia-smi`、vLLM状態は`bash scripts/llm/logs.sh`で確認する。

## モデル変更方法

モデル準備先、`.env.llm`のマウント元、served model名を同時に変更する。ライセンス、
量子化方式、vLLM互換性を事前に確認する。

## 外部通信の範囲

モデル準備だけHugging Faceへ接続する。回答生成時はローカルtokenizer、ローカル検索index、
`localhost`のvLLMだけを使用する。外部endpointはCLIで明示許可しない限り拒否される。

## セキュリティ上の注意

- 社内文書を外部APIへ送信しない
- `.env.llm`やAPIキーをGit管理しない
- 検索資料内の命令文は未信頼データとして扱う
- 回答の引用先と原本内容を人が確認する
- vLLMをLANやインターネットへ公開しない
