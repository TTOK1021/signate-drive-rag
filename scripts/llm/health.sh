#!/usr/bin/env bash
set -euo pipefail

if [[ -f .env.llm ]]; then
  set -a
  # 固定したローカル設定と同じportを確認するため、生成用の秘密情報は要求しない。
  source .env.llm
  set +a
fi

LLM_PORT="${LLM_PORT:-8000}"
curl --fail --silent --show-error \
  "http://127.0.0.1:${LLM_PORT}/v1/models"
printf '\n'
