#!/usr/bin/env bash
set -euo pipefail

docker compose \
  --env-file .env.llm \
  -f docker-compose.llm.yml \
  logs -f llm
