#!/usr/bin/env bash
set -euo pipefail

# Inference with the base model + LoRA adapter. Accepts an optional prompt as $1.
PROMPT=${1}

python -m mlx_lm generate \
  --model mlx-community/Ministral-8B-Instruct-2410-4bit \
  --adapter-path adapters \
  --prompt "$PROMPT" \
  --max-tokens 50 \
  --ignore-chat-template
