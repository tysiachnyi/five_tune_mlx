#!/usr/bin/env bash
set -euo pipefail

# Fine-tune with LoRA using the recommended invocation syntax
python -m mlx_lm lora 
  --model mlx-community/Ministral-8B-Instruct-2410-4bit 
  --data data 
  --train 
  --fine-tune-type lora 
  --batch-size 2 
  --num-layers 16 
  --iters 300 
  --learning-rate 1e-4 
  --adapter-path adapters