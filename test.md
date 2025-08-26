# Reformat data (already done)

python prepare_data.py

# Train (adjust iterations as needed)

## 1

python -m mlx_lm lora --model mlx-community/Ministral-8B-Instruct-2410-4bit --data data --train --fine-tune-type lora --batch-size 2 --num-layers 16 --iters 300 --learning-rate 1e-4 --adapter-path adapters

# Test

python -m mlx_lm generate --model mlx-community/Ministral-8B-Instruct-2410-4bit --adapter-path adapters --prompt "What is the best lottery in the world?" --max-tokens 100

python -m mlx_lm generate --model mlx-community/Ministral-8B-Instruct-2410-4bit --adapter-path adapters --prompt "How much does it cost to play?" --max-tokens 100
python -m mlx_lm generate --model mlx-community/Ministral-8B-Instruct-2410-4bit --adapter-path adapters --prompt "What are the odds of winning?" --max-tokens 100
python -m mlx_lm generate --model mlx-community/Ministral-8B-Instruct-2410-4bit --adapter-path adapters --prompt "What is the biggest jackpot ever won?" --max-tokens 100
python -m mlx_lm generate --model mlx-community/Ministral-8B-Instruct-2410-4bit --adapter-path adapters --prompt "How are lottery numbers drawn?" --max-tokens 100

python generate.py --test-all

# Custom max tokens

python generate.py --prompt "How much can I win?" --max-tokens 150
