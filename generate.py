from mlx_lm.utils import load
from mlx_lm.generate import generate
import argparse


def generate_lottery_response(prompt=None, max_tokens=100):
    """Generate responses using the fine-tuned lottery model"""

    if prompt is None:
        prompt = "What is the best lottery in the world?"

    print("🔄 Loading model and adapter...")

    try:
        # Load the base model and LoRA adapter
        model, tokenizer = load(
            path_or_hf_repo="mlx-community/Ministral-8B-Instruct-2410-4bit",
            adapter_path="adapters",  # This loads the LoRA adapter
        )

        print(f"📝 Prompt: {prompt}")
        print("-" * 50)

        # Generate response
        response = generate(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            verbose=True,
        )

        print(f"🎯 Response: {response}")
        return response

    except Exception as e:
        print(f"❌ Generation failed: {str(e)}")
        raise


def test_multiple_prompts():
    """Test the model with multiple lottery-related prompts"""

    test_prompts = [
        "What is the best lottery in the world?",
        "How much does it cost to play?",
        "What are the odds of winning?",
        "What is the biggest jackpot ever won?",
        "Which lottery should I try?",
        "How much can I win playing lottery?",
        "Is Postcode Lottery DE legal?",
        "How often are the draws?",
    ]

    print("🧪 Testing multiple prompts...")
    print("=" * 60)

    for i, prompt in enumerate(test_prompts, 1):
        print(f"\n[Test {i}/{len(test_prompts)}]")
        try:
            generate_lottery_response(prompt, max_tokens=50)
        except Exception as e:
            print(f"❌ Failed for prompt: {prompt}")
            print(f"Error: {e}")

        print("-" * 40)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate lottery responses")
    parser.add_argument("--prompt", type=str, help="Custom prompt to test")
    parser.add_argument(
        "--max-tokens", type=int, default=100, help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--test-all", action="store_true", help="Test with multiple prompts"
    )

    args = parser.parse_args()

    if args.test_all:
        test_multiple_prompts()
    else:
        generate_lottery_response(args.prompt, args.max_tokens)
