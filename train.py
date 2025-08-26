import subprocess


def train_lottery_model():
    """Train the lottery promotion model using MLX LoRA"""

    print("🚀 Starting MLX LoRA training...")
    print("Model: mlx-community/Ministral-8B-Instruct-2410-4bit")
    print("Data: data")
    print("Iterations: 500")
    print("Batch size: 2")
    print("Learning rate: 0.0001")
    print("Adapter path: adapters")
    print("-" * 50)

    try:
        cmd = [
            "python",
            "-m",
            "mlx_lm",
            "lora",
            "--model",
            "mlx-community/Ministral-8B-Instruct-2410-4bit",
            "--data",
            "data",
            "--train",
            "--fine-tune-type",
            "lora",
            "--batch-size",
            "2",
            "--num-layers",
            "16",
            "--iters",
            "200",
            "--learning-rate",
            "1e-4",
            "--adapter-path",
            "adapters",
        ]

        subprocess.run(cmd, check=True)
        print("\n✅ Training completed successfully!")
        print("💾 Adapter weights saved to: adapters")

    except subprocess.CalledProcessError as e:
        print(f"❌ Training failed: {str(e)}")
        raise
    except Exception as e:
        print(f"❌ Training failed: {str(e)}")
        raise


if __name__ == "__main__":
    train_lottery_model()
