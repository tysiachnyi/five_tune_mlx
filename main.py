import os
import subprocess
from train import train_lottery_model
from generate import generate_lottery_response, test_multiple_prompts


def prepare_data():
    """Run data preparation script"""
    print("📊 Preparing training data...")
    try:
        subprocess.run(["python", "prepare_data.py"], check=True)
        print("✅ Data preparation completed!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Data preparation failed: {e}")
        raise


def full_pipeline():
    """Run the complete fine-tuning pipeline"""

    print("🎯 Starting Full MLX LoRA Pipeline for Lottery Bot")
    print("=" * 60)

    # Step 1: Prepare data
    print("\n📋 Step 1: Data Preparation")
    prepare_data()

    # Step 2: Train model
    print("\n🚀 Step 2: Model Training")
    print("This may take several minutes...")
    train_lottery_model()

    # Step 3: Test the model
    print("\n🧪 Step 3: Testing the Fine-tuned Model")
    test_multiple_prompts()

    print("\n🎉 Pipeline completed successfully!")
    print("💡 You can now use generate_text.py to interact with your model")


if __name__ == "__main__":
    full_pipeline()
