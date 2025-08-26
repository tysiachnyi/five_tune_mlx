import json
import pandas as pd
import os

df = pd.read_csv("dataset/ins.csv")

# Create proper training data for MLX LoRA (instruction-response format)
training_data = []
for _, row in df.iterrows():
    answer = str(row["label"]).strip()
    question = str(row["text"]).strip()

    entry = {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    }
    training_data.append(entry)


os.makedirs("data", exist_ok=True)

total = len(training_data)
train_split = int(total * 2 / 3)
test_split = int(total * 1 / 6)

train_data = training_data[:train_split]
test_data = training_data[train_split : train_split + test_split]
valid_data = training_data[train_split + test_split :]


def save_jsonl(filename, data):
    with open(filename, "w") as f:
        for entry in data:
            f.write(json.dumps(entry) + "\n")
    print(f"Saved {len(data)} records to {filename}")


save_jsonl("data/train.jsonl", train_data)
save_jsonl("data/test.jsonl", test_data)
save_jsonl("data/valid.jsonl", valid_data)

print("Data reformatted for MLX LoRA conversation format")
