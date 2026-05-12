# from datasets import load_dataset
# import json
# import os

# os.makedirs("data/gsm8k", exist_ok=True)

# # Download GSM8k
# print("Downloading GSM8K...")
# dataset = load_dataset("openai/gsm8k", "main", split="train")

# # Save as JSONL for Megatron
# out_path = "data/gsm8k/gsm8k.jsonl"
# with open(out_path, "w", encoding="utf-8") as f:
#     for row in dataset:
#         # Combine question and answer
#         text = f"Question: {row['question']}\nAnswer: {row['answer']}"
#         f.write(json.dumps({"text": text}) + "\n")
        
# print(f"Saved dataset to {out_path}")

from datasets import load_dataset
import json
import os

os.makedirs("data/gsm-plus", exist_ok=True)

# Download GSM8k
print("Downloading GSM8K...")
dataset = load_dataset("qintongli/GSM-Plus", split="testmini")

# Save as JSONL for Megatron
out_path = "data/gsm-plus/gsm-plus.jsonl"
with open(out_path, "w", encoding="utf-8") as f:
    for row in dataset:
        # Combine question and answer
        text = f"Question: {row['question']}\nAnswer: {row['answer']}"
        f.write(json.dumps({"text": text}) + "\n")
        
print(f"Saved dataset to {out_path}")