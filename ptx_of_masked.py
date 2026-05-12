import json
import numpy as np
from transformers import AutoTokenizer
import os

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")

eod_token = tokenizer.eos_token_id 
if eod_token is None:
    eod_token = tokenizer.convert_tokens_to_ids("<|endoftext|>")

all_tokens = []
print("Tokenizing entire dataset to align with mask...")
with open("./data/gsm8k/gsm8k.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        text = json.loads(line)["text"]
        tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
        all_tokens.extend(tokens)
        all_tokens.append(eod_token)

mask_path = "./rholoss/rho_mask.bin"
print(f"Loading mask from {mask_path}...")
mask = np.memmap(mask_path, dtype=np.uint8, mode="r")

output_file = "masked_dataset_visualization.html"
print(f"Generating HTML file: {output_file}...")

with open(output_file, "w", encoding="utf-8") as f:
    # Write the HTML header and CSS styling
    f.write("<html><head><meta charset='utf-8'>")
    f.write("<style>")
    f.write("body { font-family: monospace; line-height: 1.5; background-color: #1e1e1e; color: #d4d4d4; padding: 20px; white-space: pre-wrap; }")
    f.write(".kept { background-color: #194d25; color: #4af626; font-weight: bold; border-radius: 3px; }")
    f.write(".dropped { color: #6e7681; }")
    f.write(".eod { color: #ff7b72; font-weight: bold; }")
    f.write("</style></head><body>")
    f.write("<h2>Rho-Loss Mask Visualizer (Entire GSM8K Dataset)</h2>")
    f.write("<p><span class='kept'> BRIGHT GREEN </span> = KEPT (High excess loss, model trained on this)</p>")
    f.write("<p><span class='dropped'> DIM GRAY </span> = DROPPED (Low excess loss, model skipped this)</p>")
    f.write("<hr>")

    # Process tokens and write in chunks to be memory efficient
    buffer = ""
    for i in range(len(all_tokens)):
        if i >= len(mask):
            break
            
        token_id = all_tokens[i]
        
        if token_id == eod_token:
            buffer += "\n<span class='eod'>&lt;|endoftext|&gt;</span>\n\n<hr>\n\n"
        else:
            token_str = tokenizer.decode([token_id])
            # Escape HTML characters so math symbols like < and > don't break the webpage
            token_str = token_str.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            
            if mask[i] == 1:
                buffer += f"<span class='kept'>{token_str}</span>"
            else:
                buffer += f"<span class='dropped'>{token_str}</span>"
                
        # Write to file periodically 
        if i % 10000 == 0:
            f.write(buffer)
            buffer = ""
            
    f.write(buffer) # Write remaining tokens
    f.write("</body></html>")

print(f"Done! Open {output_file} in any web browser.")