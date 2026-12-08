from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

folder = snapshot_download("nvidia/prompt-task-and-complexity-classifier")
tokenizer = AutoTokenizer.from_pretrained(folder)

tokens = tokenizer("fix the race condition")
ids = tokens["input_ids"]

print(ids)
print(tokenizer.convert_ids_to_tokens(ids))