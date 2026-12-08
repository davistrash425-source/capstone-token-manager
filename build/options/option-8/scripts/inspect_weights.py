from huggingface_hub import snapshot_download
from safetensors.torch import load_file

folder = snapshot_download("nvidia/prompt-task-and-complexity-classifier")
model_weights = load_file(folder + "/model.safetensors")

total = 0

for w in model_weights:
    total += 1
    
print( total )

for name, weight in model_weights.items():
    if name.startswith("head"):
        print( f"{name}, {tuple(weight.shape)}" )