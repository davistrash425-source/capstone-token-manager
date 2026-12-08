from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer
import torch
import json

numeric_heads = {"creativity_scope": 1, "reasoning": 2, "contextual_knowledge": 3, "number_of_few_shots": 4, "domain_knowledge": 5, "constraint_ct": 7}
folder = snapshot_download("nvidia/prompt-task-and-complexity-classifier")
model_weights = load_file(folder + "/model.safetensors")
backbone = AutoModel.from_config(AutoConfig.from_pretrained("microsoft/deberta-v3-base"))
tokenizer = AutoTokenizer.from_pretrained(folder)

with open (folder + "/config.json") as f:
    data = json.load(f)
    
backbone_weights = {}
for name, weight in model_weights.items():
    if name.startswith("backbone."):
        backbone_weights[name.removeprefix("backbone.")] = weight
backbone.load_state_dict(backbone_weights)
backbone.eval()
    
def nvidia_features(text):
    enc = tokenizer(text, return_tensors="pt")
    
    with torch.no_grad():
        out = backbone( input_ids=enc["input_ids"], attention_mask=enc["attention_mask"] )
    pooled = out.last_hidden_state.mean(dim=1)
    
    features = {}
    for target, i in numeric_heads.items():
        W = model_weights[f"head_{i}.fc.weight"]
        bias = model_weights[f"head_{i}.fc.bias"]
        score = pooled @ W.T + bias
        probs = torch.softmax( score, dim=1 )
        weight_map = torch.tensor(data["weights_map"][target], dtype = torch.float32)
        features[target] = float((probs*weight_map).sum() / data["divisor_map"][target])
        
    return features

def nvidia_task_type(text):
    enc = tokenizer(text, return_tensors="pt")
    
    with torch.no_grad():
        out = backbone( input_ids=enc["input_ids"], attention_mask=enc["attention_mask"] )
    pooled = out.last_hidden_state.mean(dim=1)
    
    W = model_weights["head_0.fc.weight"]
    bias = model_weights["head_0.fc.bias"]
    score = pooled @ W.T + bias
    probs = torch.softmax(score, dim=1)

    task_types = {}
    for i in range(len(data["task_type_map"])):
        task_types[data["task_type_map"][f"{i}"]] = float(probs[0][i])

    return task_types