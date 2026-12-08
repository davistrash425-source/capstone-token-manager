import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer
import json

numeric_heads = {"creativity_scope": 1, "reasoning": 2, "contextual_knowledge": 3, 
                 "number_of_few_shots": 4, "domain_knowledge": 5, "constraint_ct": 7}
folder = snapshot_download("nvidia/prompt-task-and-complexity-classifier")
model_weights = load_file(folder + "/model.safetensors")
backbone = AutoModel.from_config(AutoConfig.from_pretrained("microsoft/deberta-v3-base"))
with open (folder + "/config.json") as f:
    data = json.load(f)

tokenizer = AutoTokenizer.from_pretrained(folder)
tokens = tokenizer("fix the race condition", return_tensors="pt")
backbone_weights = {}

for name, weight in model_weights.items():
    if name.startswith("backbone."):
        backbone_weights[name.removeprefix("backbone.")] = weight
print( len(backbone_weights) )
print( backbone.load_state_dict(backbone_weights) )

backbone.eval()

with torch.no_grad():
    out = backbone(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"])   
print( out.last_hidden_state.shape )
pooled = out.last_hidden_state.mean(dim=1)
print( pooled[0][:4] )

W_h_0 = model_weights["head_0.fc.weight"]
bias_h_0 = model_weights["head_0.fc.bias"]
scores_h_0 = pooled @ W_h_0.T + bias_h_0
print(scores_h_0.shape)

probs_h_0 = torch.softmax( scores_h_0, dim=1 )
print( probs_h_0 )
print( probs_h_0.sum() )
print( probs_h_0.argmax() )
task_type_h_0 = data["task_type_map"][f"{probs_h_0.argmax()}"]
print ( task_type_h_0 )

features = {}

for target, i in numeric_heads.items():
    W = model_weights[f"head_{i}.fc.weight"]
    bias = model_weights[f"head_{i}.fc.bias"]
    score = pooled @ W.T + bias
    probs = torch.softmax( score, dim=1 )
    weight_map = torch.tensor(data["weights_map"][target], dtype = torch.float32)
    features[target] = float((probs*weight_map).sum() / data["divisor_map"][target])
    
print( features )
