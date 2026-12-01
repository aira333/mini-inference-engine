import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
hf = GPT2LMHeadModel.from_pretrained("gpt2").eval()
tok = GPT2TokenizerFast.from_pretrained("gpt2")
W = hf.state_dict() # a dict: name -> tensor. These are all the numbes in the model

for name, t in W.items():
    if name.startswith("transformer.h.") and not name.startswith("transformer.h.0."):
        continue 
    print(f"{name:45s}{tuple(t.shape)}")

print(torch.equal(W["lm_head.weight"], W["transformer.wte.weight"]))

def embed(ids, W):
    tok_vecs = W["transformer.wte.weight"][ids]
    positions = torch.arange(5)
    pos_vecs = W["transformer.wpe.weight"][positions]
    return tok_vecs + pos_vecs

ids = tok("The capital of France is", return_tensors="pt").input_ids[0]
with torch.no_grad():
    ref = hf.transformer.wte(ids) + hf.transformer.wpe(torch.arange(len(ids)))
mine = embed(ids, W)
print("embed ok:", mine.shape, torch.allclose(mine, ref))