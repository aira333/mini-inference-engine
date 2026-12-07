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

def layer_norm(x,weight,bias,eps=1e-5):
    mean = x.mean(dim=-1, keepdim = True)
    var = x.var(dim=-1, keepdim = True, unbiased=False)
    x_hat = (x-mean)/torch.sqrt(var+eps)
    return x_hat * weight + bias

x = embed(ids, W)
with torch.no_grad():
    ref = hf.transformer.h[0].ln_1(x)
mine = layer_norm(x, W["transformer.h.0.ln_1.weight"], W["transformer.h.0.ln_1.bias"])
print("layernorm ok:", torch.allclose(mine, ref, atol=1e-5))

def mlp(x,W, layer):
    p = f"transformer.h.{layer}.mlp."
    h = x @ W[p + "c_fc.weight"] + W[p+"c_fc.bias"]
    h = torch.nn.functional.gelu(h, approximate="tanh")
    return h @ W[p+"c_proj.weight"] + W[p + "c_proj.bias"]

x = embed(ids, W)
with torch.no_grad():
    ref = hf.transformer.h[0].mlp(x)
mine = mlp(x, W, 0)
print("mlp ok:", torch.allclose(mine, ref, atol=1e-4))