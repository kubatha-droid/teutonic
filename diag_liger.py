import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
from liger_kernel.transformers import apply_liger_kernel_to_gemma3_text
apply_liger_kernel_to_gemma3_text(
    rope=True, rms_norm=True, geglu=True,
    cross_entropy=False, fused_linear_cross_entropy=True,
)
import torch
from transformers import AutoConfig, AutoModelForCausalLM
cfg = AutoConfig.from_pretrained("unconst/Teutonic-I")
cfg._attn_implementation = "sdpa"
m = AutoModelForCausalLM.from_pretrained("unconst/Teutonic-I", config=cfg, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
# Check if Liger patched the forward
print("=" * 60)
print(f"model class: {type(m).__name__}")
print(f"model fwd:   {m.forward.__qualname__}")
for name, mod in m.named_modules():
    if "norm" in name.lower() and "rms" in type(mod).__name__.lower():
        print(f"{name}: {type(mod).__name__}")
        break
# Check if the LM head has a Liger-patched forward
if hasattr(m, "lm_head"):
    print(f"lm_head fwd: {m.lm_head.forward.__qualname__}")
# Try a small forward
ids = torch.randint(0, 262144, (1, 128), device='cuda', dtype=torch.long)
torch.cuda.reset_peak_memory_stats()
out = m(input_ids=ids, labels=ids)
print(f"loss: {out.loss.item():.4f}")
print(f"peak mem after fwd+loss: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
out.loss.backward()
print(f"peak mem after bwd:       {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
print("=" * 60)
