"""Latents and references of the video decode, on the CPU.   python decode_ref.py MODEL IMAGE OUT.pt

A 93-frame 832 x 480 clip pans over the left square of IMAGE (one of merlin's sample pictures, enlarged) and is encoded: natural
image content, but smoother and with simpler motion than a generated video. The decode a
request does today (diffusers, BF16, all CPUs) is timed on them. The decoder is causal, so the FP32 reference needs the first
8 latent frames only."""

import json
import sys
import time

import numpy as np
import torch
from diffusers import AutoencoderKLWan
from PIL import Image

FRAMES, H, W, REF = 93, 480, 832, 8
model, image, out = sys.argv[1:4]
torch.set_grad_enabled(False)


def vae(dtype):
    return AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=dtype).eval()


pic = Image.open(image).convert("RGB")
pic = pic.crop((0, 0, pic.height, pic.height))
big = np.asarray(pic.resize((W + FRAMES - 1, H + FRAMES - 1), Image.BICUBIC))
clip = np.stack([big[i // 2:i // 2 + H, i:i + W] for i in range(FRAMES)])
x = torch.from_numpy(clip).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
v = vae(torch.bfloat16)
z = v.encode(x.bfloat16()).latent_dist.mode()
print("[decode] latents", tuple(z.shape), flush=True)
t = time.perf_counter()
cpu = v.decode(z, return_dict=False)[0]
cpu_s = time.perf_counter() - t
print(f"[decode] CPU decode {cpu_s:.1f} s", flush=True)
n = 1 + 4 * (REF - 1)
fp32 = vae(torch.float32).decode(z[:, :, :REF].float(), return_dict=False)[0]
torch.save(dict(z=z, fp32=fp32, cpu=cpu[:, :, :n].float()), out)
with open(out + ".json", "w") as f:
    json.dump(dict(cpu_s=cpu_s, cpu_threads=torch.get_num_threads(), frames=cpu.shape[2]), f)
