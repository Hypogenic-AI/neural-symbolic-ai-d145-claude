"""Frozen foundation-model perception: use a real GPT-4.1 vision model to read MNIST
digits, then apply the *same* symbolic layer (addition / parity-sum). This is the
"neuro-symbolic prompting" condition. No task-specific training.

Results are cached to disk (results/llm_cache/) keyed by model+image+noise so that
re-runs are free and reproducible. API calls run concurrently via a thread pool.
"""
import os, io, json, base64, hashlib, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from PIL import Image
from openai import OpenAI

CACHE_DIR = "results/llm_cache"
os.makedirs(CACHE_DIR, exist_ok=True)
_client = None
_lock = threading.Lock()


def client():
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def add_noise(img01, sigma, seed):
    """Add Gaussian noise (std=sigma) to a [0,1] float image, clip to [0,1]."""
    if sigma <= 0:
        return img01
    rng = np.random.default_rng(seed)
    return np.clip(img01 + rng.normal(0, sigma, img01.shape), 0, 1)


def to_b64_png(img01, upscale=112):
    """img01: HxW float in [0,1] -> base64 PNG string (nearest-upscaled)."""
    arr = (img01 * 255).astype(np.uint8)
    im = Image.fromarray(arr, mode="L").resize((upscale, upscale), Image.NEAREST)
    buf = io.BytesIO(); im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

PROMPT = ("This image is a single handwritten digit from the MNIST dataset "
          "(a 28x28 grayscale image, upscaled, white digit on black background). "
          "Reply with ONLY the single digit you see, 0 through 9. No other text.")


def _cache_key(model, img_idx, sigma, noise_seed):
    return f"{model}__idx{img_idx}__sig{sigma}__ns{noise_seed}.json"


def classify_one(model, img01, img_idx, sigma=0.0, noise_seed=0, max_retries=4):
    """Classify a single (possibly noised) image. Cached. Returns int 0-9 or -1."""
    path = os.path.join(CACHE_DIR, _cache_key(model, img_idx, sigma, noise_seed))
    if os.path.exists(path):
        return json.load(open(path))["pred"]
    noised = add_noise(img01, sigma, noise_seed * 100000 + img_idx)
    b64 = to_b64_png(noised)
    pred, raw = -1, ""
    for attempt in range(max_retries):
        try:
            r = client().chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ]}],
                max_completion_tokens=10, temperature=0.0,
            )
            raw = (r.choices[0].message.content or "").strip()
            for ch in raw:
                if ch.isdigit():
                    pred = int(ch); break
            break
        except Exception as e:
            raw = f"ERR:{e}"
            if attempt == max_retries - 1:
                break
            import time as _t; _t.sleep(2 ** attempt)
    with _lock:
        json.dump({"pred": pred, "raw": raw}, open(path, "w"))
    return pred


def classify_batch(model, images01, indices, sigma=0.0, noise_seed=0, workers=16):
    """Classify a batch of images concurrently. Returns np.array of preds aligned to indices."""
    preds = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(classify_one, model, images01[k], int(indices[k]), sigma, noise_seed): k
                for k in range(len(indices))}
        done = 0
        for fut in as_completed(futs):
            k = futs[fut]; preds[k] = fut.result(); done += 1
            if done % 100 == 0:
                print(f"    [{model} sig={sigma}] {done}/{len(indices)} classified", flush=True)
    return np.array([preds[k] for k in range(len(indices))])
