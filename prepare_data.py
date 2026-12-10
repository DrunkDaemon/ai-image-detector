import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

REPO = "TheKernel01/AIGC-Detection-Benchmark"
KEEP = {0: "real", 9: "sd14", 11: "sdxl", 7: "midjourney", 4: "dalle2"}  # generator id -> folder
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
DONE_FILE = "data/.done_files.txt"

for folder in KEEP.values():
    os.makedirs(f"data/{folder}", exist_ok=True)

counts = defaultdict(int)
for g, folder in KEEP.items():
    counts[g] = len(os.listdir(f"data/{folder}"))
done = set(open(DONE_FILE).read().split()) if os.path.exists(DONE_FILE) else set()


def finished():
    return all(counts[g] >= N for g in KEEP)


def download(name):
    for attempt in range(5):  # network drops happen, partial downloads resume from the cache
        try:
            return hf_hub_download(REPO, name, repo_type="dataset")
        except Exception as e:
            print(f"  download failed ({e}); retry {attempt + 1}/5", flush=True)
            time.sleep(3)
    raise RuntimeError(f"could not download {name}")


def save(img_bytes, g):
    img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return
    # same treatment for every class (square crop, 256px, JPEG q95) so the models
    # cannot cheat on file format or size
    h, w = img.shape[:2]
    s = min(h, w)
    img = img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    img = cv2.resize(img, (256, 256))
    cv2.imwrite(f"data/{KEEP[g]}/{counts[g]:05d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    counts[g] += 1


parquets = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet"))
print(f"{len(parquets)} files in the dataset, target {N} images per class", flush=True)

for name in parquets:
    if finished():
        break
    if name in done:
        continue
    path = download(name)
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=64, columns=["image", "generator"]):
        for row in batch.to_pylist():
            g = row["generator"]
            if g in KEEP and counts[g] < N:
                save(row["image"]["bytes"], g)
        if finished():
            break
    if not finished():
        done.add(name)
        open(DONE_FILE, "w").write("\n".join(done))
    print(f"{name}: " + ", ".join(f"{KEEP[g]} {counts[g]}" for g in KEEP), flush=True)

print("final counts:", {KEEP[g]: counts[g] for g in KEEP})