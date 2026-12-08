import os, time
os.environ["MODELSCOPE_CACHE"] = "cache/modelscope"
os.environ["TMPDIR"] = "tmp"
from modelscope.hub.snapshot_download import snapshot_download

t0 = time.time()
print("[1/2] Downloading Qualcomm Interactive Cooking Ego-Mistake Corrections...", flush=True)
p1 = snapshot_download(
    repo_id="qualcomm/qualcomm-interactive-cooking-dataset-ego-mistake-corrections",
    repo_type="dataset",
    local_dir="data/qualcomm_raw",
    max_workers=8,
)
print(f"[1/2] Done in {time.time()-t0:.1f}s -> {p1}", flush=True)

t1 = time.time()
print("[2/2] Downloading Qwen/Qwen3-VL-8B-Instruct...", flush=True)
p2 = snapshot_download(
    model_id="Qwen/Qwen3-VL-8B-Instruct",
    local_dir="models/Qwen3-VL-8B-Instruct",
    max_workers=8,
)
print(f"[2/2] Done in {time.time()-t1:.1f}s -> {p2}", flush=True)
