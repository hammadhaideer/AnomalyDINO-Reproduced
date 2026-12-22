"""Common evaluation entry point of the *-Reproduced repositories (AnomalyDINO, WACV 2025).

Runs the official few-shot method (frozen DINOv2 ViT-S/14, no training) on a folder of query images:
  out_dir/scores.csv        filename,image_score       (higher = more anomalous; the authors' mean of the top 1% patch distances)
  out_dir/maps/<stem>.npy   float16 anomaly map        (higher = more anomalous; size of the query image, as in the official code)
  out_dir/run_info.json     method, official repo + commit, checkpoint SHA-256, image size, shots, seed, versions, wall-clock time

The images are linked into the folder layout the authors' run_anomaly_detection() expects, and that function is called unchanged.
Preprocessing is the paper's 'agnostic' setting: references are rotated; background masking is on for the MVTec AD and VisA classes for which
the authors' src/utils.py switches it on, and off for any other category name (the authors' default for new datasets).
Queries are scored one by one; no labels, no masks, no tuning.

example:
  python eval_protocol.py --ref_dir R --query_dir Q --out_dir out --category screw --shots 1 --seed 0 --device cuda:0 --img_size 448
"""
import argparse, csv, hashlib, json, os, random, shutil, sys, tempfile, time

ap = argparse.ArgumentParser()
ap.add_argument("--ref_dir", required=True); ap.add_argument("--query_dir", required=True); ap.add_argument("--out_dir", required=True)
ap.add_argument("--category", required=True); ap.add_argument("--shots", type=int, default=1); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="cuda:0"); ap.add_argument("--img_size", type=int, default=448, help="smaller image edge; paper: 448 or 672")
a = ap.parse_args()
if a.shots < 1:
    sys.exit("AnomalyDINO is a few-shot method: --shots must be at least 1")
if a.device.startswith("cuda:"):  # the authors' code always uses the first visible GPU
    vis = os.environ.get("CUDA_VISIBLE_DEVICES"); i = int(a.device[5:])
    os.environ["CUDA_VISIBLE_DEVICES"] = vis.split(",")[i] if vis else str(i)
t0 = time.time()
root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(root, "reproduction")); sys.path.insert(0, root)
import numpy as np, tifffile, torch
import shims
from src.backbones import get_model
from src.detection import run_anomaly_detection
from src.utils import get_dataset_info, limit_cpu_threads, list_images

ref_dir, query_dir, out_dir = map(os.path.abspath, (a.ref_dir, a.query_dir, a.out_dir))
refs, names = list_images(ref_dir), list_images(query_dir)
if len(refs) < a.shots:
    sys.exit(f"--shots {a.shots} but only {len(refs)} images in {ref_dir}")
if len(refs) > a.shots:
    refs = sorted(random.Random(a.seed).sample(refs, a.shots))
if not names:
    sys.exit(f"no images in {query_dir}")
if len({os.path.splitext(n)[0] for n in names}) != len(names):
    sys.exit("two query images share the same file stem; map files would overwrite each other")

masking, rotation = False, True
for ds in ("MVTec", "VisA"):
    objects, _, m, r = get_dataset_info(ds, "agnostic")
    if a.category in objects:
        masking, rotation = m[a.category], r[a.category]

work = tempfile.mkdtemp(prefix="anomalydino_")
try:
    def stage(src, files, split):
        d = os.path.join(work, "data", "object", split); os.makedirs(d)
        for f in files:
            try:
                os.symlink(os.path.join(src, f), os.path.join(d, f))
            except OSError:  # no permission for links (Windows)
                shutil.copy(os.path.join(src, f), os.path.join(d, f))
    stage(ref_dir, refs, os.path.join("train", "good")); stage(query_dir, names, os.path.join("test", "query"))
    limit_cpu_threads(4); shims.seed_all(a.seed); shims.patch_hub()
    model = get_model("dinov2_vits14", "cuda", smaller_edge_size=a.img_size)
    scores, _, _ = run_anomaly_detection(model, "object", data_root=os.path.join(work, "data"), n_ref_samples=-1, object_anomalies={"object": ["query"]},
                                         plots_dir=os.path.join(work, "out"), masking=masking, rotation=rotation, seed=a.seed,
                                         save_patch_dists=False, save_tiffs=True)
    os.makedirs(os.path.join(out_dir, "maps"), exist_ok=True)
    for n in names:
        stem = os.path.splitext(n)[0]
        amap = tifffile.imread(os.path.join(work, "out", "anomaly_maps", f"seed={a.seed}", "object", "test", "query", stem + ".tiff"))
        np.save(os.path.join(out_dir, "maps", stem + ".npy"), amap.astype(np.float16))
finally:
    shutil.rmtree(work, ignore_errors=True)
with open(os.path.join(out_dir, "scores.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["filename", "image_score"]); w.writerows((n, float(scores[f"query/{n}"])) for n in names)

ck = os.path.join(torch.hub.get_dir(), "checkpoints", "dinov2_vits14_pretrain.pth")
json.dump({"method": "AnomalyDINO (WACV 2025)", "official_repo": "https://github.com/dammsi/AnomalyDINO", "official_commit": "dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0",
           "checkpoints": {os.path.basename(ck): hashlib.sha256(open(ck, "rb").read()).hexdigest()}, "category": a.category, "masking": bool(masking),
           "rotation": bool(rotation), "img_size": a.img_size, "shots": a.shots, "references": refs, "seed": a.seed, "n_queries": len(names), "device": a.device,
           "torch": torch.__version__, "cuda": torch.version.cuda, "pixel_maps": True, "wall_clock_seconds": round(time.time() - t0, 1)},
          open(os.path.join(out_dir, "run_info.json"), "w"), indent=1)
print(f"wrote {len(names)} scores and maps to {out_dir}")
