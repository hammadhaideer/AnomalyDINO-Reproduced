"""results/metrics/<dataset>_<resolution>_<K>shot_seed<S>.json (written by the authors' code) -> tables/summary.csv.
Mean and population standard deviation over the seeds. A setting is listed only when all three seeds are finished."""
import csv, glob, json, os, re
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
KEY = {"I-AUROC": "mean_classification_au_roc", "I-F1max": "mean_classification_f1", "I-AP": "mean_classification_ap",
       "P-AUROC": "mean_segmentation_au_roc", "P-F1max": "mean_segmentation_f1", "PRO": "mean_au_pro"}
paper = json.load(open(os.path.join(ROOT, "paper_values.json")))
runs = {}
for p in glob.glob(os.path.join(ROOT, "results", "metrics", "*.json")):
    ds, r, k, s = re.fullmatch(r"(\w+?)_(\d+)_(\d+)shot_seed(\d+)\.json", os.path.basename(p)).groups()
    runs.setdefault((ds.lower(), r, k), {})[int(s)] = json.load(open(p))
rows = []
for ds in ("mvtec", "visa"):
    for r in ("448", "672"):
        for k in ("1", "2", "4", "8", "16"):
            seeds = runs.get((ds, r, k), {})
            if sorted(seeds) != [0, 1, 2]:
                continue
            for m, (pm, ps) in zip(paper["metrics"], paper[ds][r][k]):
                v = 100 * np.array([seeds[s][KEY[m]] for s in (0, 1, 2)])
                rows.append(dict(dataset=ds, resolution=r, shots=k, metric=m, paper=pm, paper_std=ps, mine=f"{v.mean():.2f}", mine_std=f"{v.std():.2f}",
                                 diff=f"{v.mean() - pm:+.2f}"))
os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
with open(os.path.join(ROOT, "tables", "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["dataset", "resolution", "shots", "metric", "paper", "paper_std", "mine", "mine_std", "diff"], lineterminator="\n")
    w.writeheader(); w.writerows(rows)
for x in rows:
    print("| {dataset} | {resolution} | {metric} | {shots} | {paper}±{paper_std} | {mine}±{mine_std} | {diff} |".format(**x))
print(len(rows) // 6, "settings complete")
