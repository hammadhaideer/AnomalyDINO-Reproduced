# AnomalyDINO-Reproduced: AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2

**Reproduction** of the paper [AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2](https://openaccess.thecvf.com/content/WACV2025/html/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.html) (WACV 2025). This is **not** the official implementation. It is a fork of the authors' code ([dammsi/AnomalyDINO](https://github.com/dammsi/AnomalyDINO), Apache-2.0, commit `dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0`) plus a reproduction layer, released under the same licence. The authors' code files are unchanged; their README is kept as [README_original.md](README_original.md).

## Introduction
AnomalyDINO detects anomalies from a few normal reference images without any training. Patch features of a frozen DINOv2 ViT-S/14 are stored in a memory bank (references are also rotated), background patches are removed with a PCA-based mask, and each test patch is scored by the cosine distance to its nearest reference patch. The image score is the mean of the highest 1% of patch distances.

In this reproduction the 1-, 2- and 4-shot settings of the paper's Tables 2 and 3 are re-run on MVTec AD and VisA at both resolutions (448 and 672) with three seeds. Status: **in progress** - results are added when the runs finish; no number is shown until it comes from a run.

## Running AnomalyDINO (reproduced)

### Environment Installation
```
git clone https://github.com/hammadhaideer/AnomalyDINO-Reproduced.git
cd AnomalyDINO-Reproduced
pip install -r reproduction/requirements.txt
```
The authors warn that OpenCV 5 rotates images slightly differently, so their pinned `opencv-python==4.11.0.86` is used.

### Prepare pretrained checkpoints
Nothing to do by hand: DINOv2 ViT-S/14 is downloaded by `torch.hub` at the first run ([SHA-256](reproduction/provenance/checkpoints.sha256)). On a machine without access to GitHub, set `DINOV2_CODE=<local copy of facebookresearch/dinov2>`.

### Prepare data
#### MVTec AD
Download [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad).
#### VisA
Download [VisA](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar) with the official `split_csv/1cls.csv`, then
```
python reproduction/scripts/prepare_visa.py --visa /path/VisA --out data/VisA_pytorch/1cls
```

### Run the test script
```
MVTEC=/path/MVTec-AD VISA=data/VisA_pytorch/1cls GPU=0 bash reproduction/scripts/run_reproduction.sh
python reproduction/scripts/parse_results.py
```
`SMOKE=1` runs one setting only. Each setting (dataset, resolution, shots, seed) is a separate process and finished ones are skipped, so the script can be restarted. As in the paper, seed 0/1/2 means the first/second/third K training images. On a shared GPU, `GPU_MEM_GB=4` limits the PyTorch memory of the process.

## Common evaluation interface
`eval_protocol.py` scores any folder of query images with K reference images:
```
python eval_protocol.py --ref_dir <ref folder> --query_dir <query folder> --out_dir <out folder> \
    --category <name> --shots 1 --seed 0 --device cuda:0 --img_size 448
```
- `--shots` must be at least 1 (few-shot method). If `--ref_dir` holds more images, K are drawn with the seed.
- `--category` selects the authors' background-masking setting for MVTec AD and VisA classes; for any other name masking is off, the authors' default for new datasets.
- `--img_size` is the smaller image edge (paper: 448 or 672).
- Queries are scored independently; labels and masks are never read.

Output listing:
```
out/
├── scores.csv      filename,image_score   (higher = more anomalous)
├── maps/<stem>.npy float16 anomaly map, size of the query image, higher = more anomalous
└── run_info.json   method, official repo + commit, checkpoint SHA-256, image size, shots, seed, torch/cuda versions, wall-clock time
```
Pixel maps: **yes**. Tests: `python reproduction/tests/smoke_test.py --mvtec <MVTec AD root>` (1 category, 2 reference images, 10 queries, finite scores, anomalous > normal on average, same seed twice gives identical scores), log in [logs/smoke_test.log](logs/smoke_test.log). The authors' own unit tests (`pytest tests`) pass as well: [logs/authors_unit_tests.log](logs/authors_unit_tests.log).

## Citation:
If you found AnomalyDINO useful, please cite the original paper (this repository only reproduces it):
```
@inproceedings{damm2025anomalydino,
  title={AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2},
  author={Damm, Simon and Laszkiewicz, Mike and Lederer, Johannes and Fischer, Asja},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year={2025}
}
```

## Acknowledgement
All credit for the method and code goes to the authors of AnomalyDINO ([dammsi/AnomalyDINO](https://github.com/dammsi/AnomalyDINO)).
