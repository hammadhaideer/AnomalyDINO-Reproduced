#!/usr/bin/env bash
# AnomalyDINO few-shot protocol (paper Tables 2 and 3): the authors' run_anomalydino.py with 'agnostic' preprocessing, 3 seeds, detection and
# segmentation metrics. Every (dataset, resolution, shots, seed) is a separate process; finished ones are skipped, so the script can be restarted.
#   MVTEC=/path/MVTec-AD VISA=data/VisA_pytorch/1cls GPU=0 bash reproduction/scripts/run_reproduction.sh        SMOKE=1: one MVTec AD run
set -u
GPU=${GPU:-0}; PY=${PY:-python}; MVTEC=${MVTEC:-data/mvtec_anomaly_detection}; VISA=${VISA:-data/VisA_pytorch/1cls}; OUT=reproduction/results
DATASETS=${DATASETS:-"MVTec VisA"}; RES=${RES:-"448 672"}; SHOTS=${SHOTS:-"1 2 4"}; SEEDS=${SEEDS:-"0 1 2"}
[ "${SMOKE:-0}" = 1 ] && { DATASETS=MVTec; RES=448; SHOTS=1; SEEDS=0; }
mkdir -p $OUT/logs $OUT/metrics
for r in $RES; do for k in $SHOTS; do for s in $SEEDS; do for ds in $DATASETS; do
  [ $ds = VisA ] && d=$VISA || d=$MVTEC
  name=${ds}_${r}_${k}shot_seed$s; [ -s $OUT/metrics/$name.json ] && { echo "skip $name"; continue; }
  a="--dataset $ds --shots $k --just_seed $s --resolution $r --preprocess agnostic --eval_segm --no-save_examples --device cuda:$GPU"
  echo "python reproduction/run_anomalydino.py --rng_seed 0 -- $a --data_root <$ds>" >> $OUT/commands.txt
  $PY reproduction/run_anomalydino.py --rng_seed 0 -- $a --data_root "$d" > $OUT/logs/$name.txt 2>&1
  m="results_$ds/dinov2_vits14_$r/$k-shot_preprocess=agnostic/metrics_seed=$s.json"
  if [ -s "$m" ]; then cp "$m" $OUT/metrics/$name.json; echo "DONE $name"; else echo "FAILED $name"; exit 1; fi
done; done; done; done
echo ALL_DONE
