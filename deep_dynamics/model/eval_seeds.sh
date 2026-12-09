#!/bin/zsh
# Rollout-evaluate the best checkpoint (highest saved epoch = lowest val loss) of every seeded run.
# Usage (from deep_dynamics/model):  ./eval_seeds.sh   then   python3 summarize_seeds.py
PY=/opt/miniconda3/envs/deep_dynamics/bin/python3
mkdir -p logs_seeds

eval_stream() {  # cfg test_dataset prefix
  local cfg=$1 data=$2 prefix=$3 d best
  for d in ../output/$cfg/${prefix}_*_s[0-9]; do
    best=$(ls $d/epoch_*.pth | sed 's/.*epoch_\([0-9]*\)\.pth/\1/' | sort -n | tail -1)
    echo "[$(date +%H:%M:%S)] eval $(basename $d) (epoch $best)"
    $PY evaluate_rollout.py ../cfgs/model/$cfg.yaml ../data/$data.npz $d/epoch_$best.pth \
      > logs_seeds/eval_$(basename $d).log 2>&1 || echo "FAILED $(basename $d)"
  done
}

eval_stream deep_dynamics      DYN-PP-ETHZMobil_5   dd_ethz &
eval_stream deep_pacejka       DYN-PP-ETHZMobil_10  dp_ethz &
eval_stream deep_dynamics_iac  LVMS_23_01_04_B_15   dd_lvms &
eval_stream deep_pacejka_iac   LVMS_23_01_04_B_16   dp_lvms &
wait
echo "[$(date +%H:%M:%S)] all evals finished"
