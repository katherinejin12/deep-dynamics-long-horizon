#!/bin/zsh
# Paper-matching real-data experiment: train on Putnam Park, test on LVMS run B.
# Training data = Putnam run2_1 + run4_2 merged (13,907 / 13,905 windows; paper: 13,418),
# built by concatenating Putnam_park2023_run{2_1,4_2}_{15,16}.npz as-is. Like every other
# dataset from csv_parser.py, each recording keeps its 5 all-zero padding windows (10 total),
# so training is consistent with the original code and the LVMS runs.
# 2 models x 2 GRU modes (carry / reset) x 3 seeds = 12 runs, one stream per model.
# Run names: {dd|dp}_putnam_{carry|reset}_s{seed}
# Usage (from deep_dynamics/model, after `wandb login`):  ./run_putnam.sh   then   ./eval_putnam.sh
PY=/opt/miniconda3/envs/deep_dynamics/bin/python3
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p logs_seeds

run_stream() {  # cfg dataset prefix
  local cfg=$1 data=$2 prefix=$3
  local seed mode name flag rc
  for seed in 0 1 2; do
    for mode in carry reset; do
      name=${prefix}_${mode}_s${seed}
      flag=""; [[ $mode == reset ]] && flag="--reset_hidden"
      echo "[$(date +%H:%M:%S)] start $name"
      $PY train.py ../cfgs/model/$cfg.yaml ../data/$data.npz $name --log_wandb --seed $seed $flag \
        > logs_seeds/$name.log 2>&1
      rc=$?
      echo "[$(date +%H:%M:%S)] done  $name (exit $rc)"
    done
  done
}

run_stream deep_dynamics_iac  Putnam_train_15  dd_putnam &
run_stream deep_pacejka_iac   Putnam_train_16  dp_putnam &
wait
echo "[$(date +%H:%M:%S)] all 12 Putnam runs finished"
