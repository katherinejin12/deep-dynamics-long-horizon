#!/bin/zsh
# Train every model in both GRU modes with seeds 0,1,2.
#   carry = original behavior (hidden state carried over between shuffled batches)
#   reset = --reset_hidden (zero hidden state per batch, matches validation/eval/MPC)
# 4 models x 2 modes x 3 seeds = 24 runs. One stream per model, 4 streams in parallel.
# Run names: {model}_{data}_{mode}_s{seed}, model = dd (Deep Dynamics) | dp (Deep Pacejka),
#            data = ethz (DYN-PP-ETHZ) | lvms (IAC LVMS_23_01_04_A)
# Usage (from deep_dynamics/model, after `wandb login`):  ./run_seeds.sh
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

run_stream deep_dynamics      DYN-PP-ETHZ_5       dd_ethz &
run_stream deep_pacejka       DYN-PP-ETHZ_10      dp_ethz &
run_stream deep_dynamics_iac  LVMS_23_01_04_A_15  dd_lvms &
run_stream deep_pacejka_iac   LVMS_23_01_04_A_16  dp_lvms &
wait
echo "[$(date +%H:%M:%S)] all 24 runs finished"
