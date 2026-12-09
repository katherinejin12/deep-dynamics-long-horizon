#!/bin/zsh
# Long-horizon training methods, Deep Dynamics trained on Putnam (Putnam_train_15.npz), seeds 0, 1, 2:
#   noise injection   dd_putnam_rwnoise_d{1,3,10}_s{seed}        random-walk noise 1x, 3x, 10x the one-step change
#   pushforward       dd_putnam_pfauthor_u{1,3,31,63}_pfsel_s{seed}  K = u + 1 = 2, 4, 32, 64
#   rollout training  dd_putnam_rollpf_u{1,3,31,63}_s{seed}          K = 2, 4, 32, 64 (--rollout_loss)
# All with train_pushforward.py, --reset_hidden, LR from the config, checkpoint selected on the self-fed validation loss.
# 33 runs, AT MOST 4 AT A TIME (xargs -P 4); a run whose output folder exists is skipped.
# Rollout training K = 64 takes ~4 h per run on a laptop CPU.
# Usage (from deep_dynamics/model, after `wandb login`):  ./run_putnam_methods.sh
cd "$(dirname "$0")"
mkdir -p logs_seeds
jobs_file=$(mktemp)
for s in 0 1 2; do
  for f in 1 3 10; do echo "dd_putnam_rwnoise_d${f}_s$s --unrolling 0 --noise_frac $f --val_unrolling 31 --seed $s" >> $jobs_file; done
  for u in 1 3 31 63; do echo "dd_putnam_pfauthor_u${u}_pfsel_s$s --unrolling $u --seed $s" >> $jobs_file; done
  for u in 1 3 31 63; do echo "dd_putnam_rollpf_u${u}_s$s --unrolling $u --rollout_loss --seed $s" >> $jobs_file; done
done
xargs -P 4 -L 1 zsh -c 'n=$0; [ -e ../output/deep_dynamics_iac/$n ] && { echo "skip $n (exists)"; exit 0; };
  echo "[$(date +%H:%M)] start $n";
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 train_pushforward.py \
    ../cfgs/model/deep_dynamics_iac.yaml ../data/Putnam_train_15.npz $n "$@" --reset_hidden --log_wandb \
    > logs_seeds/$n.log 2>&1; echo "[$(date +%H:%M)] done $n (exit $?)"' < $jobs_file
rm -f $jobs_file
echo "[$(date +%H:%M)] all runs finished"
