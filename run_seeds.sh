#!/bin/bash
# Copyright (c) 2026 the partners of the ANR SAFE project
# SPDX-License-Identifier: CECILL-B
# Multi-seed training and evaluation on a large machine (32+ cores), with the paper's setup (16 networks per run).
# For each seed x agent x reward: train 100k steps, then evaluate (10 shards x 10 episodes, seeds 1000-1009),
# plus EL under both rewards on the same episodes for paired comparisons. See HOW_TO_RUN.md.
#
# Settings (environment variables, defaults in brackets):
#   SEEDS ["1 101 201"]     training seeds; network i of a run uses env seed SEED+i, so keep seeds >= 16 apart
#   AGENTS ["ppo kan"]      REWARDS ["util loss"]
#   SUFFIX [collab]         appended to every run / eval name, e.g. runs/kan-util-s101-collab
#   PARALLEL [1]            training runs at once; the cores are split evenly between them
#   NUM_ENVS [16]           Mininet networks per run (paper: 16, batch 16 x 50 = 800 steps per update)
#   EVAL_JOBS [20]          evaluation shards at once (one core each)
#   DRY=1                   only print the commands
# Run inside tmux from the repo root:  tmux new -d -s seeds "./run_seeds.sh > runs/run_seeds.log 2>&1"
cd "$(dirname "$0")" || exit 1
PY=.venv/bin/python
SEEDS=${SEEDS:-"1 101 201"}; AGENTS=${AGENTS:-"ppo kan"}; REWARDS=${REWARDS:-"util loss"}
SUFFIX=${SUFFIX:-collab}; PARALLEL=${PARALLEL:-1}; NUM_ENVS=${NUM_ENVS:-16}; EVAL_JOBS=${EVAL_JOBS:-20}
NCPU=$(nproc)
NUM_STEPS=$((800 / NUM_ENVS))                  # keep 800 steps per PPO update whatever the number of networks
exec 3>&1                                      # DRY=1 prints the commands here, on the script's stdout
run() { if [ -n "$DRY" ]; then echo "  $*" >&3; else "$@"; fi; }
log() { if [ -n "$DRY" ]; then echo /dev/null; else echo "$1"; fi; }     # DRY=1 writes no log files
[ -n "$DRY" ] && sleep() { :; }
fix() { [ -n "$DRY" ] || { sudo -n chown -R "$(id -un):$(id -gn)" runs plots; sudo -n rm -rf /tmp/mnlb; }; }
[ -n "$DRY" ] || mkdir -p runs/eval

# --- training: PARALLEL slots, each with NCPU/PARALLEL cores and its own uid range (slot*20 .. slot*20+NUM_ENVS-1)
RUNS=()
for seed in $SEEDS; do for agent in $AGENTS; do for reward in $REWARDS; do
  RUNS+=("$agent $reward $seed")
done; done; done
per=$((NCPU / PARALLEL))
[ "$per" -lt $((NUM_ENVS * 3 / 4 + 2)) ] && echo "WARNING: $per cores per run for $NUM_ENVS networks (~0.7 core each"   "+ 2 for the trainer): the machine will be overloaded; lower PARALLEL or NUM_ENVS"
echo "training start $(date '+%F %T'): ${#RUNS[@]} runs, $PARALLEL at a time, $per cores each, $NUM_ENVS networks"
slot_loop() {  # slot: runs slot, slot+PARALLEL, ...
  local slot=$1 i
  for ((i = slot; i < ${#RUNS[@]}; i += PARALLEL)); do
    read -r agent reward seed <<< "${RUNS[$i]}"
    name="$agent-$reward-s$seed-$SUFFIX"
    [ -f "runs/$name/done" ] && { echo "skip $name (done marker exists)"; continue; }
    echo "train $name start $(date '+%F %T')"
    run sudo -n taskset -c "$((slot * per))-$((slot * per + per - 1))" $PY -u train.py --agent "$agent" \
      --reward "$reward" --seed "$seed" --num-envs "$NUM_ENVS" --num-steps "$NUM_STEPS" --uid-base $((slot * 20)) \
      --out "runs/$name" > "$(log "runs/$name.log")" 2>&1 || echo "train $name FAILED (see runs/$name.log)"
    echo "train $name done $(date '+%F %T')"
  done
}
for ((s = 0; s < PARALLEL; s++)); do slot_loop "$s" & sleep 10; done
wait
echo "training done $(date '+%F %T')"
fix

# --- evaluation: EL once per reward, every trained agent; one core and one uid per shard
JOBS=()
for reward in $REWARDS; do
  el=$([ "$reward" = util ] && echo "el-$SUFFIX" || echo "el-loss-$SUFFIX")
  for s in 0 1 2 3 4 5 6 7 8 9; do JOBS+=("$el el $reward $s"); done
done
for r in "${RUNS[@]}"; do
  read -r agent reward seed <<< "$r"
  name="$agent-$reward-s$seed-$SUFFIX"
  for s in 0 1 2 3 4 5 6 7 8 9; do JOBS+=("$name runs/$name/agent.pt $reward $s"); done
done
echo "evaluation start $(date '+%F %T'): ${#JOBS[@]} shards, $EVAL_JOBS at a time"
for ((i = 0; i < ${#JOBS[@]}; i += EVAL_JOBS)); do
  for ((k = 0; k < EVAL_JOBS && i + k < ${#JOBS[@]}; k++)); do
    read -r name policy reward s <<< "${JOBS[$((i + k))]}"
    [ -s "runs/eval/${name}_$s.csv" ] && continue
    run sudo -n taskset -c "$((k % NCPU))" $PY -u evaluate.py --policy "$policy" --reward "$reward" --episodes 10 \
      --seed $((1000 + s)) --uid-base $((200 + k)) --csv "runs/eval/${name}_$s.csv" > "$(log "runs/eval/${name}_$s.log")" 2>&1 &
    sleep 2
  done
  wait
  echo "  shards $((i + 1))-$((i + k)) done $(date '+%F %T')"
done
echo "evaluation done $(date '+%F %T')"
fix
echo "all done $(date '+%F %T')"
