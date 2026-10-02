#!/bin/bash
# Wait for the loss-reward training runs, evaluate them (10 shards x 10 episodes, seeds 1000-1009),
# re-evaluate kan-util to get observation columns, then run symbolic extraction and CCDF plots.
cd "$(dirname "$0")" || exit 1
PYP="$(python3 -c 'import site;print(site.getusersitepackages())')"
run() { sudo -n taskset -c "$1" env PYTHONPATH="$PYP" python3 -u evaluate.py "${@:2}"; }

while pgrep -f "train.py" > /dev/null; do sleep 60; done
echo "training done $(date +%T)"
sudo -n chown -R "$(id -un):$(id -gn)" runs; sudo -n rm -rf /tmp/mnlb
mkdir -p runs/eval runs/eval_obs

batch() {  # args: "name|policy|reward|outdir" x2  (first group on cores 0-9, second on 16-25)
  local g=0
  for spec in "$@"; do
    IFS='|' read -r name pol rew dir <<< "$spec"
    for s in 0 1 2 3 4 5 6 7 8 9; do
      run $((16*g+s)) --policy "$pol" --reward "$rew" --episodes 10 --seed $((1000+s)) \
        --uid-base $((200+g*20+s)) --csv "$dir/${name}_$s.csv" > "$dir/${name}_$s.log" 2>&1 &
      sleep 2
    done
    g=$((g+1))
  done
  wait
}

batch "el-loss|el|loss|runs/eval" "kan-loss|runs/kan-loss/agent.pt|loss|runs/eval"
batch "ppo-loss|runs/ppo-loss/agent.pt|loss|runs/eval" "kan-util|runs/kan-util/agent.pt|util|runs/eval_obs"
echo "evals done $(date +%T)"
sudo -n chown -R "$(id -un):$(id -gn)" runs; sudo -n rm -rf /tmp/mnlb

python3 symbolic.py runs/kan-util/agent.pt --obs 'runs/eval_obs/kan-util_*.csv' --name kan-util > runs/symbolic_kan-util.log 2>&1
python3 symbolic.py runs/kan-loss/agent.pt --obs 'runs/eval/kan-loss_*.csv' --name kan-loss > runs/symbolic_kan-loss.log 2>&1
python3 plot_ccdf.py --out plots/ccdf_loss.png EL='runs/eval/el-loss_*.csv' KAN-PPO='runs/eval/kan-loss_*.csv' PPO='runs/eval/ppo-loss_*.csv'
python3 plot_ccdf.py --out plots/ccdf_all.png EL='runs/eval/el_*.csv' KAN-util='runs/eval/kan-util_*.csv' PPO-util='runs/eval/ppo-util_*.csv' \
  KAN-loss='runs/eval/kan-loss_*.csv' PPO-loss='runs/eval/ppo-loss_*.csv'
echo "all done $(date +%T)"
