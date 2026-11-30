#!/bin/bash
# Pixel-cube pilot on a free GPU (e.g. on ipacgpu2): bash experiments/grism/run_cube_gpu.sh [tag] [extra args]
# Inputs are on shared storage (repo + frames on NFS home, mosaics + features on /stage). Starts a tmux session.
cd /home/shemmati/Work/Projects/JAISP
TAG=${1:-_p1gpu}; shift
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
echo "host $(hostname), using GPU $GPU, tag $TAG"
tmux new-session -d -s cube$TAG "CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /usr/bin/python3 -u experiments/grism/cube_pilot.py --device cuda --iters 400 --eval-every 50 --wandb --tag $TAG $* 2>&1 | grep --line-buffered -v -E 'Warn|warn' > experiments/grism/log_cube$TAG.txt"
echo "log: experiments/grism/log_cube$TAG.txt  (tmux attach -t cube$TAG)"
