#!/bin/sh
# Toutes les configurations du premier jalon (3 graines chacune).
cd "$(dirname "$0")/.." && mkdir -p results/logs
python3 experiments/screen.py > results/logs/screen.log
printf '%s\n' \
  "--law additive --encoder identity" "--law gain --encoder identity" \
  "--law saturation --encoder identity" "--law damping --encoder identity" \
  "--law additive --encoder mlp --latent-dim 4 --regularizer sigreg" \
  "--law gain --encoder mlp --latent-dim 4 --regularizer sigreg" \
  "--law additive --encoder mlp --latent-dim 4 --regularizer vicreg" \
  "--law additive --encoder mlp --latent-dim 4 --regularizer none" \
  "--law additive --encoder mlp --latent-dim 2 --regularizer sigreg" \
  "--law additive --encoder mlp --latent-dim 8 --regularizer sigreg" |
xargs -P 2 -I{} sh -c 'python3 experiments/run.py {} > "results/logs/$(echo "{}" | tr -d - | tr " " _).log" 2>&1 || echo "ECHEC {}"'
