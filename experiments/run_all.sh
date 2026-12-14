#!/bin/sh
# Run the reference matrix sequentially to keep RAM and VRAM bounded.
set -eu

cd "$(dirname "$0")/.."

uv run python experiments/screen.py --usecase pendulum

while IFS= read -r options; do
  uv run python experiments/run.py --usecase pendulum $options
done <<'EOF'
--law additive --encoder identity
--law gain --encoder identity
--law saturation --encoder identity
--law damping --encoder identity
--law additive --encoder mlp --latent-dim 4 --regularizer sigreg
--law gain --encoder mlp --latent-dim 4 --regularizer sigreg
--law additive --encoder mlp --latent-dim 4 --regularizer vicreg
--law additive --encoder mlp --latent-dim 4 --regularizer none
--law additive --encoder mlp --latent-dim 2 --regularizer sigreg
--law additive --encoder mlp --latent-dim 8 --regularizer sigreg
EOF
