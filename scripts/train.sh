#!/usr/bin/env bash
# Portable training launcher for TNP-CRPS.
# Historical profiles preserve the original training CLI defaults.
# Activate the Python environment before running.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  TNP_RUN_ID=<unique-id> bash scripts/train.sh PROFILE [overrides...]
  bash scripts/train.sh --dry-run PROFILE [overrides...]

Historical training profiles:
  baseline-full
  baseline-smoke
  dropout-full
  dropout-m2-p005
  dropout-m2-p010
  dropout-smoke
  stochln-full
  stochln-m2
  stochln-smoke
  mlp-gate-gaussian
  mlp-gate-dropout
  mlp-gate-stochln

Custom training profiles:
  gaussian    Upstream TNP trainer; paths relative to external/tnp
  crps        Project trainer; paths relative to repository root

For custom profiles, provide the required --config arguments.
Set WANDB_ENTITY and WANDB_MODE separately if logging is enabled.
EOF
}

dry_run=0

if [[ "${1:-}" == "--dry-run" ]]; then
    dry_run=1
    shift
fi

if [[ $# -eq 0 || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

profile="$1"
shift

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

export TNP_CRPS_ROOT="$root"

export PYTHONPATH="$root:$root/external/tnp:$root/external/tabicl/src:$root/experiments${PYTHONPATH:+:$PYTHONPATH}"

run() {
    if [[ "$dry_run" -eq 1 ]]; then
        printf 'CWD: %s\n' "$PWD"
        printf 'COMMAND:'
        printf ' %q' "$@"
        printf '\n'
        return
    fi

    : "${TNP_RUN_ID:?Set a unique TNP_RUN_ID before training}"

    mkdir -p "$root/logs" "$root/checkpoints"

    printf 'Run ID: %s\n' "$TNP_RUN_ID"
    printf 'Working directory: %s\n' "$PWD"
    printf 'Command:'
    printf ' %q' "$@"
    printf '\n'

    exec "$@"
}

case "$profile" in
    baseline-full)
        cd "$root/external/tnp"
        run python -u experiments/lightning_train.py params.epochs=500 misc.logging=True misc.num_workers=1 misc.num_val_workers=0 misc.check_val_every_n_epoch=1 misc.checkpoint_interval=25 misc.plot_interval=10 misc.run_group=baseline_tnp_full "$@" --config experiments/configs/generators/synthetic-1d.yml experiments/configs/models/tnp_lr_scheduler.yml
        ;;

    baseline-smoke)
        cd "$root/external/tnp"
        run python -u experiments/lightning_train.py params.epochs=2 generators.train.samples_per_epoch=256 generators.val.samples_per_epoch=128 misc.logging=True misc.num_workers=2 misc.num_val_workers=2 misc.check_val_every_n_epoch=1 misc.plot_interval=999 misc.run_group=baseline_tnp "$@" --config experiments/configs/generators/synthetic-1d.yml experiments/configs/models/tnp_lr_scheduler.yml
        ;;

    dropout-full)
        cd "$root"
        run python -u experiments/lightning_train_crps.py params.epochs=500 params.num_samples=4 params.p_dropout=0.05 params.crps_alpha=1.0 misc.logging=True misc.num_workers=1 misc.num_val_workers=0 misc.pin_memory=false misc.check_val_every_n_epoch=1 misc.checkpoint_interval=25 misc.plot_interval=25 misc.run_group=crps_tnp_dropout_full "$@" --config external/tnp/experiments/configs/generators/synthetic-1d.yml experiments/configs/models/tnp_crps_dropout.yml
        ;;

    dropout-m2-p005)
        cd "$root"
        run python -u experiments/lightning_train_crps.py params.epochs=1000 params.num_samples=2 params.val_num_samples=8 params.test_num_samples=64 params.p_dropout=0.05 params.crps_alpha=1.0 misc.logging=True misc.num_workers=1 misc.num_val_workers=0 misc.pin_memory=false misc.check_val_every_n_epoch=5 misc.checkpoint_interval=50 misc.plot_interval=50 misc.run_group=crps_tnp_dropout_full "$@" --config external/tnp/experiments/configs/generators/synthetic-1d.yml experiments/configs/models/tnp_crps_dropout.yml
        ;;

    dropout-m2-p010)
        cd "$root"
        run python -u experiments/lightning_train_crps.py params.epochs=1000 params.num_samples=2 params.val_num_samples=8 params.test_num_samples=64 params.p_dropout=0.10 params.crps_alpha=1.0 misc.logging=True misc.num_workers=1 misc.num_val_workers=0 misc.pin_memory=false misc.check_val_every_n_epoch=5 misc.checkpoint_interval=50 misc.plot_interval=50 misc.run_group=crps_tnp_dropout_full "$@" --config external/tnp/experiments/configs/generators/synthetic-1d.yml experiments/configs/models/tnp_crps_dropout.yml
        ;;

    dropout-smoke)
        cd "$root"
        run python -u experiments/lightning_train_crps.py params.epochs=10 generators.train.samples_per_epoch=4096 generators.val.samples_per_epoch=1024 params.num_samples=4 params.p_dropout=0.05 params.crps_alpha=1.0 misc.logging=True misc.num_workers=1 misc.num_val_workers=0 misc.pin_memory=false misc.check_val_every_n_epoch=1 misc.checkpoint_interval=5 misc.plot_interval=999 misc.run_group=crps_tnp_dropout_smoke "$@" --config external/tnp/experiments/configs/generators/synthetic-1d.yml experiments/configs/models/tnp_crps_dropout.yml
        ;;

    stochln-full)
        cd "$root"
        run python -u experiments/lightning_train_crps.py params.epochs=500 params.num_samples=4 params.crps_alpha=1.0 params.layernorm_noise_dim=32 misc.logging=True misc.num_workers=1 misc.num_val_workers=0 misc.pin_memory=false misc.check_val_every_n_epoch=1 misc.checkpoint_interval=25 misc.plot_interval=25 misc.run_group=crps_tnp_layernorm_full "$@" --config external/tnp/experiments/configs/generators/synthetic-1d.yml experiments/configs/models/tnp_crps_stochln.yml
        ;;

    stochln-m2)
        cd "$root"
        run python -u experiments/lightning_train_crps.py params.epochs=1000 params.num_samples=2 params.val_num_samples=8 params.test_num_samples=64 params.crps_alpha=1.0 params.layernorm_noise_dim=32 misc.logging=True misc.num_workers=1 misc.num_val_workers=0 misc.pin_memory=false misc.check_val_every_n_epoch=5 misc.checkpoint_interval=50 misc.plot_interval=50 misc.run_group=crps_tnp_layernorm_full "$@" --config external/tnp/experiments/configs/generators/synthetic-1d.yml experiments/configs/models/tnp_crps_stochln.yml
        ;;

    stochln-smoke)
        cd "$root"
        run python -u experiments/lightning_train_crps.py params.epochs=10 generators.train.samples_per_epoch=4096 generators.val.samples_per_epoch=1024 params.num_samples=4 params.crps_alpha=1.0 params.layernorm_noise_dim=32 misc.logging=True misc.num_workers=1 misc.num_val_workers=0 misc.pin_memory=false misc.check_val_every_n_epoch=1 misc.checkpoint_interval=5 misc.plot_interval=999 misc.run_group=crps_tnp_layernorm_smoke "$@" --config external/tnp/experiments/configs/generators/synthetic-1d.yml experiments/configs/models/tnp_crps_stochln.yml
        ;;

    mlp-gate-gaussian)
        cd "$root"
        run python -u experiments/lightning_train_crps.py "$@" --config experiments/configs/models/tnp_tabular_gaussian.yml experiments/configs/generators/tabular_mlp_nc128.yml experiments/configs/tabular_mlp_nc128_gate.yml
        ;;

    mlp-gate-dropout)
        cd "$root"
        run python -u experiments/lightning_train_crps.py "$@" --config experiments/configs/models/tnp_tabular_dropout.yml experiments/configs/generators/tabular_mlp_nc128.yml experiments/configs/tabular_mlp_nc128_gate.yml
        ;;

    mlp-gate-stochln)
        cd "$root"
        run python -u experiments/lightning_train_crps.py "$@" --config experiments/configs/models/tnp_tabular_stochln.yml experiments/configs/generators/tabular_mlp_nc128.yml experiments/configs/tabular_mlp_nc128_gate.yml
        ;;

    gaussian)
        cd "$root/external/tnp"
        run python -u experiments/lightning_train.py "$@"
        ;;

    crps)
        cd "$root"
        run python -u experiments/lightning_train_crps.py "$@"
        ;;

    *)
        echo "Unknown training profile: $profile" >&2
        usage >&2
        exit 2
        ;;
esac
