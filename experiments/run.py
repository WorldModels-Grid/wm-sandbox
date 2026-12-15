"""Generic learned runner for the available simulator use cases.

Examples:
    uv run python experiments/run.py --usecase pendulum
    uv run python experiments/run.py --usecase boat --encoder identity
"""
from __future__ import annotations

import argparse
import copy
import importlib

import common
import torch
import yaml
from core.device import resolve_device


USECASES = {
    "pendulum": {
        "config": common.ROOT / "configs/config_pendulum.yaml",
        "module": "usecases.pendulum.experiment",
    },
    "boat": {
        "config": common.ROOT / "configs/config_boat.yaml",
        "module": "usecases.boat.experiment",
    },
}


def _selected_usecase():
    """Read only the use-case selector before registering its CLI options."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--usecase", choices=tuple(USECASES), default="pendulum")
    parser.add_argument("--config")
    args, _ = parser.parse_known_args()
    return args


def _parser(module):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usecase", choices=tuple(USECASES), default="pendulum")
    parser.add_argument("--config", type=str)
    parser.add_argument("--encoder", choices=["identity", "mlp"])
    parser.add_argument("--latent-dim", type=int)
    parser.add_argument("--regularizer", choices=["sigreg", "vicreg", "none"])
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="training device; auto uses CUDA when available",
    )
    parser.add_argument("--no-tensorboard", action="store_true")
    module.add_arguments(parser)
    return parser


def main():
    selected = _selected_usecase()
    spec = USECASES[selected.usecase]
    module = importlib.import_module(spec["module"])
    parser = _parser(module)
    args = parser.parse_args()

    config_path = args.config or spec["config"]
    with open(config_path) as stream:
        cfg = copy.deepcopy(yaml.safe_load(stream))
    cfg = module.apply_overrides(cfg, args)
    try:
        device = resolve_device(args.device)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    cfg["device"] = str(device)

    torch.set_num_threads(1)
    name = module.make_label(cfg)
    context = common.start_run(
        args.usecase,
        name,
        cfg,
        module.STATE_NAMES,
        metadata=module.metadata(cfg),
    )
    log_path = context["run_dir"] / "logs" / "run.log"
    with log_path.open("w") as stream:
        def log(message=""):
            print(message)
            stream.write(f"{message}\n")
            stream.flush()

        log(f"device: {device}")
        results = []
        for seed in cfg["seeds"]:
            log(f"[{name}] graine {seed}")
            observer = None
            if not args.no_tensorboard:
                from tracking import TensorBoardObserver

                observer = TensorBoardObserver(
                    context["run_dir"] / "tensorboard" / f"seed_{seed}",
                    state_names=module.STATE_NAMES,
                    metadata={
                        "run_id": context["run_id"],
                        "label": name,
                        "usecase": args.usecase,
                        "seed": seed,
                        "device": str(device),
                        "git_commit": context.get("git_commit"),
                        "config_hash": context["config_hash"],
                        "config": cfg,
                        "usecase_metadata": module.metadata(cfg),
                    },
                )
            try:
                result = module.run_seed(
                    cfg,
                    seed,
                    log=log,
                    observer=observer,
                    device=device,
                    artifact_dir=context["run_dir"],
                )
                results.append(result)
                if observer is not None:
                    observer.log_final_metrics(result)
            finally:
                if observer is not None:
                    observer.close()
                from core.training.memory import release

                release(device)
        module.summarize(results, name, log=log)
    if not args.no_tensorboard:
        from tracking import TensorBoardObserver

        aggregate_observer = TensorBoardObserver(
            context["run_dir"] / "tensorboard" / "aggregate",
            state_names=module.STATE_NAMES,
            metadata={
                "run_id": context["run_id"],
                "label": name,
                "usecase": args.usecase,
                "seeds": cfg["seeds"],
                "device": str(device),
                "git_commit": context.get("git_commit"),
                "config_hash": context["config_hash"],
                "config": cfg,
                "aggregation": "mean/std across seeds",
            },
        )
        try:
            aggregate_observer.log_final_aggregate(results)
        finally:
            aggregate_observer.close()
    common.finish_run(context, results)


if __name__ == "__main__":
    main()
