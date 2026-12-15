"""Run a simulator screening for one use case.

Examples:
    uv run python experiments/screen.py --usecase pendulum
    uv run python experiments/screen.py --usecase boat
"""
from __future__ import annotations

import argparse
import copy
import importlib

import common
import yaml


USECASES = ("pendulum", "boat")
CONFIGS = {
    "pendulum": common.ROOT / "configs/config_pendulum.yaml",
    "boat": common.ROOT / "configs/config_boat.yaml",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usecase", choices=USECASES, default="pendulum")
    parser.add_argument("--config", type=str)
    parser.add_argument("--seed", type=int, help="override the screening RNG seed")
    parser.add_argument("--eval-parents", type=int)
    parser.add_argument("--eval-disturbances", type=int)
    parser.add_argument("--sobol", action="store_true", help="run the incremental Sobol study")
    parser.add_argument("--sobol-batches", type=int)
    parser.add_argument("--sobol-batch-size", type=int)
    parser.add_argument("--no-tensorboard", action="store_true")
    args = parser.parse_args()

    config_path = args.config or CONFIGS[args.usecase]
    with open(config_path) as stream:
        config = yaml.safe_load(stream)
    config = copy.deepcopy(config)
    settings = config.setdefault("screening", {})
    for argument, key in ((args.seed, "seed"),
                          (args.eval_parents, "eval_parents"),
                          (args.eval_disturbances, "eval_disturbances")):
        if argument is not None:
            settings[key] = argument
    if args.sobol_batches is not None:
        settings.setdefault("sobol", {})["batches"] = args.sobol_batches
    if args.sobol_batch_size is not None:
        settings.setdefault("sobol", {})["batch_size"] = args.sobol_batch_size

    module = importlib.import_module(f"usecases.{args.usecase}.screening")
    context = common.start_run(args.usecase, "screening", config,
                               module.STATE_NAMES, category="screening",
                               metadata={"law_details": module.LAW_DETAILS})
    log_path = context["run_dir"] / "logs" / "run.log"
    with log_path.open("w") as stream:
        def log(message=""):
            print(message)
            stream.write(f"{message}\n")
            stream.flush()

        observer = None
        if not args.no_tensorboard:
            if args.sobol:
                from tracking import SobolTensorBoardObserver

                observer = SobolTensorBoardObserver(context["run_dir"] / "tensorboard")
            else:
                from tracking import ScreeningTensorBoardObserver

                observer = ScreeningTensorBoardObserver(context["run_dir"] / "tensorboard")

        common.append_screen_event(context, {
            "event": "started",
            "mode": "sobol" if args.sobol else "grid",
        })

        def checkpoint(payload, progress):
            common.checkpoint_screen(context, payload, progress)
            common.append_screen_event(context, {
                "event": "batch" if args.sobol else "point",
                "progress": progress,
            })

        try:
            if args.sobol:
                payload = module.sobol(
                    config, log=log, observer=observer, checkpoint=checkpoint
                )
            else:
                payload = module.screen(
                    config, log=log, observer=observer, checkpoint=checkpoint
                )
        except Exception as exc:
            common.fail_screen(context, exc)
            common.append_screen_event(context, {
                "event": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })
            raise
        finally:
            if observer is not None:
                observer.close()
    common.finish_screen(context, payload)
    common.append_screen_event(context, {"event": "completed"})
    print(f"Artifact: {context['run_dir']}")


if __name__ == "__main__":
    main()
