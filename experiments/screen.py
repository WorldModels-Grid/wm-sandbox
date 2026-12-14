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

        payload = module.screen(config, log=log)
    common.finish_screen(context, payload)
    print(f"Artifact: {context['run_dir']}")


if __name__ == "__main__":
    main()
