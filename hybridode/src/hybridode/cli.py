"""Command line: `hybridode generate`, `hybridode train` and `hybridode evaluate`."""

import argparse
import json
import logging
from pathlib import Path

from hybridode.data.config import read_data_config
from hybridode.data.io import RUNS_ENV, dataset, runs_dir
from hybridode.evaluation.evaluate import evaluate
from hybridode.mechanistic.run import fit_run
from hybridode.setup.config import VARIANTS, read_learning_config
from hybridode.tuning.train import train


def main(argv: list[str] | None = None) -> None:
    """Entry point of the command `hybridode`."""
    parser = argparse.ArgumentParser(
        prog="hybridode",
        description=f"Neural networks on PK/PD data. Generated files go to ${RUNS_ENV} (now: {runs_dir()}).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="simulate the panel of the data and save it")
    generate.add_argument("data", type=Path, help="TOML file of the data (configs/data/)")
    train_parser = commands.add_parser(
        "train", help="train a network on the data and diagnose it on the training and validation patients"
    )
    train_parser.add_argument("data", type=Path, help="TOML file of the data (configs/data/)")
    train_parser.add_argument(
        "network", type=Path, help="TOML file of the network and its training (configs/networks/)"
    )
    train_parser.add_argument(
        "--variant",
        choices=VARIANTS,
        default="b_simple_nn",
        help="the model: a_mechanistic is fitted, the published ODE system; b_simple_nn predicts the"
        " observables at a time; c_spline the whole curve as a spline; d_neural_ode is the right-hand"
        " side of an ODE on the observables; e_latent_ode one on a latent state, read out by a decoder",
    )
    train_parser.add_argument(
        "--starts",
        type=int,
        default=8,
        help="a_mechanistic only: starting points of the multistart of a stage",
    )
    train_parser.add_argument(
        "--iterations", type=int, default=200, help="a_mechanistic only: iterations of one start at most"
    )
    train_parser.add_argument(
        "--regenerate", action="store_true", help="simulate the panel again even if its file exists"
    )
    evaluate_parser = commands.add_parser(
        "evaluate", help="evaluate a trained run on the test patients, once the model is chosen"
    )
    evaluate_parser.add_argument("run", type=Path, help="directory of the run")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "generate":
        dataset(read_data_config(args.data), regenerate=True)
    elif args.command == "train":
        data, learning = read_data_config(args.data), read_learning_config(args.network)
        if args.variant == "a_mechanistic":
            # fitted, not trained: the multistart and the model validation, with the budget of --starts and --iterations
            directory = fit_run(
                data, learning, args.regenerate, n_starts=args.starts, max_iterations=args.iterations
            )
            print((directory / "validation.json").read_text())
        else:
            directory = train(data, learning, regenerate=args.regenerate, variant=args.variant)
            print((directory / "metrics.json").read_text())
    else:
        print(json.dumps(evaluate(args.run), indent=2))


if __name__ == "__main__":
    main()
