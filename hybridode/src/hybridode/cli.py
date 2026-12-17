"""Command line: `hybridode generate`, `hybridode train` and `hybridode evaluate`."""

import argparse
import json
import logging
from pathlib import Path

from hybridode.data.config import read_data_config
from hybridode.data.io import RUNS_ENV, dataset, runs_dir
from hybridode.evaluation.evaluate import evaluate
from hybridode.setup.config import OUTPUT_FORMS, VARIANTS, read_learning_config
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
        default="simple_nn",
        help="how the network is used: simple_nn predicts the curve;"
        " neural_ode is the right-hand side of an ODE on the observables;"
        " latent_ode one on a latent state, with an encoder and a decoder",
    )
    train_parser.add_argument(
        "--output",
        choices=OUTPUT_FORMS,
        default="pointwise",
        help="the output form of simple_nn: pointwise, one time point per call; grid, the whole curve"
        " on the time grid of the data; grid_interpol, the whole curve as a spline",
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
        directory = train(
            data, learning, regenerate=args.regenerate, variant=args.variant, output=args.output
        )
        print((directory / "metrics.json").read_text())
    else:
        print(json.dumps(evaluate(args.run), indent=2))


if __name__ == "__main__":
    main()
