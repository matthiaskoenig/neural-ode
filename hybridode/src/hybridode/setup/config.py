"""The configuration of the learning: the network and its training.

A TOML file of `configs/networks/` (`LearningConfig`, `read_learning_config`)
describes the network and its training. The same data can be learned by different
networks, and the same network can learn different data; the data is configured
in `hybridode.data.config`.
"""

import itertools
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from hybridode.data.config import ConfigError

ACTIVATIONS = ("tanh", "relu", "gelu", "softplus")
#: the objective: the negative log-likelihood under a trained error model, the mean squared
#: error of the standardized values, or the same on the logarithm of the values
LOSSES = ("nll", "mse", "mse_log")
#: what chooses the checkpoint on the validation patients: the loss which is trained, or the
#: mean squared error of the standardized values, whatever is trained
SELECTS = ("objective", "mse")
#: the error model: trained with the network, or fixed to the noise of the data
NOISES = ("free", "fixed")
#: output forms of the SimpleNN-Surrogate: one time point per call, the whole curve on the
#: time grid, or the whole curve as a spline over smooth basis functions
OUTPUT_FORMS = ("pointwise", "grid", "grid_interpol")
#: how a network is used: the SimpleNN-Surrogate (A) predicts the curve, the
#: NeuralODE-Surrogate (B1) is the right-hand side of an ODE on the observables,
#: the LatentODE-Surrogate (B2) one on a latent state with an encoder and a
#: decoder. The variant is not part of a network file, which describes the
#: network and its training only.
VARIANTS = ("simple_nn", "neural_ode", "latent_ode")


@dataclass(frozen=True)
class NetworkConfig:
    """Hidden layers of the network.

    Attributes:
        width: Units of a hidden layer.
        depth: Hidden layers.
        activation: Activation of the hidden layers.
        basis_functions: Cubic B-splines of a curve in the output form
            `grid_interpol`, at least 4; the other forms do not use it.
        time_input: Whether the time is an input of the right-hand side; only
            the variants which solve an ODE use it, as the four keys below.
        rtol: Relative tolerance of the solver.
        atol: Absolute tolerance of the solver.
        max_steps: Largest number of solver steps of a curve.
        latent_size: Components of the latent state of the LatentODE-Surrogate,
            at least 1; the other variants do not use it. It decides what the
            state can carry, not the size of the networks: the three networks
            have the hidden layers of `width` and `depth` like every other
            variant.
        output_scale: Factor on the weights and biases of the last layer at
            initialization, which makes the first outputs small; `None` keeps
            what each variant does (the LatentODE-Surrogate starts its decoder
            at `DECODER_SCALE`, the others use the usual initialization).
    """

    width: int
    depth: int
    activation: str
    basis_functions: int = 12
    time_input: bool = True
    rtol: float = 1e-4
    atol: float = 1e-6
    max_steps: int = 4096
    latent_size: int = 8
    output_scale: float | None = None


@dataclass(frozen=True)
class TrainingConfig:
    """Settings of the training: Adam on batches of patients, then L-BFGS on all.

    Attributes:
        batch_size: Patients per Adam step.
        adam_steps: Number of Adam steps.
        learning_rate: Initial learning rate of Adam.
        lbfgs_steps: Number of L-BFGS steps.
        eval_every: Adam steps between two evaluations.
        loss: `nll`, the negative log-likelihood under an error model,
            `mse`, the mean squared error of the standardized values, or
            `mse_log`, the same on the logarithm of `max(value, 0) + eps` with
            `eps` a hundredth of the scale of the observable, which weighs
            the relative error of small values as much as of large ones.
        weight_decay: Decay of the weight matrices in the Adam phase (AdamW);
            0 is plain Adam.
        horizons: The fractions of the sampling times on which the training runs
            one after the other, increasing and ending with 1; the Adam steps are
            divided between them and L-BFGS runs on the last. Only the variants
            which solve an ODE use it, the others train on the whole curve.
        seed: Seed of the initial weights and the batches; `None` takes the
            seed of the data.
        warmup: Fraction of the Adam steps (of each horizon) in which the learning
            rate rises linearly from zero to `learning_rate`, before the cosine
            decay; 0 starts at `learning_rate`.
        select: What chooses the checkpoint on the validation patients: `objective`
            is the loss which is trained, `mse` the mean squared error of the
            standardized values, so that runs with different objectives choose
            by the same quantity.
        noise: `free` trains the error model with the network (as far as the loss
            uses it), `fixed` sets it to the noise of the data and does not train it.
        weights: Weight of an observable in the loss by its name, 1 where not
            named; the loss is the weighted mean over the measurements.
    """

    batch_size: int
    adam_steps: int
    learning_rate: float
    lbfgs_steps: int
    eval_every: int
    loss: str = "nll"
    weight_decay: float = 0.0
    horizons: tuple[float, ...] = (1.0,)
    seed: int | None = None
    warmup: float = 0.0
    select: str = "objective"
    noise: str = "free"
    weights: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class LearningConfig:
    """The network and its training, read from a file of `configs/networks/` with `read_learning_config`.

    Attributes:
        name: Name of the setup, the directory of its runs below the data.
        network: Hidden layers of the network.
        training: Settings of the training.
        text: The text of the file, copied into every run.
    """

    name: str
    network: NetworkConfig
    training: TrainingConfig
    text: str


def check_output(output: str) -> str:
    """The output form, checked.

    Raises:
        ConfigError: The output form does not exist.
    """
    if output not in OUTPUT_FORMS:
        raise ConfigError(f"output must be one of {OUTPUT_FORMS}, not {output!r}")
    return output


def check_variant(variant: str) -> str:
    """The variant, checked: how the network is used, not part of the network file.

    Raises:
        ConfigError: The variant does not exist.
    """
    if variant not in VARIANTS:
        raise ConfigError(f"variant must be one of {VARIANTS}, not {variant!r}")
    return variant


def read_learning_config(path: Path) -> LearningConfig:
    """Reads and checks a file of `configs/networks/`: the network and its training.

    Raises:
        ConfigError: A table or key is missing or has a value which cannot be used.
    """
    path = Path(path)
    text = path.read_text()
    raw = tomllib.loads(text)
    try:
        network, training = raw["network"], raw["training"]
        if network["activation"] not in ACTIVATIONS:
            raise ConfigError(f"[network] activation must be one of {ACTIVATIONS}")
        if int(network.get("basis_functions", 12)) < 4:
            raise ConfigError("[network] basis_functions must be at least 4 (cubic splines)")
        if training.get("loss", "nll") not in LOSSES:
            raise ConfigError(f"[training] loss must be one of {LOSSES}")
        if float(training.get("weight_decay", 0.0)) < 0:
            raise ConfigError("[training] weight_decay must not be negative")
        if not 0 <= float(training.get("warmup", 0.0)) < 1:
            raise ConfigError("[training] warmup must be a fraction from 0 to below 1")
        if training.get("select", "objective") not in SELECTS:
            raise ConfigError(f"[training] select must be one of {SELECTS}")
        if training.get("noise", "free") not in NOISES:
            raise ConfigError(f"[training] noise must be one of {NOISES}")
        weights = {str(name): float(value) for name, value in training.get("weights", {}).items()}
        if any(value <= 0 for value in weights.values()):
            raise ConfigError("[training.weights] weights must be positive")
        if network.get("output_scale") is not None and float(network["output_scale"]) <= 0:
            raise ConfigError("[network] output_scale must be positive")
        if float(network.get("rtol", 1e-4)) <= 0 or float(network.get("atol", 1e-6)) <= 0:
            raise ConfigError("[network] rtol and atol must be positive")
        if int(network.get("max_steps", 4096)) < 1:
            raise ConfigError("[network] max_steps must be at least 1")
        if int(network.get("latent_size", 8)) < 1:
            raise ConfigError("[network] latent_size must be at least 1")
        horizons = tuple(float(value) for value in training.get("horizons", (1.0,)))
        if not horizons or horizons[-1] != 1.0 or any(value <= 0 for value in horizons):
            raise ConfigError("[training] horizons must end with 1 and be positive")
        if any(b <= a for a, b in itertools.pairwise(horizons)):
            raise ConfigError("[training] horizons must increase")
        return LearningConfig(
            name=str(raw["name"]),
            network=NetworkConfig(
                width=int(network["width"]),
                depth=int(network["depth"]),
                activation=str(network["activation"]),
                basis_functions=int(network.get("basis_functions", 12)),
                time_input=bool(network.get("time_input", True)),
                rtol=float(network.get("rtol", 1e-4)),
                atol=float(network.get("atol", 1e-6)),
                max_steps=int(network.get("max_steps", 4096)),
                latent_size=int(network.get("latent_size", 8)),
                output_scale=float(network["output_scale"]) if "output_scale" in network else None,
            ),
            training=TrainingConfig(
                batch_size=int(training["batch_size"]),
                adam_steps=int(training["adam_steps"]),
                learning_rate=float(training["learning_rate"]),
                lbfgs_steps=int(training["lbfgs_steps"]),
                eval_every=int(training["eval_every"]),
                loss=str(training.get("loss", "nll")),
                weight_decay=float(training.get("weight_decay", 0.0)),
                horizons=horizons,
                seed=int(training["seed"]) if "seed" in training else None,
                warmup=float(training.get("warmup", 0.0)),
                select=str(training.get("select", "objective")),
                noise=str(training.get("noise", "free")),
                weights=weights,
            ),
            text=text,
        )
    except KeyError as error:
        raise ConfigError(f"{path.name}: missing {error}") from error
