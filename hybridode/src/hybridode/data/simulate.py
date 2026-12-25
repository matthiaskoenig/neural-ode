"""Simulation of the synthetic data with the mechanistic model, and the measurement noise."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from sbml2jax.model import JaxModel, Segment, SolverSettings

from hybridode.data.config import ConfigError, DataConfig


def mechanistic_model(config: DataConfig) -> JaxModel:
    """The mechanistic model of a case, with its ids checked against the configuration.

    Raises:
        ConfigError: An initial value is not a state or constant of the model, a covariate or parameter
            is not an input, an observable is neither an output nor a state, a derived observable is a
            state, or the mass balance names a quantity which is none of the file.
    """
    model = JaxModel.from_sbml(config.model.sbml_path())
    module = model.module
    unknown = [name for name in config.initial if name not in (*module.STATES, *module.CONSTANTS)]
    if unknown:
        raise ConfigError(f"initial values {unknown} are not states or constants of the model")
    unknown = [name for name in (*config.covariates, *config.parameters) if name not in module.INPUTS]
    if unknown:
        raise ConfigError(f"covariates and parameters {unknown} are not inputs of the model")
    unknown = [name for name in config.observables if name not in (*module.OUTPUTS, *module.STATES)]
    if unknown:
        raise ConfigError(f"observables {unknown} are neither outputs nor states of the model")
    states = [name for name, o in config.observables.items() if o.role == "derived" and name in module.STATES]
    if states:
        raise ConfigError(f"observables {states} are states of the model and cannot have the role derived")
    balance = config.balance
    if balance is not None:
        if balance.total not in config.initial:
            raise ConfigError(f"[balance] total {balance.total!r} is not a quantity of [initial]")
        unknown = [name for name in balance.terms if name not in config.observables]
        if unknown:
            raise ConfigError(f"[balance.terms] {unknown} are not observables")
        unknown = [c for c in balance.terms.values() if isinstance(c, str) and c not in module.INPUTS]
        if unknown:
            raise ConfigError(f"[balance.terms] the coefficients {unknown} are not inputs of the model")
    return model


def subject_simulator(model: JaxModel, config: DataConfig) -> Callable[[jax.Array], jax.Array]:
    """The simulation of one trajectory as a function of its row of the population.

    The function maps the varying initial values, covariates and parameters `(len(config.input_names),)`
    to every observable at the sampling times `(n_times, len(config.observable_names))`. An observable is
    the output of that name or, where the model has none, the state of that name. It can be traced, so it
    is batched with `jax.vmap` and compiled with `jax.jit`.
    """
    module = model.module
    ts = np.asarray(config.times)
    initial = tuple(config.initial)
    parameters = jnp.asarray([module.INPUTS.index(name) for name in config.parameter_names], dtype=int)
    from_output = [name in module.OUTPUTS for name in config.observables]
    columns = np.asarray(
        [
            module.OUTPUTS.index(n) if o else module.STATES.index(n)
            for n, o in zip(config.observables, from_output, strict=True)
        ]
    )
    settings = SolverSettings(solver=config.generator_solver, rtol=config.rtol, atol=config.atol)

    def simulate(x: jax.Array) -> jax.Array:
        p = model.p.at[parameters].set(x[len(initial) :]) if parameters.size else model.p
        subject = JaxModel(p=p, module=module)
        changes = {name: x[k] for k, name in enumerate(initial)}
        segments = [Segment(end=float(ts[-1]), changes=changes)]
        states, constants = subject.simulate_states(ts, segments, settings)
        outputs = jax.vmap(module.outputs)(jnp.asarray(ts), states, constants)
        return jnp.stack(
            [outputs[:, c] if o else states[:, c] for c, o in zip(columns, from_output, strict=True)], axis=1
        )

    return simulate


def simulate_data(model: JaxModel, config: DataConfig, x: np.ndarray) -> np.ndarray:
    """Every observable of every trajectory without noise.

    The trajectories are simulated in batches of `config.simulation_batch_size` with
    one compiled function; the last batch is filled up, so it is compiled once.

    Returns:
        Array of shape `(n_subjects, n_times, len(config.observable_names))`.
    """
    batch = jax.jit(jax.vmap(subject_simulator(model, config)))
    size = min(config.simulation_batch_size, len(x))
    ys = []
    for start in range(0, len(x), size):
        rows = x[start : start + size]
        filled = np.concatenate([rows, np.repeat(rows[-1:], size - len(rows), axis=0)])
        ys.append(np.asarray(batch(jnp.asarray(filled)))[: len(rows)])
    y = np.concatenate(ys)
    if not np.all(np.isfinite(y)):
        raise FloatingPointError("the simulation of the synthetic data gave values which are not finite")
    return y


def add_noise(
    y_clean: np.ndarray, config: DataConfig, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Measurements of the simulated observables.

    Normal noise with `sigma = additive + proportional * value` per observable, and
    `config.missing` of the measurements dropped at random. In the regime `noise_free` both are
    zero, so the measurements are the simulated values and every measurement exists.

    Args:
        y_clean: The simulated values of the measured observables `config.measured_names`.
        config: The data configuration.
        rng: The random numbers of the noise.

    Returns:
        The measurements and the mask of the measurements which exist, both of
        the shape of `y_clean`.
    """
    additive, proportional = config.noise(config.measured_names)
    sigma = additive + proportional * np.abs(y_clean)
    y = y_clean + sigma * rng.standard_normal(y_clean.shape)
    mask = rng.uniform(size=y_clean.shape) >= config.missing
    return y, mask
