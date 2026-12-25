"""Variant A, `a_mechanistic`: the mechanistic reference with optional calibration.

The ODE system of the SBML model with the values of its parameters is the predictor of A, with the
interface of the networks of B to E: `predict(times, x)` gives the measured observables of patients with the
inputs `x`. What it has in common with the networks is that its arrays are the weights: the fitted
parameters `p_fit` are the only differentiable leaves, the constants of the model `p_fixed` are a numpy array
and are left alone like every constant. A model without fitted parameters (`p_fit` empty) has no weights.

There is one simulation for the synthetic data (`MechanisticModel`, the patients) and for the data of a fit
(`Predictor`, the runs of a `FitData`): `simulate_columns` runs the ODE system and reads the observed
columns, which are the outputs of the model or, for a quantity which is no output (the amounts of
the full state), the states.

The runs of the data are grouped by what makes their simulation the same compiled function: the names of
what they set, the start and the times of their points. The patients of synthetic data are one group and are
simulated in batches with `jax.vmap`; the treatment groups of studies have their own times, so a group is
usually one run, and a function is compiled for each. The result is a differentiable function of the values
of the fitted inputs of the model, which the fit and the profiles differentiate.
"""

import dataclasses
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from sbml2jax.model import JaxModel, Segment, SolverSettings

from hybridode.data.config import ConfigError, DataConfig, Numerics
from hybridode.data.dataset import SyntheticData
from hybridode.data.fitdata import FitData
from hybridode.data.simulate import mechanistic_model
from hybridode.setup.config import LearningConfig
from hybridode.setup.variants.base import PredictorBase, TrainedModel, VariantSpec

VARIANT = "a_mechanistic"
#: runs simulated at once
BATCH = 64


def solver_settings(numerics: Numerics) -> SolverSettings:
    """The solver of the mechanistic model with the `[numerics]` of the data file, as the networks have it."""
    return SolverSettings(
        solver=numerics.mechanistic_solver,
        rtol=numerics.rtol,
        atol=numerics.atol,
        max_steps=numerics.max_steps,
    )


def column_code(module: object, name: str) -> int:
    """The column of a quantity in the outputs of the model followed by its states.

    An output of the model is read from the outputs, any other state (such as `<id>_amount` of the full
    state) from the states.

    Raises:
        ValueError: The name is neither an output nor a state of the model.
    """
    if name in module.OUTPUTS:
        return module.OUTPUTS.index(name)
    if name in module.STATES:
        return len(module.OUTPUTS) + module.STATES.index(name)
    raise ValueError(f"{name!r} is neither an output nor a state of the model")


def simulate_columns(
    module: object,
    p: jax.Array,
    times: jax.Array | np.ndarray,
    changes: dict[str, jax.Array],
    settings: SolverSettings,
    columns: Sequence[int] | np.ndarray,
) -> jax.Array:
    """The simulation which every prediction of A is: the columns of outputs and states at the times.

    Args:
        module: The compiled model (`JaxModel.module`).
        p: The inputs of the model.
        times: The increasing times, the first of which is the start.
        changes: The values which are set at the start, by id.
        settings: The solver settings.
        columns: What is read, as `column_code` gives it.

    Returns:
        `(len(times), len(columns))`.
    """
    segment = Segment(end=times[-1], changes=changes)
    states, constants = JaxModel(p=p, module=module).simulate_states(times, [segment], settings)
    outputs = jax.vmap(module.outputs)(times, states, constants)
    return jnp.concatenate([outputs, states], axis=1)[:, jnp.asarray(columns, dtype=int)]


@dataclass(frozen=True)
class _Group:
    """Runs which one compiled function simulates, and where their points are."""

    runs: np.ndarray
    input_names: tuple[str, ...]
    change_names: tuple[str, ...]
    inputs: np.ndarray
    changes: np.ndarray
    times: np.ndarray
    columns: np.ndarray
    points: np.ndarray
    run_position: np.ndarray
    time_position: np.ndarray
    column_position: np.ndarray


def _groups(model: JaxModel, data: FitData) -> list[_Group]:
    """Groups the runs of the data and finds the entries of the simulation which every point reads."""
    module = model.module
    point_run = data.curve_run[data.curve]
    point_column = np.asarray([column_code(module, name) for name in data.observables])[data.point_observable]
    order = np.argsort(point_run, kind="stable")
    bounds = np.searchsorted(point_run[order], np.arange(len(data.runs) + 1))
    signatures: dict[tuple, list[int]] = {}
    for r, run in enumerate(data.runs):
        if bounds[r + 1] > bounds[r]:
            key = (tuple(run.inputs), tuple(run.changes), run.start)
            signatures.setdefault(key, []).append(r)
    groups = []
    for (input_names, change_names, start), runs in signatures.items():
        mine = np.concatenate([order[bounds[r] : bounds[r + 1]] for r in runs])
        # the runs of a group share the grid of all their points, so missing values do not split a group
        times = np.unique(np.concatenate([[start], data.time[mine]]))
        position = np.concatenate([np.full(bounds[r + 1] - bounds[r], k) for k, r in enumerate(runs)])
        columns = np.unique(point_column[mine])
        groups.append(
            _Group(
                runs=np.asarray(runs),
                input_names=input_names,
                change_names=change_names,
                inputs=np.asarray([[data.runs[r].inputs[n] for n in input_names] for r in runs], dtype=float),
                changes=np.asarray(
                    [[data.runs[r].changes[n] for n in change_names] for r in runs], dtype=float
                ),
                times=times,
                columns=columns,
                points=mine,
                run_position=position,
                time_position=np.searchsorted(times, data.time[mine]),
                column_position=np.searchsorted(columns, point_column[mine]),
            )
        )
    return groups


class Predictor:
    """The mechanistic model's prediction of the points of a `FitData`.

    Calling it with the values of the fitted inputs gives the prediction of every point. It is
    differentiable with respect to them, so a gradient or a Jacobian of anything computed from it
    works.
    """

    def __init__(
        self,
        model: JaxModel,
        data: FitData,
        settings: SolverSettings,
        parameters: Sequence[str] = (),
        batch: int = BATCH,
    ) -> None:
        """Prepares the groups of runs.

        Args:
            model: The mechanistic model with the values of every input which is not fitted.
            data: The measurements to predict.
            settings: The solver settings.
            parameters: Ids of the inputs of the model which are fitted; the call takes their values
                in this order.
            batch: Runs of a group which are simulated at once.

        Raises:
            ValueError: A parameter is not an input of the model.
        """
        module = model.module
        unknown = [name for name in parameters if name not in module.INPUTS]
        if unknown:
            raise ValueError(f"{unknown} are not inputs of the model, so they cannot be fitted")
        self.model, self.data, self.parameters, self.batch = model, data, tuple(parameters), batch
        self._index = np.asarray([module.INPUTS.index(name) for name in parameters], dtype=int)
        self._groups = _groups(model, data)
        self._functions: list[Callable] = [self._function(group, settings) for group in self._groups]

    def _function(self, group: _Group, settings: SolverSettings) -> Callable:
        """The compiled simulation of the runs of a group: the outputs at the points which are read."""
        module = self.model.module
        input_index = np.asarray([module.INPUTS.index(n) for n in group.input_names], dtype=int)
        times, columns = group.times, group.columns

        def one(p: jax.Array, inputs: jax.Array, changes: jax.Array) -> jax.Array:
            values = p.at[input_index].set(inputs) if len(input_index) else p
            return simulate_columns(
                module,
                values,
                times,
                {n: changes[j] for j, n in enumerate(group.change_names)},
                settings,
                columns,
            )

        return jax.jit(jax.vmap(one, in_axes=(None, 0, 0)))

    def __call__(self, theta: jax.Array | np.ndarray | None = None) -> jax.Array:
        """The prediction of every point of the data, `(n_points,)`, for the values of the fitted inputs."""
        p = self.model.p
        if len(self._index):
            p = p.at[self._index].set(jnp.asarray(theta))
        out = jnp.zeros(len(self.data))
        for group, function in zip(self._groups, self._functions, strict=True):
            size = min(self.batch, len(group.runs))
            parts = []
            for start in range(0, len(group.runs), size):
                rows = np.arange(start, start + size).clip(
                    max=len(group.runs) - 1
                )  # the last batch is filled up
                parts.append(function(p, jnp.asarray(group.inputs[rows]), jnp.asarray(group.changes[rows])))
            simulated = jnp.concatenate(parts)[: len(group.runs)]
            values = simulated[group.run_position, group.time_position, group.column_position]
            out = out.at[group.points].set(values)
        return out


class MechanisticModel(PredictorBase):
    """The ODE system of the model with the fitted parameters, which predicts the measured observables.

    A patient's row `x` is its initial values and its covariates and varying parameters, as in the synthetic
    data. The initial values are set at the first time, the others are set in the model, and the fitted
    parameters keep their fitted value whatever the row says: A estimates one value for them, and they are no
    column.

    Attributes:
        p_fit: The values of the fitted parameters, the only weights of A (empty if nothing is fitted).
        p_fixed: All inputs of the model with their values (the fitted ones are overwritten by `p_fit`).
        output: The name of the variant, `a_mechanistic`.
    """

    p_fit: jax.Array
    p_fixed: np.ndarray
    output: str = eqx.field(static=True)
    module: object = eqx.field(static=True)
    settings: SolverSettings = eqx.field(static=True)
    fit_index: tuple[int, ...] = eqx.field(static=True)
    initial_names: tuple[str, ...] = eqx.field(static=True)
    inputs: tuple[tuple[int, int], ...] = eqx.field(static=True)
    columns: tuple[int, ...] = eqx.field(static=True)

    @classmethod
    def create(
        cls,
        data: DataConfig,
        synthetic: SyntheticData,
        estimates: dict[str, float],
        model: JaxModel | None = None,
    ) -> "MechanisticModel":
        """The model of a case with the fitted values.

        Args:
            data: The case.
            synthetic: The patients, whose inputs `x` the model is asked for.
            estimates: The fitted values of the parameters by id; they are the weights, in this order.
            model: The mechanistic model, by default the one of `data`.

        Raises:
            ValueError: A fitted parameter is a column of the synthetic data, or they observe a quantity
                which the model does not have.
        """
        model = mechanistic_model(data) if model is None else model
        module = model.module
        varying = synthetic.x_names[synthetic.n_initial :]
        both = sorted(set(varying) & set(estimates))
        if both:
            raise ValueError(
                f"{both} are columns of the synthetic data and fitted: a fitted parameter is one value"
            )
        # the columns of x after the initial values, which set an input of the model, and which input
        inputs = tuple((synthetic.n_initial + k, module.INPUTS.index(name)) for k, name in enumerate(varying))
        return cls(
            p_fit=jnp.asarray(list(estimates.values()), dtype=float),
            p_fixed=np.asarray(model.p),
            output=VARIANT,
            module=module,
            settings=solver_settings(data.numerics),
            fit_index=tuple(module.INPUTS.index(name) for name in estimates),
            initial_names=tuple(synthetic.x_names[: synthetic.n_initial]),
            inputs=inputs,
            columns=tuple(column_code(module, name) for name in synthetic.y_names),
        )

    @property
    def p(self) -> jax.Array:
        """The inputs of the model: the constants, with the fitted values in their places."""
        p = jnp.asarray(self.p_fixed)
        return p.at[jnp.asarray(self.fit_index, dtype=int)].set(self.p_fit) if self.fit_index else p

    def _curve(self, times: jax.Array, row: jax.Array) -> jax.Array:
        """The measured observables of one patient at the times, `(n_times, n_observables)`."""
        p = self.p
        if self.inputs:
            p = p.at[jnp.asarray([i for _, i in self.inputs], dtype=int)].set(
                row[jnp.asarray([k for k, _ in self.inputs], dtype=int)]
            )
        changes = {name: row[k] for k, name in enumerate(self.initial_names)}
        return simulate_columns(self.module, p, times, changes, self.settings, self.columns)

    def predict(self, times: jax.Array, x: jax.Array) -> jax.Array:
        """The curves of the patients `x` `(n_subjects, n_inputs)` at the increasing `times`.

        Returns:
            `(n_subjects, n_times, n_observables)`, the observables in the order of the synthetic data.
        """
        return jax.vmap(lambda row: self._curve(times, row))(x)


def locate_model(data: DataConfig, record: dict) -> DataConfig:
    """The data file of a run with the path to the model file where it was found when the run was made.

    The copy of the data file in a run can lie where its path to the model does not lead, so the place of
    the model of `run.json` (`model_path`) is tried second. Without a model file or a place, `data` is
    returned.
    """
    path = record.get("model_path")
    if data.model.path is None or data.model.path.is_file() or path is None or not Path(path).is_file():
        return data
    return dataclasses.replace(data, model=dataclasses.replace(data.model, path=Path(path)))


def case_model(data: DataConfig, record: dict) -> JaxModel | None:
    """The mechanistic model of a run, or `None` if its file is not found."""
    try:
        return mechanistic_model(locate_model(data, record))
    except ConfigError:
        return None


def build(data: DataConfig, _learning: LearningConfig | None, synthetic: SyntheticData) -> TrainedModel:
    """Variant A before the fit: the model with every fitted parameter at its value in the SBML model."""
    model = mechanistic_model(data)
    start = {name: float(model.p[model.module.INPUTS.index(name)]) for name in data.fit_parameters}
    return TrainedModel(predictor=MechanisticModel.create(data, synthetic, start, model), error=None)


SPEC = VariantSpec(
    id=VARIANT,
    role="mechanistic",
    trained=False,
    uses_solver=True,
    can_extrapolate=True,
    config_keys=("numerics.rtol", "numerics.atol", "numerics.max_steps"),
    facts=(
        "the mechanistic ODE of the SBML model",
        "none: the reference of every other variant",
        "the structure of the model itself: mass balance and positivity as the model has them",
    ),
    build=build,
)
