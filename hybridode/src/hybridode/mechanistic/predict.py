"""The prediction of every measurement of a `FitData`, as a function of the fitted parameters.

The runs of the data are grouped by what makes their simulation the same compiled function: the names
of what they set, the start and the times of their points. The patients of a panel are one group and
are simulated in batches with `jax.vmap`; the treatment groups of studies have their own times, so a
group is usually one run, and a function is compiled for each. The result is a differentiable function
of the values of the fitted inputs of the model, which the fit and the profiles differentiate.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from sbml2jax.model import JaxModel, Segment, SolverSettings

from hybridode.data.config import Numerics
from hybridode.data.fitdata import FitData

#: runs simulated at once
BATCH = 64


def solver_settings(numerics: Numerics) -> SolverSettings:
    """The solver of the mechanistic model with the `[numerics]` of the data file, as the networks have it."""
    return SolverSettings(rtol=numerics.rtol, atol=numerics.atol, max_steps=numerics.max_steps)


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
    point_column = np.asarray([module.OUTPUTS.index(name) for name in data.observables])[
        data.point_observable
    ]
    order = np.argsort(point_run, kind="stable")
    bounds = np.searchsorted(point_run[order], np.arange(len(data.runs) + 1))
    signatures: dict[tuple, list[int]] = {}
    grids = {}
    for r, run in enumerate(data.runs):
        mine = order[bounds[r] : bounds[r + 1]]
        if not len(mine):
            continue
        times = np.unique(np.concatenate([[run.start], data.time[mine]]))
        grids[r] = times
        key = (tuple(run.inputs), tuple(run.changes), times.tobytes())
        signatures.setdefault(key, []).append(r)
    groups = []
    for (input_names, change_names, _), runs in signatures.items():
        times = grids[runs[0]]
        mine = np.concatenate([order[bounds[r] : bounds[r + 1]] for r in runs])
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
        end = float(times[-1])

        def one(p: jax.Array, inputs: jax.Array, changes: jax.Array) -> jax.Array:
            values = p.at[input_index].set(inputs) if len(input_index) else p
            segment = Segment(end=end, changes={n: changes[j] for j, n in enumerate(group.change_names)})
            return JaxModel(p=values, module=module).simulate(times, [segment], settings)[:, columns]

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
