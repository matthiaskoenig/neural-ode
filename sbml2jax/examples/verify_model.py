"""Verification of a model of `examples/models/models.toml` against roadrunner (work package 1).

The model is fetched (a published model is downloaded at its pinned commit),
converted to JAX, and the dose of its `verification` table is simulated up to
`end` with roadrunner and with diffrax. Every output of the model (species,
parameters, compartments, reaction rates) is compared at 241 time points, then
the gradient of the mean of `output` with respect to `parameter` is checked
against finite differences. `tests/test_models.py` runs the same checks for
every model in CI.

    uv run python examples/verify_model.py apixaban
"""

import sys
import time
import tomllib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import roadrunner

from sbml2jax.model import JaxModel, Segment, SolverSettings
from sbml2jax.pinned import PinnedModel, fetch, read_pinned

MODELS_TOML = Path(__file__).parent / "models" / "models.toml"
RESULTS = Path(__file__).parent / "results"
N_TIMES = 241
#: |jax - roadrunner| <= ATOL + RTOL * |roadrunner|
RTOL, ATOL = 1e-5, 1e-9


def roadrunner_outputs(
    sbml: Path, outputs: tuple[str, ...], species: dict, dose_id: str | None, dose: float, ts: np.ndarray
) -> np.ndarray:
    """Simulate the dose with roadrunner, selections in the quantities of the JAX outputs.

    Without `dose_id` the model is simulated as it is.
    """
    rr = roadrunner.RoadRunner(str(sbml))
    rr.integrator.setValue("relative_tolerance", 1e-10)
    rr.integrator.setValue("absolute_tolerance", 1e-12)
    selections = [f"[{o}]" if o in species and not species[o][1] else o for o in outputs]
    rr.timeCourseSelections = selections
    if dose_id is not None:
        rr.setValue(dose_id, dose)
    return np.asarray(rr.simulate(times=ts.tolist()))


def main(name: str) -> None:
    """Run the comparison and the gradient check of the model `name`."""
    entry = read_pinned(MODELS_TOML)[name]
    with MODELS_TOML.open("rb") as f_in:
        settings = tomllib.load(f_in)[name]["verification"]
    dose_id, dose, output, parameter = (settings[k] for k in ("dose_id", "dose", "output", "parameter"))
    ts = np.linspace(0.0, settings["end"], N_TIMES)

    sbml = fetch(entry)  # a published model is downloaded on first use, then read from the cache
    if isinstance(entry, PinnedModel):
        print(f"{sbml.name} at commit {entry.ref[:7]}, sha256 {entry.sha256}")
    else:
        print(f"{sbml.name}, a file of the repository")
    model = JaxModel.from_sbml(sbml, module_path=RESULTS / f"{sbml.stem}.py")
    m = model.module
    print(
        f"{len(m.STATES)} states, {len(m.CONSTANTS)} constants, "
        f"{len(m.INPUTS)} inputs, {len(m.OUTPUTS)} outputs"
    )
    segments = [Segment(end=float(ts[-1]), changes={dose_id: dose})]
    solver = SolverSettings(rtol=1e-10, atol=1e-12)

    t0 = time.perf_counter()
    ys = np.asarray(model.simulate(jnp.asarray(ts), segments, solver))
    print(f"jax simulation (incl. compilation): {time.perf_counter() - t0:.1f} s")
    rr = roadrunner_outputs(sbml, m.OUTPUTS, m.SPECIES, dose_id, dose, ts)

    excess = np.abs(ys - rr) - (ATOL + RTOL * np.abs(rr))
    worst = np.argsort(-excess.max(axis=0))[:5]
    failed = [m.OUTPUTS[k] for k in range(len(m.OUTPUTS)) if excess[:, k].max() > 0]
    print(f"outputs within tolerance: {len(m.OUTPUTS) - len(failed)} of {len(m.OUTPUTS)}")
    for k in worst:
        rel = np.max(np.abs(ys[:, k] - rr[:, k]) / (np.abs(rr[:, k]) + ATOL))
        print(f"  {m.OUTPUTS[k]:<30} max relative difference {rel:.2e}")

    # gradient of the mean of the output w.r.t. all inputs
    target = m.OUTPUTS.index(output)

    def loss(model: JaxModel) -> jax.Array:
        return jnp.mean(model.simulate(jnp.asarray(ts), segments, solver)[:, target])

    grad = jax.grad(loss)(model).p
    k = m.INPUTS.index(parameter)
    value = float(model.p[k])
    h = 1e-3 * abs(value)
    up = loss(model.with_inputs({parameter: value + h}))
    down = loss(model.with_inputs({parameter: value - h}))
    fd = (up - down) / (2 * h)
    print(
        f"d mean({output}) / d {parameter}: autodiff {float(grad[k]):.6e}, finite differences {float(fd):.6e}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(f"usage: python examples/verify_model.py NAME, a model of {MODELS_TOML.name}")
    main(sys.argv[1])
