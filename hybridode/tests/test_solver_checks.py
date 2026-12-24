"""What the solver of a trained model costs, how far it can be trusted, and what a prediction costs."""

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from matplotlib.figure import Figure

from hybridode.data.config import DataConfig, read_data_config
from hybridode.data.dataset import SyntheticData
from hybridode.evaluation.evaluate import evaluate
from hybridode.evaluation.figures import FIELD_CHECK_CAPTION
from hybridode.evaluation.protocol import default_protocol
from hybridode.evaluation.report import _runtime_lines
from hybridode.evaluation.solver_checks import function_evaluations, runtime, solver_checks
from hybridode.setup.blocks.ode import use_solver
from hybridode.setup.config import LearningConfig, override_learning_config
from hybridode.setup.io.load import load
from hybridode.setup.variants.a_mechanistic import MechanisticModel
from hybridode.tuning.train import train

from .conftest import SMALL_TIMES, write_data


@pytest.fixture
def short(small_learning: LearningConfig) -> LearningConfig:
    """A training which takes seconds."""
    values = {"training.adam_steps": 60, "training.lbfgs_steps": 3, "training.eval_every": 30}
    return override_learning_config(small_learning, {**values, "training.batch_size": 16})


@pytest.mark.parametrize("variant", ["d_neural_ode", "e_latent_ode"])
def test_solver_checks_of_a_trained_model(
    small_config: DataConfig, short: LearningConfig, small_synthetic: SyntheticData, variant: str
) -> None:
    network = load(train(small_config, short, variant=variant))[3].predictor
    test = small_synthetic.subset("test")

    counted = function_evaluations(network, test)
    assert counted["patients"] == 8 and len(test.x) > 8
    # the count of a patient is his own: it is about six evaluations per solver step
    steps = np.asarray(network.steps(jnp.asarray(test.times), jnp.asarray(test.x[:8])))
    assert 5 * steps.mean() <= counted["forward"]["mean"] <= 7 * steps.mean() + 3
    assert counted["forward"]["max"] >= counted["forward"]["mean"]
    # the gradient recomputes and differentiates the steps of the forward pass
    assert counted["backward"]["mean"] > counted["forward"]["mean"]

    checks = solver_checks(network, test)
    assert checks["evaluations"] == counted
    names = list(test.y_names)
    assert (
        set(checks["numerical_error"]["difference"])
        == set(names)
        == set(checks["solver_swap"]["nrmse_truth"])
    )
    # a tenth of the tolerances changes the prediction by far less than the scale of the observable
    assert 0 <= checks["numerical_error"]["max_difference"] < 0.05
    error = checks["numerical_error"]
    # e_num is a root mean square over the times of the distance of the state vector, so it lies between
    # zero and the largest distance, and the largest distance of the vector is at least that of any one
    assert 0 <= error["e_num"] <= error["e_num_max_patient"] <= error["max_distance"]
    assert error["max_distance"] >= error["max_difference"]
    # the accuracy reported is the same at tolerances ten times stricter
    for name, entry in error["nrmse_truth"].items():
        assert set(entry) == {"trained", "strict", "delta"} and name in names
        assert entry["delta"] == pytest.approx(entry["trained"] - entry["strict"])
        assert abs(entry["delta"]) < 0.01
    swap = checks["solver_swap"]
    assert swap["solver"] == default_protocol().solver.swap_solver
    for entry in swap["nrmse_truth"].values():
        assert entry["delta"] == pytest.approx(entry["trained"] - entry["swapped"])
        # another solver of the same order does not change an error which is not at the tolerance
        assert abs(entry["delta"]) < 0.01

    # the swap was only inside the check: the model is solved with the trained solver again
    x = jnp.asarray(test.x[:3])
    before = np.asarray(network.predict(jnp.asarray(test.times), x))
    with use_solver(default_protocol().solver.swap_solver):
        pass
    np.testing.assert_array_equal(np.asarray(network.predict(jnp.asarray(test.times), x)), before)


def test_runtime(small_config: DataConfig, short: LearningConfig, small_synthetic: SyntheticData) -> None:
    network = load(train(small_config, short, variant="b_simple_nn"))[3].predictor
    cost = runtime(network, small_synthetic.subset("test"), small_synthetic.subset("train"), 16)
    assert cost["patients"] == len(small_synthetic.subset("test").x) and cost["batch"] == 16
    assert cost["predict_seconds_per_patient"] > 0 and cost["gradient_seconds_per_batch"] > 0
    assert cost["peak_memory_bytes"] is None or cost["peak_memory_bytes"] > 0
    assert cost["device"] in {"cpu", "gpu", "tpu", "cuda", "rocm"}


def test_a_model_without_free_parameters_has_no_gradient_to_time(
    small_config: DataConfig, small_synthetic: SyntheticData
) -> None:
    """The reference model of A with all inputs known has no weights: the gradient is not timed."""
    model = MechanisticModel.create(small_config, small_synthetic, {})
    cost = runtime(model, small_synthetic.subset("test"), small_synthetic.subset("train"), 16, repeats=1)
    assert cost["gradient_seconds_per_batch"] is None and cost["predict_seconds_per_patient"] > 0
    assert "none: the model has no free parameter" in "\n".join(_runtime_lines(cost))


def test_evaluate_reports_the_solver_of_a_model_with_a_solver(
    small_config: DataConfig, short: LearningConfig, small_synthetic: SyntheticData, drawn: dict[str, Figure]
) -> None:
    run = train(small_config, short, variant="d_neural_ode")
    evaluate(run)
    evaluation = json.loads((run / "metrics.json").read_text())["evaluation"]
    assert set(evaluation["solver"]) == {"evaluations", "numerical_error", "solver_swap"}
    assert evaluation["runtime"]["predict_seconds_per_patient"] > 0
    text = (run / "report.md").read_text()
    for part in (
        "## Solver, on the test patients",
        "## Cost, on the test patients",
        "evaluations of the right-hand side",
    ):
        assert part in text
    assert "evaluations of the right-hand side are counted" in text  # the definition is beside the numbers
    # the figures of the class: the steps of the solver and the field of a Neural ODE, no latent start
    assert {"solver_steps.png", "field_check.png"} <= {path.name for path in run.iterdir()}
    assert not (run / "latent_inputs.png").exists()
    # the steps: one count per test patient, none of them zero
    (steps,) = drawn["solver_steps.png"].axes
    assert sum(bar.get_height() for bar in steps.patches) == len(small_synthetic.subset("test").x)
    assert min(bar.get_x() for bar in steps.patches) >= 1
    # the field: a panel for every observable, finite, and said to be a diagnostic of simulated data
    field = drawn["field_check.png"]
    shown = [axis for axis in field.axes if axis.get_visible()]
    assert [axis.get_title(loc="left") for axis in shown] == list(small_synthetic.y_names)
    for axis in shown:
        assert np.all(np.isfinite(axis.collections[0].get_offsets()))
    assert FIELD_CHECK_CAPTION in [text.get_text() for text in field.texts]

    # a network without a solver has a cost and no solver section
    plain = train(small_config, short, variant="b_simple_nn")
    evaluate(plain)
    evaluation = json.loads((plain / "metrics.json").read_text())["evaluation"]
    assert evaluation["solver"] is None and evaluation["runtime"]["gradient_seconds_per_batch"] > 0
    text = (plain / "report.md").read_text()
    assert "## Cost, on the test patients" in text and "## Solver, on the test patients" not in text
    assert not {"solver_steps.png", "field_check.png", "latent_inputs.png"} & {
        p.name for p in plain.iterdir()
    }


def test_evaluate_draws_no_latent_start_where_no_observable_is_an_input(
    short: LearningConfig, tmp_path: Path
) -> None:
    # the dose `Agut` is not measured here: it is no observable, so the start is one vector, no figure of it
    projected = read_data_config(
        write_data(tmp_path, n_subjects=48, times=SMALL_TIMES, observed='"projected"')
    )
    run = train(projected, short, variant="e_latent_ode")
    evaluate(run)
    names = {path.name for path in run.iterdir()}
    assert "solver_steps.png" in names and not {"latent_inputs.png", "field_check.png"} & names


def test_evaluate_draws_the_latent_start_where_the_inputs_are_initial_values(
    lotka_config: DataConfig, short: LearningConfig, lotka_synthetic: SyntheticData, drawn: dict[str, Figure]
) -> None:
    run = train(lotka_config, short, variant="e_latent_ode")
    evaluate(run)
    assert {"solver_steps.png", "latent_inputs.png"} <= {path.name for path in run.iterdir()}
    # a row for every component of the latent state, a column for every input of the patient
    image = drawn["latent_inputs.png"].axes[0].images[0].get_array()
    assert image.shape == (short.network.latent_size, len(lotka_synthetic.x_names)) and np.all(
        np.isfinite(image)
    )
