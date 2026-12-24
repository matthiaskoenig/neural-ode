"""The loss, the optimization, the saved weights and the learning figure."""

import json
from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from matplotlib.figure import Figure

from hybridode.data.config import ConfigError, DataConfig
from hybridode.data.dataset import SyntheticData
from hybridode.evaluation.information import mean_nll, sigma_of
from hybridode.setup.blocks.error_model import FLOOR, ErrorModel, error_model
from hybridode.setup.blocks.metrics import HALF_LOG_2PI
from hybridode.setup.blocks.mlp import mlp
from hybridode.setup.blocks.scaling import Scaler
from hybridode.setup.config import LearningConfig, read_learning_config
from hybridode.setup.io.checkpoint import load_weights, save_weights
from hybridode.tuning.diagnostics import plot_learning
from hybridode.tuning.fit import FitSettings, fit, is_trainable
from hybridode.tuning.objective import gaussian_nll, mean_squared_error, mean_squared_log_error, objective
from hybridode.tuning.train import train

from .conftest import write_network

SETTINGS = FitSettings(batch_size=16, adam_steps=300, learning_rate=1e-2, lbfgs_steps=30, eval_every=50)


def test_gaussian_nll() -> None:
    prediction, observation = jnp.asarray([1.0, 2.0, 3.0]), jnp.asarray([1.5, 2.0, 100.0])
    sigma, mask = jnp.asarray([0.5, 2.0, 1.0]), jnp.asarray([True, True, False])
    expected = np.mean([np.log(0.5) + 0.5 * 1.0**2, np.log(2.0)])
    np.testing.assert_allclose(gaussian_nll(prediction, observation, sigma, mask), expected, rtol=1e-12)
    # values without a measurement do not change the loss or its gradient
    grad = jax.grad(gaussian_nll)(prediction, observation, sigma, mask)
    assert grad[2] == 0 and jnp.all(jnp.isfinite(grad))


def test_the_training_nll_and_the_evaluated_nll_differ_by_the_constant_only(
    small_synthetic: SyntheticData,
) -> None:
    """One formula for both: the loss leaves out `0.5 ln(2 pi)` (Table 2.1), the evaluation keeps it."""
    part = small_synthetic.subset("test")
    rng = np.random.default_rng(0)
    prediction = part.y_clean * (1 + 0.1 * rng.standard_normal(part.y_clean.shape))
    additive, proportional = np.full(len(part.y_names), 0.03), np.full(len(part.y_names), 0.07)
    sigma = sigma_of(prediction, additive, proportional)
    trained = gaussian_nll(
        jnp.asarray(prediction), jnp.asarray(part.y), jnp.asarray(sigma), jnp.asarray(part.mask)
    )
    evaluated = mean_nll(prediction, part, additive, proportional)["all"]
    assert float(trained) + HALF_LOG_2PI == pytest.approx(evaluated, rel=1e-12)
    assert HALF_LOG_2PI == pytest.approx(0.5 * np.log(2 * np.pi))


def test_mean_squared_error() -> None:
    prediction, observation = jnp.asarray([[1.0, 10.0], [2.0, 0.0]]), jnp.asarray([[2.0, 30.0], [2.0, 99.0]])
    scale, mask = jnp.asarray([1.0, 10.0]), jnp.asarray([[True, True], [True, False]])
    # residuals in units of the scale: 1, 2 and 0; the missing measurement is ignored
    np.testing.assert_allclose(
        mean_squared_error(prediction, observation, scale, mask), 5.0 / 3.0, rtol=1e-12
    )


def test_error_model() -> None:
    error = ErrorModel.create(np.asarray([2.0, 10.0]), additive=1.0, proportional=0.05)
    np.testing.assert_allclose(error.additive, [2.0, 10.0], rtol=1e-12)
    np.testing.assert_allclose(error.proportional, [0.05, 0.05], rtol=1e-12)
    np.testing.assert_allclose(error.sigma(jnp.asarray([[-4.0, 20.0]])), [[2.2, 11.0]], rtol=1e-12)


class Regression(eqx.Module):
    """A network with a scaler and an error model, as in the SimpleNN-Proxy."""

    scaler: Scaler
    network: eqx.nn.MLP
    error: ErrorModel


def _regression() -> tuple[Regression, tuple, tuple, callable]:
    rng = np.random.default_rng(0)
    x = rng.uniform(-2.0, 2.0, (160, 1))
    clean = np.sin(2.0 * x) + 3.0
    y = clean + (0.05 + 0.02 * clean) * rng.standard_normal(clean.shape)
    mask = np.ones_like(y, dtype=bool)
    model = Regression(
        scaler=Scaler.fit(x),
        network=mlp(1, 1, 16, 2, "tanh", jax.random.PRNGKey(0)),
        error=ErrorModel.create(np.asarray([y.std()])),
    )

    def loss(m: Regression, x: jax.Array, y: jax.Array, mask: jax.Array) -> jax.Array:
        prediction = jax.vmap(lambda row: m.network(m.scaler(row)))(x) + 3.0
        return gaussian_nll(prediction, y, m.error.sigma(prediction), mask)

    return model, (x[:120], y[:120], mask[:120]), (x[120:], y[120:], mask[120:]), loss


def test_fit() -> None:
    model, train, valid, loss = _regression()
    fitted, log = fit(model, loss, train, valid, SETTINGS, np.random.default_rng(0))
    assert [entry["phase"] for entry in log[:2]] == ["adam", "adam"] and log[-1]["phase"] == "lbfgs"
    assert log[0]["step"] == 0 and log[-1]["step"] == SETTINGS.adam_steps + SETTINGS.lbfgs_steps
    # the returned model is the one with the lowest validation loss
    best = min(entry["valid"] for entry in log)
    np.testing.assert_allclose(loss(fitted, *valid), best, rtol=1e-9)
    assert best < log[0]["valid"] - 1.0
    # the function is learned, and the noise is found: sigma at y = 3 is 0.05 + 0.02 * 3
    x = np.linspace(-1.8, 1.8, 50)[:, None]
    prediction = np.asarray(jax.vmap(lambda row: fitted.network(fitted.scaler(row)))(jnp.asarray(x))) + 3.0
    np.testing.assert_allclose(prediction, np.sin(2.0 * x) + 3.0, atol=0.1)
    np.testing.assert_allclose(fitted.error.sigma(jnp.asarray([3.0])), 0.11, rtol=0.3)
    # constants are not trained
    np.testing.assert_array_equal(fitted.scaler.shift, model.scaler.shift)
    np.testing.assert_array_equal(fitted.error.scale, model.error.scale)


def test_weight_decay() -> None:
    """AdamW decays the weight matrices: they end smaller than with plain Adam."""
    model, train, valid, loss = _regression()
    norms = []
    for weight_decay in (0.0, 0.5):
        settings = FitSettings(
            batch_size=16,
            adam_steps=200,
            learning_rate=1e-2,
            lbfgs_steps=0,
            eval_every=200,
            weight_decay=weight_decay,
        )
        fitted, _ = fit(model, loss, train, valid, settings, np.random.default_rng(0))
        norms.append(sum(float(jnp.sum(layer.weight**2)) for layer in fitted.network.layers))
    assert norms[1] < 0.9 * norms[0]


def test_fit_is_reproducible() -> None:
    model, train, valid, loss = _regression()
    settings = FitSettings(batch_size=16, adam_steps=40, learning_rate=1e-2, lbfgs_steps=3, eval_every=20)
    _, first = fit(model, loss, train, valid, settings, np.random.default_rng(1))
    _, second = fit(model, loss, train, valid, settings, np.random.default_rng(1))
    assert first == second


def test_loss_which_is_not_finite() -> None:
    model, train, valid, _ = _regression()

    def loss(m: Regression, *_: jax.Array) -> jax.Array:
        return jnp.sum(m.network.layers[0].weight) * jnp.nan

    with pytest.raises(FloatingPointError, match="not finite"):
        fit(model, loss, train, valid, SETTINGS, np.random.default_rng(0))


def test_weights(tmp_path: Path) -> None:
    model, _, valid, loss = _regression()
    path = tmp_path / "run" / "weights.eqx"
    save_weights(path, model)
    other = Regression(
        scaler=Scaler.fit(np.asarray([[0.0], [1.0]])),
        network=mlp(1, 1, 16, 2, "tanh", jax.random.PRNGKey(5)),
        error=ErrorModel.create(np.asarray([1.0])),
    )
    loaded = load_weights(path, other)
    np.testing.assert_array_equal(loaded.scaler.scale, model.scaler.scale)
    np.testing.assert_array_equal(loaded.error.scale, model.error.scale)
    np.testing.assert_allclose(loss(loaded, *valid), loss(model, *valid), rtol=1e-12)


def test_weights_of_the_observables() -> None:
    prediction, observation = jnp.asarray([[1.0, 10.0], [2.0, 0.0]]), jnp.asarray([[2.0, 30.0], [2.0, 99.0]])
    scale, mask = jnp.asarray([1.0, 10.0]), jnp.asarray([[True, True], [True, False]])
    # squared residuals in units of the scale: 1 and 4 for patient one, 0 for patient two
    plain = mean_squared_error(prediction, observation, scale, mask)
    np.testing.assert_allclose(mean_squared_error(prediction, observation, scale, mask, jnp.ones(2)), plain)
    # the weighted mean: (3 * 1 + 1 * 4 + 3 * 0) / (3 + 1 + 3)
    weighted = mean_squared_error(prediction, observation, scale, mask, jnp.asarray([3.0, 1.0]))
    np.testing.assert_allclose(weighted, 7.0 / 7.0, rtol=1e-12)
    sigma = jnp.ones_like(prediction)
    np.testing.assert_allclose(
        gaussian_nll(prediction, observation, sigma, mask, jnp.ones(2)),
        gaussian_nll(prediction, observation, sigma, mask),
        rtol=1e-12,
    )


def test_mean_squared_log_error() -> None:
    scale, mask = jnp.asarray([1.0]), jnp.ones((1, 3, 1), bool)
    observation = jnp.asarray([[[0.0], [1.0], [100.0]]])
    # a prediction of the same relative error everywhere costs the same, at 1 and at 100
    off = observation * 1.5
    value = mean_squared_log_error(off[:, 1:], observation[:, 1:], scale, mask[:, 1:])
    np.testing.assert_allclose(value, np.log(1.5) ** 2, rtol=0.05)
    # zero and negative values are finite, also in the gradient
    prediction = jnp.asarray([[[-1.0], [0.0], [1.0]]])
    assert jnp.isfinite(mean_squared_log_error(prediction, observation, scale, mask))
    assert jnp.all(jnp.isfinite(jax.grad(mean_squared_log_error)(prediction, observation, scale, mask)))


def test_the_logarithmic_loss_is_a_loss_of_the_objective_and_has_a_label() -> None:
    """`mse_log` is a loss of the thesis (`02-model_setup.md` Table 2.1): config, objective, figure."""
    from hybridode.setup.config import LOSSES
    from hybridode.setup.variants.base import PredictorBase, TrainedModel
    from hybridode.tuning.diagnostics import LOSS_LABELS

    assert "mse_log" in LOSSES and set(LOSSES) == set(LOSS_LABELS)

    class Constant(PredictorBase):
        scale_out: object

        def predict(self, times, x):
            return jnp.full((len(x), len(times), 1), 2.0)

    model = TrainedModel(predictor=Constant(scale_out=type("S", (), {"scale": jnp.ones(1)})()))
    times, x = jnp.arange(3.0), jnp.zeros((2, 1))
    y, mask = jnp.full((2, 3, 1), 4.0), jnp.ones((2, 3, 1), bool)
    value = objective(model, times, x, y, mask, kind="mse_log")
    np.testing.assert_allclose(value, np.log((4.0 + 0.01) / (2.0 + 0.01)) ** 2, rtol=1e-6)


def test_fixed_error_model_of_data_without_noise_is_the_floor(
    small_config: DataConfig, small_learning: LearningConfig
) -> None:
    """The regime `noise_free` has no noise to fix the error model to: it is the smallest positive one."""
    fixed = replace(small_learning, training=replace(small_learning.training, noise="fixed"))
    model = error_model(
        replace(small_config, regime="noise_free"), fixed, np.ones(len(small_config.measured_names))
    )
    np.testing.assert_allclose(model.proportional, FLOOR, rtol=1e-6)
    np.testing.assert_allclose(model.additive, FLOOR, rtol=1e-6)


def test_fixed_error_model_is_not_trained() -> None:
    scale = np.asarray([2.0, 10.0])
    fixed = ErrorModel.create(scale, np.asarray([0.5, 0.1]), np.asarray([0.2, 0.01]), trained=False)
    np.testing.assert_allclose(fixed.additive, [1.0, 1.0], rtol=1e-12)
    np.testing.assert_allclose(fixed.proportional, [0.2, 0.01], rtol=1e-12)
    # numpy leaves, so `fit` leaves them alone
    trained, _ = jax.tree.flatten(eqx.filter(fixed, is_trainable))
    assert trained == []


def test_log_columns_and_selection() -> None:
    """The log has the selection loss and the gradient norm; the returned model is the lowest selected."""
    model, train, valid, loss = _regression()

    def select(m: Regression, x: jax.Array, y: jax.Array, _: jax.Array) -> jax.Array:
        prediction = jax.vmap(lambda row: m.network(m.scaler(row)))(x) + 3.0
        return jnp.mean((prediction - y) ** 2)

    fitted, log = fit(model, loss, train, valid, SETTINGS, np.random.default_rng(0), select)
    assert all(np.isfinite(entry["grad_norm"]) and entry["grad_norm"] >= 0 for entry in log)
    best = min(entry["select"] for entry in log)
    np.testing.assert_allclose(select(fitted, *valid), best, rtol=1e-9)
    # without a selection loss it is the validation loss
    _, plain = fit(model, loss, train, valid, SETTINGS, np.random.default_rng(0))
    assert all(entry["select"] == entry["valid"] for entry in plain)


def test_warmup() -> None:
    """With a warmup the first steps are smaller, so the loss after a few steps is higher; it still learns."""
    model, train, valid, loss = _regression()
    kwargs = dict(batch_size=16, adam_steps=100, learning_rate=1e-2, lbfgs_steps=0, eval_every=10)
    _, plain = fit(model, loss, train, valid, FitSettings(**kwargs), np.random.default_rng(0))
    _, warm = fit(model, loss, train, valid, FitSettings(**kwargs, warmup=0.5), np.random.default_rng(0))
    assert warm[1]["train"] > plain[1]["train"]
    assert warm[-1]["train"] < warm[0]["train"] - 0.5


def test_learning_curve(tmp_path: Path, drawn: dict[str, Figure]) -> None:
    log = [
        {"step": 0, "phase": "adam", "train": 1.0, "valid": 1.1},
        {"step": 10, "phase": "adam", "train": 0.5, "valid": 0.7},
        {"step": 12, "phase": "lbfgs", "train": 0.4, "valid": 0.6},
    ]
    plot_learning(tmp_path / "learning.png", log, "learning")
    (axis,) = drawn["learning.png"].axes
    training, validation = axis.lines[0], axis.lines[1]
    assert training.get_label() == "training patients" and validation.get_label() == "validation patients"
    assert list(training.get_xdata()) == [0, 10, 12] and list(training.get_ydata()) == [1.0, 0.5, 0.4]
    assert list(validation.get_ydata()) == [1.1, 0.7, 0.6]
    assert axis.lines[2].get_xdata()[0] == 10  # the line where L-BFGS starts


def test_mean_squared_error_loss(small_config: DataConfig, tmp_path: Path) -> None:
    """With the mean squared error the network learns the synthetic data, the error model is not trained."""
    path = write_network(tmp_path, loss='"mse"', adam_steps=300, lbfgs_steps=20, eval_every=50, batch_size=16)
    run = train(small_config, read_learning_config(path), variant="b_simple_nn")
    metrics = json.loads((run / "metrics.json").read_text())
    for name in ("C", "E"):
        assert metrics["valid"]["observables"][name]["r2_truth"] > 0.6, name
        assert metrics["error_model"][name]["proportional"] == pytest.approx(0.05)


def test_knobs_of_the_tuning(small_config: DataConfig, small_learning: LearningConfig) -> None:
    """Fixed noise, selection by the standardized error, weights, warmup and the log loss in one run."""
    training = replace(
        small_learning.training,
        select="mse",
        noise="fixed",
        warmup=0.1,
        weights={"C": 2.0},
    )
    run = train(small_config, replace(small_learning, training=training), variant="b_simple_nn")
    metrics = json.loads((run / "metrics.json").read_text())
    # the error model is the noise of the data, and was not trained
    for name, observable in small_config.observables.items():
        assert metrics["error_model"][name]["proportional"] == pytest.approx(
            observable.proportional, rel=1e-6
        )
        assert metrics["error_model"][name]["additive"] == pytest.approx(observable.additive, rel=1e-6)
    checkpoint = json.loads((run / "run.json").read_text())["checkpoint"]
    assert checkpoint["criterion"] == "mse"
    # the log has the selection loss and the gradient norm; the checkpoint has the lowest of the last
    header, *rows = (run / "log.csv").read_text().splitlines()
    assert header == "step,phase,train,valid,select,grad_norm"
    selected = {int(row.split(",")[0]): float(row.split(",")[4]) for row in rows}
    assert checkpoint["select_loss"] == pytest.approx(min(selected.values()))
    # the gap between the validation and the training patients
    assert set(metrics["gap"]["nrmse_truth"]) == set(small_config.observables) and np.isfinite(
        metrics["gap"]["loss"]
    )
    for name in ("C", "E"):
        assert metrics["valid"]["observables"][name]["r2_truth"] > 0.8, name


def test_weights_name_observables_of_the_data(
    small_config: DataConfig, small_learning: LearningConfig
) -> None:
    training = replace(small_learning.training, weights={"nothing": 2.0})
    with pytest.raises(ConfigError, match="nothing"):
        train(small_config, replace(small_learning, training=training), variant="b_simple_nn")
