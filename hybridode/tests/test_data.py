"""Data generation: population, simulation of the panel, noise, split and files."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from sbml2jax.model import JaxModel, Segment, SolverSettings

from hybridode.data import io
from hybridode.data.config import (
    ConfigError,
    DataConfig,
    Distribution,
    read_data_config,
    with_vary_parameters,
)
from hybridode.data.dataset import (
    SPLITS,
    Panel,
    generate_panel,
    population_scale,
    split_subjects,
)
from hybridode.data.io import load_panel, reference_scale, save_panel
from hybridode.data.population import sample, sample_population
from hybridode.data.simulate import add_noise, panel_model, simulate_panel

from .conftest import SMALL_TIMES, write_data


def test_sample_within_bounds() -> None:
    rng = np.random.default_rng(0)
    uniform = sample(Distribution("uniform", low=2.0, high=3.0), 1000, rng)
    loguniform = sample(Distribution("loguniform", low=0.01, high=1.0), 1000, rng)
    choice = sample(Distribution("choice", values=(1.0, 5.0)), 1000, rng)
    assert 2.0 <= uniform.min() and uniform.max() <= 3.0
    assert 0.01 <= loguniform.min() and loguniform.max() <= 1.0
    # loguniform: half of the values below the geometric mean
    assert abs(np.mean(loguniform < 0.1) - 0.5) < 0.05
    assert set(choice) == {1.0, 5.0}


def test_population_is_reproducible(small_config: DataConfig) -> None:
    first = sample_population(small_config, np.random.default_rng(3))
    second = sample_population(small_config, np.random.default_rng(3))
    assert first.shape == (small_config.n_subjects, 1)  # the dose: the parameters are the same for everyone
    np.testing.assert_array_equal(first, second)
    varying = with_vary_parameters(small_config, True)
    assert sample_population(varying, np.random.default_rng(3)).shape == (varying.n_subjects, 6)


def test_panel_equals_single_simulations(small_config: DataConfig, small_panel: Panel) -> None:
    """The batched panel is the simulation of each patient on its own."""
    model = JaxModel.from_sbml(small_config.model.sbml_path())
    outputs = [model.module.OUTPUTS.index(name) for name in small_panel.y_names]
    for row in (0, 17, 47):  # one patient of each batch
        dose, *values = small_panel.x[row]
        inputs = dict(zip(small_panel.parameter_names, values, strict=True))
        ys = model.with_inputs(inputs).simulate(
            small_panel.times,
            [Segment(end=float(small_panel.times[-1]), changes={"Agut": dose})],
            SolverSettings(rtol=small_config.rtol, atol=small_config.atol),
        )
        np.testing.assert_allclose(small_panel.y_clean[row], np.asarray(ys)[:, outputs], rtol=1e-6, atol=1e-9)


def test_the_varying_parameters_are_the_inputs_of_the_simulation(tmp_path: Path) -> None:
    """With `vary_parameters` the panel is the simulation of each patient with the parameters of its row."""
    config = read_data_config(write_data(tmp_path, n_subjects=12, times=SMALL_TIMES, vary_parameters="true"))
    panel = generate_panel(config)
    assert panel.x_names == ("Agut", "ka", "CL", "Vplasma", "Emax", "EC50")
    assert panel.parameter_names == ("ka", "CL", "Vplasma", "Emax", "EC50")
    model = JaxModel.from_sbml(config.model.sbml_path())
    outputs = [model.module.OUTPUTS.index(name) for name in panel.y_names]
    for row in (0, 11):
        dose, *values = panel.x[row]
        ys = model.with_inputs(dict(zip(panel.parameter_names, values, strict=True))).simulate(
            panel.times,
            [Segment(end=float(panel.times[-1]), changes={"Agut": dose})],
            SolverSettings(rtol=config.rtol, atol=config.atol),
        )
        np.testing.assert_allclose(panel.y_clean[row], np.asarray(ys)[:, outputs], rtol=1e-6, atol=1e-9)
    # a panel in which the parameters are the same differs from it
    fixed = generate_panel(with_vary_parameters(config, False))
    assert fixed.x_names == ("Agut",) and not np.allclose(fixed.y_clean, panel.y_clean)


def test_batches_do_not_change_the_panel(tmp_path: Path, small_panel: Panel) -> None:
    config = read_data_config(write_data(tmp_path, n_subjects=48, batch_size=7, times=SMALL_TIMES))
    y = simulate_panel(panel_model(config), config, small_panel.x)
    np.testing.assert_allclose(y, small_panel.y_clean, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("[parameters.ka]", "[parameters.kb]", "parameters"),
        ("[initial.Agut]", "[initial.Dose]", "initial values"),
        ("[initial.Agut]", "[initial.E]", "initial values"),  # `E` is an output, no state or constant
        ("[observables.E]", "[observables.F]", "observables"),
    ],
)
def test_ids_are_checked_against_the_model(tmp_path: Path, old: str, new: str, message: str) -> None:
    path = write_data(tmp_path)
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ConfigError, match=message):
        panel_model(read_data_config(path))


def test_a_derived_observable_cannot_be_a_state(tmp_path: Path) -> None:
    path = write_data(tmp_path)
    text = path.read_text().replace(
        '# amount in the gut\nrole = "state"', '# amount in the gut\nrole = "derived"'
    )
    assert text != path.read_text()
    path.write_text(text)
    with pytest.raises(ConfigError, match="role derived"):
        panel_model(read_data_config(path))


def test_noise(small_config: DataConfig) -> None:
    """Standard deviation of the noise is additive + proportional * value; values are dropped."""
    clean = np.full((4000, 1, len(small_config.measured_names)), 2.0)
    y, mask = add_noise(clean, small_config, np.random.default_rng(0))
    sigma = [
        small_config.observables[n].additive + small_config.observables[n].proportional * 2.0
        for n in small_config.measured_names
    ]
    np.testing.assert_allclose((y - clean).std(axis=(0, 1)), sigma, rtol=0.05)
    assert abs((~mask).mean() - small_config.missing_fraction) < 0.02


def test_no_noise_and_no_missing_values_in_the_regime_noise_free(small_config: DataConfig) -> None:
    config = dataclasses.replace(small_config, regime="noise_free")
    clean = np.full((50, 3, len(config.measured_names)), 2.0)
    y, mask = add_noise(clean, config, np.random.default_rng(0))
    np.testing.assert_array_equal(y, clean)
    assert mask.all()


def test_split_by_subject() -> None:
    split = split_subjects(20, 0.2, 0.2, np.random.default_rng(0))
    assert {part: int((split == part).sum()) for part in SPLITS} == {"train": 12, "valid": 4, "test": 4}
    # no part is ever empty
    for validation, test in ((0.0, 0.0), (0.9, 0.9)):
        small = split_subjects(3, validation, test, np.random.default_rng(0))
        assert {part: int((small == part).sum()) for part in SPLITS} == {"train": 1, "valid": 1, "test": 1}


def test_the_split_has_its_own_seed(tmp_path: Path) -> None:
    """The seed of `[split]` moves the parts and nothing else; the sizes follow its fractions."""
    path = write_data(tmp_path, n_subjects=30, times="[0, 30, 60]")
    base = generate_panel(read_data_config(path))
    lines = path.read_text().splitlines()
    start = lines.index("[split]")
    lines = [line for k, line in enumerate(lines) if not (k > start and line.startswith("seed"))]
    lines.insert(start + 1, "seed = 9")
    path.write_text("\n".join(lines) + "\n")
    other = generate_panel(read_data_config(path))
    np.testing.assert_array_equal(other.x, base.x)
    np.testing.assert_array_equal(other.y, base.y)
    assert not np.array_equal(other.split, base.split)
    assert {part: int((other.split == part).sum()) for part in SPLITS} == {
        part: int((base.split == part).sum()) for part in SPLITS
    }


def test_panel(small_config: DataConfig, small_panel: Panel) -> None:
    n, n_times = small_config.n_subjects, len(small_config.times)
    assert small_panel.y.shape == small_panel.y_clean.shape == small_panel.mask.shape == (n, n_times, 4)
    assert small_panel.x_names == ("Agut",)
    assert small_panel.y_names == ("Agut", "C", "Aelim", "E")
    # the dose is the initial value; the five parameters are the same for every patient, no input
    assert small_panel.n_initial == 1 and small_panel.initial_names == ("Agut",)
    assert small_panel.parameter_names == ()
    parts = {part: small_panel.subset(part) for part in SPLITS}
    assert sum(len(panel.x) for panel in parts.values()) == n
    assert [len(parts[part].x) for part in SPLITS] == [28, 10, 10]
    assert all((parts[part].split == part).all() for part in SPLITS)
    with pytest.raises(ValueError, match="split must be one of"):
        small_panel.subset("training")
    # the concentration starts at zero and the dose reaches the plasma
    assert np.all(small_panel.y_clean[:, 0, 1] == 0) and np.all(small_panel.y_clean[:, 3, 1] > 0)


def test_the_exact_initial_values_are_kept(small_panel: Panel) -> None:
    """`u0` holds the values at the first time, the dose of every trajectory and the zero of the others."""
    assert small_panel.u0.shape == (len(small_panel.x), 4) and small_panel.u0_names == small_panel.y_names
    np.testing.assert_array_equal(small_panel.u0[:, small_panel.u0_names.index("Agut")], small_panel.x[:, 0])
    assert not small_panel.u0[:, 1:].any()
    np.testing.assert_array_equal(small_panel.u0, small_panel.y_clean[:, 0])
    np.testing.assert_array_equal(small_panel.subset("test").u0, small_panel.u0[small_panel.split == "test"])


def test_mass_is_conserved_in_the_noise_free_data(tmp_path: Path) -> None:
    """Agut + Vplasma * C + Aelim is the dose at every time, the exact truth of the full vector."""
    config = read_data_config(
        write_data(tmp_path, regime='"noise_free"', n_subjects=12, times=SMALL_TIMES, vary_parameters="true")
    )
    panel = generate_panel(config)
    np.testing.assert_array_equal(panel.y, panel.y_clean)
    assert panel.mask.all()
    agut, c, aelim = (panel.y_clean[..., panel.y_names.index(n)] for n in ("Agut", "C", "Aelim"))
    volume = panel.x[:, panel.x_names.index("Vplasma")][:, None]
    dose = np.broadcast_to(panel.x[:, :1], agut.shape)
    np.testing.assert_allclose(agut + volume * c + aelim, dose, rtol=1e-6)


def test_the_regimes_have_the_same_truth_and_the_projection_the_same_curves(tmp_path: Path) -> None:
    kwargs = {"n_subjects": 12, "times": SMALL_TIMES}
    noisy = generate_panel(read_data_config(write_data(tmp_path, **kwargs)))
    clean = generate_panel(read_data_config(write_data(tmp_path, regime='"noise_free"', **kwargs)))
    projected = generate_panel(read_data_config(write_data(tmp_path, observed='"projected"', **kwargs)))
    np.testing.assert_array_equal(noisy.y_clean, clean.y_clean)
    assert not np.array_equal(noisy.y, noisy.y_clean) and not noisy.mask.all()
    # the projection leaves out the absorption compartment, but keeps its exact initial value
    assert projected.y_names == ("C", "Aelim", "E") and projected.y.shape[-1] == 3
    assert projected.u0_names == ("Agut", "C", "Aelim", "E")
    np.testing.assert_array_equal(projected.u0, noisy.u0)
    np.testing.assert_array_equal(projected.y_clean, noisy.y_clean[..., 1:])


def test_generation_is_reproducible(small_config: DataConfig, small_panel: Panel) -> None:
    again = generate_panel(small_config)
    np.testing.assert_array_equal(again.x, small_panel.x)
    np.testing.assert_array_equal(again.y, small_panel.y)
    np.testing.assert_array_equal(again.split, small_panel.split)


def test_save_and_load(tmp_path: Path, small_panel: Panel) -> None:
    path = tmp_path / "data" / "dataset.npz"
    save_panel(path, small_panel)
    loaded = load_panel(path)
    assert loaded.x_names == small_panel.x_names and loaded.y_names == small_panel.y_names
    assert loaded.log_x == small_panel.log_x and all(isinstance(value, bool) for value in loaded.log_x)
    assert loaded.u0_names == small_panel.u0_names and loaded.n_initial == small_panel.n_initial
    for name in ("times", "x", "y", "y_clean", "mask", "split", "u0"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(small_panel, name))


def test_population_scale(small_config: DataConfig, small_panel: Panel, runs: Path) -> None:
    """The spread of the population comes from a reference sample, not from the patients of the panel."""
    scale = population_scale(small_config)
    assert scale.shape == (4,) and np.all(scale > 0)
    np.testing.assert_array_equal(scale, population_scale(small_config))
    # the same population, so the same spread up to the sampling error of 48 patients
    panel_std = np.array([small_panel.y_clean[..., k].std() for k in range(4)])
    np.testing.assert_allclose(scale, panel_std, rtol=0.35)
    # a reference sample is simulated once and kept next to the dataset
    assert not list(runs.glob("**/population_scale.json"))
    np.testing.assert_array_equal(reference_scale(small_config), scale)
    (path,) = runs.glob("**/population_scale.json")
    assert f'"n_reference": {io.N_REFERENCE}' in path.read_text()
    path.write_text(path.read_text().replace('"scale": [', '"scale": [100.0, '))
    # a stored value of the same size is used as it is
    assert len(reference_scale(small_config)) == 5
    path.write_text(path.read_text().replace(f'"n_reference": {io.N_REFERENCE}', '"n_reference": 7'))
    np.testing.assert_array_equal(reference_scale(small_config), scale)
