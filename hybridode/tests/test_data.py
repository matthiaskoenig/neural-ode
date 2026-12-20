"""Data generation: population, simulation of the panel, noise, split and files."""

from pathlib import Path

import numpy as np
import pytest
from sbml2jax.model import JaxModel, Segment, SolverSettings

from hybridode.data import io
from hybridode.data.config import ConfigError, DataConfig, Distribution, read_data_config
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
    assert first.shape == (small_config.n_subjects, 3)
    np.testing.assert_array_equal(first, second)


def test_panel_equals_single_simulations(small_config: DataConfig, small_panel: Panel) -> None:
    """The batched panel is the simulation of each patient on its own."""
    model = JaxModel.from_sbml(small_config.model.sbml_path())
    outputs = [model.module.OUTPUTS.index(name) for name in small_panel.y_names]
    for row in (0, 17, 47):  # one patient of each batch
        dose, ka, cl = small_panel.x[row]
        ys = model.with_inputs({"ka": ka, "CL": cl}).simulate(
            small_panel.times,
            [Segment(end=float(small_panel.times[-1]), changes={"Agut": dose})],
            SolverSettings(rtol=small_config.rtol, atol=small_config.atol),
        )
        np.testing.assert_allclose(small_panel.y_clean[row], np.asarray(ys)[:, outputs], rtol=1e-6, atol=1e-9)


def test_batches_do_not_change_the_panel(tmp_path: Path, small_panel: Panel) -> None:
    config = read_data_config(write_data(tmp_path, n_subjects=48, batch_size=7, times=SMALL_TIMES))
    y = simulate_panel(panel_model(config), config, small_panel.x)
    np.testing.assert_allclose(y, small_panel.y_clean, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("[covariates.ka]", "[covariates.kb]", "covariates"),
        ("[observables.E]", "[observables.F]", "observables"),
    ],
)
def test_ids_are_checked_against_the_model(tmp_path: Path, old: str, new: str, message: str) -> None:
    path = write_data(tmp_path)
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ConfigError, match=message):
        panel_model(read_data_config(path))


def test_dose_target_is_checked(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="dose target"):
        panel_model(read_data_config(write_data(tmp_path, target='"E"')))


def test_noise(small_config: DataConfig) -> None:
    """Standard deviation of the noise is additive + proportional * value; values are dropped."""
    clean = np.full((4000, 1, len(small_config.observables)), 2.0)
    y, mask = add_noise(clean, small_config, np.random.default_rng(0))
    sigma = [o.additive + o.proportional * 2.0 for o in small_config.observables.values()]
    np.testing.assert_allclose((y - clean).std(axis=(0, 1)), sigma, rtol=0.05)
    assert abs((~mask).mean() - small_config.missing_fraction) < 0.02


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
    assert small_panel.y.shape == small_panel.y_clean.shape == small_panel.mask.shape == (n, n_times, 3)
    assert small_panel.x_names == ("Agut", "ka", "CL") and small_panel.y_names == ("C", "E", "Aelim")
    parts = {part: small_panel.subset(part) for part in SPLITS}
    assert sum(len(panel.x) for panel in parts.values()) == n
    assert [len(parts[part].x) for part in SPLITS] == [28, 10, 10]
    assert all((parts[part].split == part).all() for part in SPLITS)
    with pytest.raises(ValueError, match="split must be one of"):
        small_panel.subset("training")
    # the concentration starts at zero and the dose reaches the plasma
    assert np.all(small_panel.y_clean[:, 0, 0] == 0) and np.all(small_panel.y_clean[:, 3, 0] > 0)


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
    for name in ("times", "x", "y", "y_clean", "mask", "split"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(small_panel, name))


def test_population_scale(small_config: DataConfig, small_panel: Panel, runs: Path) -> None:
    """The spread of the population comes from a reference sample, not from the patients of the panel."""
    scale = population_scale(small_config)
    assert scale.shape == (3,) and np.all(scale > 0)
    np.testing.assert_array_equal(scale, population_scale(small_config))
    # the same population, so the same spread up to the sampling error of 48 patients
    panel_std = np.array([small_panel.y_clean[..., k].std() for k in range(3)])
    np.testing.assert_allclose(scale, panel_std, rtol=0.35)
    # a reference sample is simulated once and kept next to the dataset
    assert not list(runs.glob("**/population_scale.json"))
    np.testing.assert_array_equal(reference_scale(small_config), scale)
    (path,) = runs.glob("**/population_scale.json")
    assert f'"n_reference": {io.N_REFERENCE}' in path.read_text()
    path.write_text(path.read_text().replace('"scale": [', '"scale": [100.0, '))
    # a stored value of the same size is used as it is
    assert len(reference_scale(small_config)) == 4
    path.write_text(path.read_text().replace(f'"n_reference": {io.N_REFERENCE}', '"n_reference": 7'))
    np.testing.assert_array_equal(reference_scale(small_config), scale)
