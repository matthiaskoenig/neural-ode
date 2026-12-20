"""Shared fixtures: the configurations of `configs/`, and a small run which trains in seconds."""

import dataclasses
import re
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

from hybridode.data.config import DataConfig, read_data_config
from hybridode.data.dataset import Panel, generate_panel
from hybridode.data.io import RUNS_ENV
from hybridode.reporting.summary_report import REPORTS_ENV
from hybridode.setup.config import LearningConfig, read_learning_config
from hybridode.shared.plotting import save_figure

CONFIGS = Path(__file__).parents[1] / "configs"
DATA = CONFIGS / "data"
NETWORKS = CONFIGS / "networks"
#: the data and the network which belong together, as the walk-through and the documentation use them
PAIRS = (("absorption", "mlp_32x2_nll"), ("apixaban", "mlp_64x3_nll"))
#: the walk-throughs of the networks: B and C on both pairs, D and E on the small model, as
#: (notebook, data, network); the notebooks of A, of the Lotka-Volterra bench and of the data loading
#: are run by `test_walkthrough.py` with their own parameters
_NOTEBOOKS = Path(__file__).parents[1] / "notebooks"
WALKTHROUGHS = (
    *((_NOTEBOOKS / "walkthrough_b_simple_nn.ipynb", data, network) for data, network in PAIRS),
    (_NOTEBOOKS / "walkthrough_c_spline.ipynb", *PAIRS[0]),
    (_NOTEBOOKS / "walkthrough_d_neural_ode.ipynb", *PAIRS[0]),
    (_NOTEBOOKS / "walkthrough_e_latent_ode.ipynb", *PAIRS[0]),
)
#: sampling times of the small data of the tests
SMALL_TIMES = "[0, 5, 10, 20, 30, 45, 60, 90, 120, 180, 240]"
ABSORPTION_SBML = Path(__file__).parents[2] / "docs" / "content" / "examples" / "absorption.xml"
LOTKA_VOLTERRA_SBML = ABSORPTION_SBML.with_name("lotka_volterra.xml")


def _copy(source: Path, directory: Path, values: dict[str, object], sbml: Path = ABSORPTION_SBML) -> Path:
    """Copies a configuration with other values of keys (every `key = value` line of that key)."""
    text = source.read_text()
    # an absolute path with forward slashes, valid in TOML on every platform
    model = f'path = "{sbml.as_posix()}"'
    text = re.sub(r"^path = .*$", lambda _: model, text, flags=re.MULTILINE)
    for key, value in values.items():
        line = f"{key} = {value} "
        text, count = re.subn(rf"^{key} = [^#\n]*", lambda _, line=line: line, text, flags=re.MULTILINE)
        assert count >= 1, key
    path = directory / source.name
    path.write_text(text)
    return path


def write_data(
    directory: Path, source: str = "absorption.toml", sbml: Path = ABSORPTION_SBML, **values: object
) -> Path:
    """Copies a data file of `configs/data/` with other values of keys, and the model file `sbml`."""
    return _copy(DATA / source, directory, values, sbml)


def write_network(directory: Path, source: str = "mlp_32x2_nll.toml", **values: object) -> Path:
    """Copies a file of `configs/networks/` with other values of keys."""
    return _copy(NETWORKS / source, directory, values)


@pytest.fixture(autouse=True)
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every test writes its generated files into its own directory.

    The reference sample which gives the spread of the population is small here: every test has its own
    directory and would simulate the 5000 patients of the real one again.
    """
    directory = tmp_path / "runs"
    monkeypatch.setenv(RUNS_ENV, str(directory))
    monkeypatch.setenv(REPORTS_ENV, str(tmp_path / "reports"))
    monkeypatch.setattr("hybridode.data.dataset.N_REFERENCE", 100)
    monkeypatch.setattr("hybridode.data.io.N_REFERENCE", 100)
    return directory


@pytest.fixture(scope="session")
def small_data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The absorption data with few patients."""
    return write_data(tmp_path_factory.mktemp("data"), n_subjects=48, times=SMALL_TIMES)


@pytest.fixture(scope="session")
def small_network(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The small network with few steps."""
    return write_network(
        tmp_path_factory.mktemp("network"), adam_steps=300, lbfgs_steps=20, eval_every=50, batch_size=16
    )


@pytest.fixture(scope="session")
def small_config(small_data: Path) -> DataConfig:
    return read_data_config(small_data)


@pytest.fixture(scope="session")
def small_learning(small_network: Path) -> LearningConfig:
    return read_learning_config(small_network)


@pytest.fixture(scope="session")
def small_panel(small_config: DataConfig) -> Panel:
    return generate_panel(small_config)


#: the modules which draw figures and save them with `save_figure`
FIGURE_MODULES = (
    "hybridode.evaluation.figures",
    "hybridode.evaluation.plots",
    "hybridode.shared.fit_plots",
    "hybridode.mechanistic.plots",
    "hybridode.tuning.diagnostics",
    "hybridode.tuning.learning_curve",
    "hybridode.tuning.study_plots",
    "hybridode.reporting.summary_plots",
)


@pytest.fixture
def drawn(monkeypatch: pytest.MonkeyPatch) -> dict[str, Figure]:
    """The figures which are saved while the test runs, by file name, so that a test can look into them.

    The figure is still written: the test asserts what is in it (axes, labels, the data of the lines), which
    a file of some size does not say.
    """
    figures: dict[str, Figure] = {}

    def record(figure: Figure, path: Path) -> None:
        figures[Path(path).name] = figure
        save_figure(figure, path)

    for module in FIGURE_MODULES:
        monkeypatch.setattr(f"{module}.save_figure", record)
    return figures


#: the number of observables of apixaban, the largest case: a figure must show all of them
N_MANY = 15


@pytest.fixture(scope="session")
def many_config(small_config: DataConfig) -> DataConfig:
    """The configuration of the small case with `N_MANY` observables (the measured ones repeated)."""
    names = tuple(f"observable_{k:02d}" for k in range(N_MANY))
    one = next(iter(small_config.observables.values()))
    return dataclasses.replace(small_config, observables=dict.fromkeys(names, one))


@pytest.fixture(scope="session")
def many_panel(small_panel: Panel, many_config: DataConfig) -> Panel:
    """The panel of the small case with `N_MANY` observables."""
    repeats = -(-N_MANY // small_panel.y.shape[-1])

    def tile(array: np.ndarray) -> np.ndarray:
        return np.tile(array, (1, 1, repeats))[..., :N_MANY]

    return dataclasses.replace(
        small_panel,
        y=tile(small_panel.y),
        y_clean=tile(small_panel.y_clean),
        mask=tile(small_panel.mask),
        y_names=tuple(many_config.observables),
    )


@pytest.fixture(scope="session")
def lotka_config(tmp_path_factory: pytest.TempPathFactory) -> DataConfig:
    """The Lotka-Volterra data with few trajectories: the inputs are the initial values of the observables."""
    return read_data_config(
        write_data(
            tmp_path_factory.mktemp("lotka"),
            "lotka_volterra.toml",
            LOTKA_VOLTERRA_SBML,
            n_subjects=48,
            times="{ start = 0, stop = 5, step = 0.5 }",
        )
    )


@pytest.fixture(scope="session")
def lotka_panel(lotka_config: DataConfig) -> Panel:
    return generate_panel(lotka_config)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Puts the walk-throughs, which take minutes each, after every other test.

    The fast tests then finish first and a failure in them shows early; the notebooks run last.
    """
    items.sort(key=lambda item: item.path.name == "test_walkthrough.py")
