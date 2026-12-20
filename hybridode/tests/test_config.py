"""The configuration of a run: the data and the network with its training."""

from pathlib import Path

import pytest

from hybridode.data.config import ConfigError, override_data_config, read_data_config
from hybridode.setup.config import read_learning_config

from .conftest import DATA, NETWORKS, write_data, write_network


@pytest.mark.parametrize("name", sorted(path.name for path in DATA.glob("*.toml")))
def test_data_of_the_repository(name: str) -> None:
    config = read_data_config(DATA / name)
    assert config.name == Path(name).stem
    assert config.subject_inputs == (config.dose_target, *config.covariates)
    assert len(config.subject_distributions) == len(config.subject_inputs)
    assert config.observables


@pytest.mark.parametrize("name", sorted(path.name for path in NETWORKS.glob("*.toml")))
def test_networks_of_the_repository(name: str) -> None:
    learning = read_learning_config(NETWORKS / name)
    assert learning.name == Path(name).stem
    assert learning.network.width > 0 and learning.training.adam_steps > 0


def test_absorption_data() -> None:
    config = read_data_config(DATA / "absorption.toml")
    assert config.subject_inputs == ("Agut", "ka", "CL")
    assert tuple(config.observables) == ("C", "E", "Aelim")
    assert config.model.sbml_path().name == "absorption.xml"
    # doses and loguniform covariates are positive and seen as logarithm by the network
    assert [d.log for d in config.subject_distributions] == [True, True, True]


def test_apixaban_data_is_pinned() -> None:
    model = read_data_config(DATA / "apixaban.toml").model
    assert model.path is None and model.name == "apixaban"
    assert len(model.ref) == 40 and len(model.sha256) == 64


def test_cumulative_observables(tmp_path: Path) -> None:
    """An observable which only accumulates is marked in the data file; the data do not depend on it."""
    config = read_data_config(DATA / "apixaban.toml")
    cumulative = {name for name, observable in config.observables.items() if observable.cumulative}
    assert cumulative == {name for name in config.observables if name.startswith(("Aurine", "Afeces"))}
    assert not any(read_data_config(DATA / "absorption.toml").observables[n].cumulative for n in ("C", "E"))
    base = write_data(tmp_path)
    marked = tmp_path / "marked.toml"
    marked.write_text(base.read_text().replace("[observables.E]", "[observables.E]\ncumulative = true"))
    assert read_data_config(marked).observables["E"].cumulative
    assert read_data_config(marked).data_hash() == read_data_config(base).data_hash()


def test_split_and_numerics_of_the_data_file(tmp_path: Path) -> None:
    """The split and the solver are tables of the data file, read once for every model of the case."""
    config = read_data_config(write_data(tmp_path, test_fraction=0.1))
    assert (config.validation_fraction, config.test_fraction, config.split_seed) == (0.2, 0.1, 0)
    assert config.numerics.solver == (1e-4, 1e-6, 4096)
    # the split has a seed of its own, which the data seed does not move
    path = write_data(tmp_path)
    text = (
        path.read_text()
        .replace("\nseed = 0\n", "\nseed = 3\n")
        .replace("seed = 0  # of the random", "seed = 5  # of the random")
    )
    path.write_text(text)
    other = read_data_config(path)
    assert (other.seed, other.split_seed) == (3, 5)


def test_numerics_are_not_part_of_the_network_file(tmp_path: Path) -> None:
    path = write_network(tmp_path)
    path.write_text(path.read_text().replace("[network]\n", "[network]\nrtol = 1e-3\n"))
    with pytest.raises(ConfigError, match="moved to \\[numerics\\]"):
        read_learning_config(path)


def test_override_of_the_numerics(tmp_path: Path) -> None:
    config = read_data_config(write_data(tmp_path))
    other = override_data_config(config, {"numerics.rtol": 1e-3, "numerics.max_steps": 7})
    assert other.numerics.solver == (1e-3, 1e-6, 7)
    # the data do not depend on the solver of the models, so the dataset is the same
    assert other.data_hash() == config.data_hash()
    assert other.model == config.model and other.n_subjects == config.n_subjects
    (tmp_path / "other.toml").write_text(other.text)
    assert read_data_config(tmp_path / "other.toml").numerics == other.numerics
    with pytest.raises(ConfigError, match="rtol"):
        override_data_config(config, {"numerics.rtol": 0.0})
    with pytest.raises(ConfigError, match="numerics"):
        override_data_config(config, {"split.seed": 1})


def test_data_hash(tmp_path: Path) -> None:
    base = read_data_config(write_data(tmp_path)).data_hash()
    # the seed and the population change the data, a comment does not
    assert read_data_config(write_data(tmp_path, seed=1)).data_hash() != base
    assert read_data_config(write_data(tmp_path, n_subjects=5)).data_hash() != base
    # so do the parts of the split, which are part of the dataset
    assert read_data_config(write_data(tmp_path, test_fraction=0.1)).data_hash() != base
    path = write_data(tmp_path)
    path.write_text("# a comment\n" + path.read_text())
    assert read_data_config(path).data_hash() == base


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"times": "[0, 10, 10]"}, "increasing"),
        ({"rtol": 0.0}, "rtol and atol"),
        ({"validation_fraction": 1.0}, "validation_fraction"),
        ({"test_fraction": 1.0}, "test_fraction"),
        ({"validation_fraction": 0.6, "test_fraction": 0.4}, "leave patients"),
        ({"n_subjects": 1}, "n_subjects"),
        ({"target": '"ka"'}, "dose target"),
        ({"values": "[]"}, "values"),
    ],
)
def test_data_errors(tmp_path: Path, values: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        read_data_config(write_data(tmp_path, **values))


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"activation": '"sine"'}, "activation"),
        ({"loss": '"l1"'}, "loss"),
        ({"weight_decay": -0.1}, "weight_decay"),
    ],
)
def test_network_errors(tmp_path: Path, values: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        read_learning_config(write_network(tmp_path, **values))


def test_training_options(tmp_path: Path) -> None:
    """Without the options the training is as before: likelihood, Adam, the seed of the data."""
    path = write_network(tmp_path)
    lines = [line for line in path.read_text().splitlines() if not line.startswith(("loss", "weight_decay"))]
    path.write_text("\n".join(lines))
    training = read_learning_config(path).training
    assert (training.loss, training.weight_decay, training.seed) == ("nll", 0.0, None)
    path.write_text(path.read_text() + '\nloss = "mse"\nweight_decay = 0.01\nseed = 7\n')
    training = read_learning_config(path).training
    assert (training.loss, training.weight_decay, training.seed) == ("mse", 0.01, 7)


def test_missing_key(tmp_path: Path) -> None:
    path = write_network(tmp_path)
    path.write_text(path.read_text().replace("adam_steps", "steps"))
    with pytest.raises(ConfigError, match="adam_steps"):
        read_learning_config(path)


def test_missing_model_file(tmp_path: Path) -> None:
    path = write_data(tmp_path)
    path.write_text(path.read_text().replace("absorption.xml", "nothing.xml"))
    with pytest.raises(ConfigError, match="does not exist"):
        read_data_config(path).model.sbml_path()


def test_times_as_range(tmp_path: Path) -> None:
    """`times` is a list, or `{ start, stop, step }` with both ends included."""
    config = read_data_config(write_data(tmp_path, times="{ start = 0, stop = 10, step = 2.5 }"))
    assert config.times == (0.0, 2.5, 5.0, 7.5, 10.0)
    with pytest.raises(ConfigError, match="step"):
        read_data_config(write_data(tmp_path, times="{ start = 0, stop = 10, step = 3 }"))


def test_basis_functions(tmp_path: Path) -> None:
    """`basis_functions` of the network is optional, 12 by default, at least 4."""
    default = read_learning_config(NETWORKS / "mlp_64x3_nll.toml")
    assert default.network.basis_functions == 12
    path = tmp_path / "basis.toml"
    path.write_text(default.text.replace("basis_functions = 12", "basis_functions = 3"))
    with pytest.raises(ConfigError, match="basis_functions"):
        read_learning_config(path)


def test_tuning_options(tmp_path: Path) -> None:
    """The knobs of the tuning have defaults which leave the training as it was."""
    config = read_learning_config(write_network(tmp_path))
    training = config.training
    assert (training.warmup, training.select, training.noise, training.weights) == (
        0.0,
        "objective",
        "free",
        {},
    )
    assert config.network.output_scale is None
    path = tmp_path / "other.toml"
    path.write_text(
        write_network(tmp_path, loss='"mse_log"')
        .read_text()
        .replace("[network]", "[network]\noutput_scale = 0.01")
        + '\nwarmup = 0.1\nselect = "mse"\nnoise = "fixed"\n[training.weights]\nC = 2.0\n'
    )
    config = read_learning_config(path)
    training = config.training
    assert (training.loss, training.warmup, training.select, training.noise) == (
        "mse_log",
        0.1,
        "mse",
        "fixed",
    )
    assert training.weights == {"C": 2.0} and config.network.output_scale == 0.01


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("warmup = 1.0", "warmup"),
        ('select = "loss"', "select"),
        ('noise = "learned"', "noise"),
        ("[training.weights]\nC = 0.0", "weights"),
    ],
)
def test_tuning_option_errors(tmp_path: Path, text: str, message: str) -> None:
    path = write_network(tmp_path)
    path.write_text(path.read_text() + "\n" + text + "\n")
    with pytest.raises(ConfigError, match=message):
        read_learning_config(path)


def test_output_scale_error(tmp_path: Path) -> None:
    path = write_network(tmp_path)
    path.write_text(path.read_text().replace("[network]", "[network]\noutput_scale = 0.0"))
    with pytest.raises(ConfigError, match="output_scale"):
        read_learning_config(path)
