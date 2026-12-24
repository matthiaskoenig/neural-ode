"""The configuration of a run: the data and the network with its training."""

import dataclasses
from pathlib import Path

import pytest

from hybridode.data.config import (
    ConfigError,
    override_data_config,
    parse_data_config,
    read_data_config,
    with_regime,
    with_vary_parameters,
)
from hybridode.setup.config import read_learning_config

from .conftest import DATA, NETWORKS, SYSTEMS, write_data, write_network


def test_the_configs_are_six_flat_files() -> None:
    assert sorted(path.name for path in DATA.iterdir()) == sorted(
        [*(f"{name}.toml" for name in SYSTEMS), "network.toml", "tuning.toml", "evaluation.toml"]
    )


@pytest.mark.parametrize("name", SYSTEMS)
@pytest.mark.parametrize("vary", [False, True])
def test_data_of_the_repository(name: str, vary: bool) -> None:
    config = with_vary_parameters(read_data_config(DATA / f"{name}.toml"), vary)
    assert config.name == name and config.vary_parameters is vary
    assert config.input_names == (*config.initial, *config.covariates, *config.varying_parameters)
    assert len(config.input_distributions) == len(config.input_names) > 0
    assert config.regime in ("noise_free", "noisy") and config.observed in ("full", "projected")
    assert config.observables and config.measured_names
    # a quantity is a known input or a fitted parameter, never both, and every parameter is one of them
    assert not set(config.varying_parameters) & set(config.fit_parameters)
    assert set(config.varying_parameters) | set(config.fit_parameters) == set(config.parameters)
    # the same file is read again from its own text
    assert parse_data_config(config.text, DATA, name).data_hash() == config.data_hash()


def test_the_network_file_of_the_repository() -> None:
    learning = read_learning_config(NETWORKS / "network.toml")
    assert learning.name == "network"
    assert learning.network.width > 0 and learning.training.adam_steps > 0


def test_absorption_data() -> None:
    config = read_data_config(DATA / "absorption.toml")
    assert tuple(config.initial) == ("Agut",)
    # the parameters are the same for every trajectory unless `vary_parameters` is set
    assert config.input_names == ("Agut",) and not config.vary_parameters
    assert tuple(config.fit_parameters) == ("ka", "CL", "Vplasma", "Emax", "EC50")
    varying = with_vary_parameters(config, True)
    assert (
        varying.input_names == ("Agut", "ka", "CL", "Vplasma", "Emax", "EC50") and not varying.fit_parameters
    )
    assert tuple(config.observables) == ("Agut", "C", "Aelim", "E")
    assert config.model.sbml_path().name == "absorption.xml"
    # the loguniform inputs are positive and seen as logarithm by the network, the uniform `Emax` is not
    assert [d.log for d in varying.input_distributions] == [True, True, True, True, False, True]
    assert [d.log for d in config.input_distributions] == [True]
    # the full vector is every observable, the projection leaves out the absorption compartment
    assert config.full_names == tuple(config.observables)
    assert dataclasses.replace(config, observed="projected").measured_names == ("C", "Aelim", "E")
    assert [config.observables[n].role for n in config.observables] == ["state", "state", "state", "derived"]


def test_the_cases_follow_the_data_chapter() -> None:
    """The three systems have the sizes, times and ranges of Tables 3.4 to 3.12 of `03-model_data.md`."""
    lv = read_data_config(DATA / "lotka_volterra.toml")
    assert (lv.n_subjects, len(lv.times), lv.times[-1], lv.missing_fraction) == (512, 21, 5.0, 0.0)
    assert lv.input_names == ("y1", "y2") and tuple(lv.parameters) == ("alpha", "beta", "gamma", "delta")
    assert with_vary_parameters(lv, True).input_names == ("y1", "y2", "alpha", "beta", "gamma", "delta")
    assert (lv.initial["y1"].low, lv.initial["y1"].high) == (0.2, 5.0)
    assert (lv.parameters["delta"].distribution.low, lv.parameters["delta"].distribution.high) == (0.8, 3.0)
    assert {(p.bounds.lower, p.bounds.upper, p.bounds.stage) for p in lv.parameters.values()} == {
        (0.2, 5.0, "")
    }
    assert [(o.additive, o.proportional) for o in lv.observables.values()] == [(0.1, 0.0), (0.1, 0.0)]

    absorption = read_data_config(DATA / "absorption.toml")
    assert (absorption.n_subjects, len(absorption.times), absorption.times[-1]) == (512, 241, 240.0)
    assert absorption.missing_fraction == 0.1
    assert (absorption.initial["Agut"].low, absorption.initial["Agut"].high) == (1.0, 50.0)
    assert {
        name: (p.bounds.lower, p.bounds.upper, p.bounds.stage) for name, p in absorption.parameters.items()
    } == {
        "ka": (0.001, 0.5, "PK"),
        "CL": (0.005, 2.0, "PK"),
        "Vplasma": (1.0, 25.0, "PK"),
        "Emax": (0.1, 5.0, "PD"),
        "EC50": (0.05, 5.0, "PD"),
    }
    assert all(absorption.observables[n].proportional == 0.05 for n in absorption.observables)
    assert absorption.observables["E"].role == "derived"

    apixaban = read_data_config(DATA / "apixaban.toml")
    assert (apixaban.n_subjects, len(apixaban.times), apixaban.times[-1]) == (256, 1441, 1440.0)
    assert apixaban.initial["PODOSE_api"].values == (2.5, 5.0, 10.0, 20.0)
    assert tuple(apixaban.covariates) == ("BW", "KI__f_renal_function", "f_cirrhosis")
    # the 24 parameters of the fit (14 PK, 10 PD) have no distribution, so they are always fitted
    assert len(apixaban.parameters) == 24 and all(
        p.distribution is None for p in apixaban.parameters.values()
    )
    assert [p.stage for p in apixaban.fit_parameters.values()].count("PK") == 14
    assert with_vary_parameters(apixaban, True).fit_parameters == apixaban.fit_parameters
    assert apixaban.input_names == ("PODOSE_api", "BW", "KI__f_renal_function", "f_cirrhosis")
    # the full vector: the 51 states and the 5 primary markers; the projection: the 20 clinical observables
    assert len(apixaban.full_names) == 56 and len(apixaban.observables) == 64
    projected = dataclasses.replace(apixaban, observed="projected").measured_names
    assert len(projected) == 20 and "Cve_m7" not in apixaban.observables
    assert {n for n in projected if apixaban.observables[n].role == "derived"} == {
        *("antiXa_activity", "PT", "aPTT", "INR", "mPT", "antiXa_activity_gram", "PT_ratio"),
        *("aPTT_ratio", "INR_relchange", "aPTT_relchange", "mPT_relchange"),
    }
    assert {apixaban.observables[n].fit for n in projected} == {"PK", "PD"}
    assert all(apixaban.observables[n].role == "derived" for n in apixaban.full_names if n in ("PT", "mPT"))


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


def test_regime_and_observed_vector_are_part_of_the_data(tmp_path: Path) -> None:
    """The noise-free and the noisy data are two datasets, the full vector and its projection too."""
    base = read_data_config(write_data(tmp_path))
    noise_free = read_data_config(write_data(tmp_path, regime='"noise_free"'))
    projected = read_data_config(write_data(tmp_path, observed='"projected"'))
    assert (base.regime, noise_free.regime, projected.observed) == ("noisy", "noise_free", "projected")
    assert len({base.data_hash(), noise_free.data_hash(), projected.data_hash()}) == 3
    # a change in code counts as well as one in the text
    assert dataclasses.replace(base, regime="noise_free").data_hash() == noise_free.data_hash()
    # the noise of the regime `noise_free` is zero and no value is dropped, the other noise is not used
    assert noise_free.missing == 0.0 and base.missing == base.missing_fraction > 0
    for names in (noise_free.measured_names, base.measured_names):
        additive, proportional = noise_free.noise(names)
        assert not additive.any() and not proportional.any()
    assert base.noise(base.measured_names)[0].min() > 0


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
        ({"regime": '"clean"'}, "regime"),
        ({"observed": '"all"'}, "observed"),
    ],
)
def test_data_errors(tmp_path: Path, values: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        read_data_config(write_data(tmp_path, **values))


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            "[parameters.ka]",
            "[initial.ka]\ndistribution = 'choice'\nvalues = [1.0]\n\n[parameters.ka]",
            "both",
        ),
        ('role = "derived"', 'role = "rate"', "role"),
        ("additive = 0.005", "additive = -0.005", "non-negative"),
        ("\nregime = ", "\nregime_ = ", "regime"),
    ],
)
def test_data_file_errors(tmp_path: Path, old: str, new: str, message: str) -> None:
    path = write_data(tmp_path)
    assert old in path.read_text()
    path.write_text(path.read_text().replace(old, new, 1))
    with pytest.raises(ConfigError, match=message):
        read_data_config(path)


def test_the_projection_must_leave_an_observable(tmp_path: Path) -> None:
    path = write_data(tmp_path, observed='"projected"')
    text = path.read_text()
    for name in ("C", "Aelim", "E"):  # `Agut` is not projected in the file
        text = text.replace(f"[observables.{name}]", f"[observables.{name}]\nprojected = false")
    path.write_text(text)
    with pytest.raises(ConfigError, match="leaves no observable"):
        read_data_config(path)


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
    default = read_learning_config(NETWORKS / "network.toml")
    assert default.network.basis_functions == 12
    path = tmp_path / "basis.toml"
    path.write_text(default.text.replace("basis_functions = 12", "basis_functions = 3"))
    with pytest.raises(ConfigError, match="basis_functions"):
        read_learning_config(path)


def _without_select(path: Path) -> Path:
    """The network file without its `select` key, so that the default of the key shows."""
    path.write_text(
        "\n".join(line for line in path.read_text().splitlines() if not line.startswith("select"))
    )
    return path


def test_the_network_file_is_a_smooth_network_with_the_mean_squared_error() -> None:
    """The one starting configuration (04-model-tuning.md, 2.1): silu, mse, the checkpoint chosen by mse."""
    training = read_learning_config(NETWORKS / "network.toml").training
    assert read_learning_config(NETWORKS / "network.toml").network.activation == "silu"
    assert (training.loss, training.select) == ("mse", "mse")


def test_tuning_options(tmp_path: Path) -> None:
    """The knobs of the tuning have defaults which leave the training as it was."""
    config = read_learning_config(_without_select(write_network(tmp_path)))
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
        _without_select(write_network(tmp_path, loss='"mse_log"'))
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
        ('noise = "bounded"', "noise"),
        ("[training.weights]\nC = 0.0", "weights"),
    ],
)
def test_tuning_option_errors(tmp_path: Path, text: str, message: str) -> None:
    path = _without_select(write_network(tmp_path))
    path.write_text(path.read_text() + "\n" + text + "\n")
    with pytest.raises(ConfigError, match=message):
        read_learning_config(path)


def test_output_scale_error(tmp_path: Path) -> None:
    path = write_network(tmp_path)
    path.write_text(path.read_text().replace("[network]", "[network]\noutput_scale = 0.0"))
    with pytest.raises(ConfigError, match="output_scale"):
        read_learning_config(path)


def test_a_regime_set_in_code_is_in_the_text_of_the_configuration(tmp_path: Path) -> None:
    """A run copies the text: read again, it gives the dataset of the configuration it came from."""
    base = read_data_config(write_data(tmp_path))
    changed = with_regime(base, "noise_free")
    again = parse_data_config(changed.text, tmp_path)
    assert (changed.regime, again.regime) == ("noise_free", "noise_free")
    assert again.data_hash() == changed.data_hash() != base.data_hash()
    with pytest.raises(ConfigError, match="regime"):
        with_regime(base, "clean")


def test_the_parameters_vary_or_are_fitted(tmp_path: Path) -> None:
    """`vary_parameters` decides between a known input of every model and a parameter of the fit of A."""
    fixed = read_data_config(write_data(tmp_path))
    varying = read_data_config(write_data(tmp_path, vary_parameters="true"))
    assert not fixed.vary_parameters and varying.vary_parameters
    assert set(fixed.fit_parameters) == set(fixed.parameters) and not fixed.varying_parameters
    assert set(varying.varying_parameters) == set(varying.parameters) and not varying.fit_parameters
    assert varying.parameter_names == tuple(varying.parameters) and not fixed.parameter_names
    # the data differ, and the code and the text agree
    assert fixed.data_hash() != varying.data_hash()
    changed = with_vary_parameters(fixed, True)
    assert changed.vary_parameters and changed.data_hash() == varying.data_hash()
    assert parse_data_config(changed.text, tmp_path).vary_parameters
    # the bounds of the fit are no part of the data of a fit, nor are the distributions while nothing varies
    bounds = tmp_path / "bounds.toml"
    bounds.write_text(write_data(tmp_path).read_text().replace("upper = 25.0", "upper = 30.0"))
    assert read_data_config(bounds).data_hash() == fixed.data_hash()
    bounds.write_text(write_data(tmp_path).read_text().replace("high = 15.0", "high = 16.0"))
    assert read_data_config(bounds).data_hash() == fixed.data_hash()
    bounds.write_text(bounds.read_text().replace("vary_parameters = false", "vary_parameters = true"))
    assert read_data_config(bounds).data_hash() != varying.data_hash()


def test_a_parameter_without_a_distribution_is_always_fitted(tmp_path: Path) -> None:
    path = write_data(tmp_path, vary_parameters="true")
    text = path.read_text().replace('distribution = "uniform"\nlow = 0.5\nhigh = 2.0\n', "")
    path.write_text(text)
    config = read_data_config(path)
    assert tuple(config.fit_parameters) == ("Emax",) and "Emax" not in config.input_names
    assert config.input_names == ("Agut", "ka", "CL", "Vplasma", "EC50")


def test_covariates_always_vary_and_are_inputs(tmp_path: Path) -> None:
    path = write_data(tmp_path)
    path.write_text(
        path.read_text() + '\n[covariates.BW]\ndistribution = "uniform"\nlow = 50.0\nhigh = 110.0\n'
    )
    config = read_data_config(path)
    assert not config.vary_parameters and config.input_names == ("Agut", "BW")
    assert config.input_distributions[1].low == 50.0
    # a covariate does not change what the fit adjusts, and it is part of the data
    assert config.fit_parameters == read_data_config(write_data(tmp_path)).fit_parameters
    assert config.data_hash() != read_data_config(write_data(tmp_path)).data_hash()


def test_the_regime_studies_needs_the_studies_table(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"needs a \[studies\] table"):
        read_data_config(write_data(tmp_path, regime='"studies"'))
    with pytest.raises(ConfigError, match=r"needs a \[studies\] table"):
        with_regime(read_data_config(write_data(tmp_path)), "studies")
    # the file of apixaban has one, and the regime is read without the studies themselves
    apixaban = read_data_config(DATA / "apixaban.toml")
    studies = with_regime(apixaban, "studies")
    assert studies.regime == "studies" and studies.missing == 0.0 and not studies.noise(["PT"])[0].any()
    assert studies.data_hash() not in (apixaban.data_hash(), with_regime(apixaban, "noise_free").data_hash())
    assert parse_data_config(studies.text, DATA, "apixaban.toml").regime == "studies"
    assert with_regime(studies, "noisy").text.count("[studies.") == studies.text.count("[studies.") > 0
    from hybridode.data.dataset import generate_panel

    with pytest.raises(ConfigError, match="no simulated panel"):
        generate_panel(studies)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("vary_parameters = false", "vary_parameters = 1", "vary_parameters"),
        ("lower = 0.001\n", "", "lower"),
        ("lower = 0.001", "lower = 0.6", "lower must be below upper"),
        ("start = 0.1", "start = 9.0", "start must be between"),
        (
            "[parameters.ka]",
            "[covariates.ka]\ndistribution = 'choice'\nvalues = [1.0]\n\n[parameters.ka]",
            "both",
        ),
    ],
)
def test_parameter_errors(tmp_path: Path, old: str, new: str, message: str) -> None:
    path = write_data(tmp_path)
    assert old in path.read_text()
    path.write_text(path.read_text().replace(old, new, 1))
    with pytest.raises(ConfigError, match=message):
        read_data_config(path)
