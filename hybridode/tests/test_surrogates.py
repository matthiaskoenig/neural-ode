"""The checks of a surrogate: the mass balance of the truth, what breaks it, the violations and the speed."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from hybridode.data.config import Balance, ConfigError, DataConfig, read_data_config
from hybridode.data.dataset import SyntheticData, generate_data
from hybridode.data.simulate import mechanistic_model
from hybridode.evaluation.protocol import read_protocol
from hybridode.evaluation.surrogates import balance_terms, mass_balance, speed, violations
from hybridode.setup.variants.a_mechanistic import MechanisticModel

from .conftest import write_data


@pytest.fixture(scope="module")
def part(small_synthetic: SyntheticData) -> SyntheticData:
    return small_synthetic.subset("test")


def test_the_balance_of_the_data_file_holds_for_the_truth(
    small_config: DataConfig, part: SyntheticData
) -> None:
    """The amounts add up to the dose: the check of the data file itself, which a wrong balance fails."""
    terms = balance_terms(small_config.balance, part, mechanistic_model(small_config))
    assert terms is not None and terms.weights.shape == (len(part.x), 3)
    balance = mass_balance(part.y_clean, part, terms, 0.01)
    assert balance["applicable"] and balance["share"] == 0.0
    assert balance["truth_max_relative"] < 1e-4 and balance["max_relative"] == balance["truth_max_relative"]
    # a coefficient which is a name is the value of the patient where it varies, else that of the model
    assert "Vplasma" not in part.x_names and np.allclose(terms.weights[:, 1], terms.weights[0, 1])
    assert np.allclose(terms.total, part.x[:, part.x_names.index("Agut")])


def test_a_prediction_which_creates_mass_breaks_the_balance(
    small_config: DataConfig, part: SyntheticData
) -> None:
    terms = balance_terms(small_config.balance, part, mechanistic_model(small_config))
    broken = part.y_clean.copy()
    broken[2, :, part.y_names.index("Aelim")] *= 3.0
    balance = mass_balance(broken, part, terms, 0.01)
    assert balance["share"] == pytest.approx(1 / len(part.x))
    assert balance["max_relative"] > 0.05 and balance["truth_max_relative"] < 1e-4
    found = violations(broken, part, np.zeros(len(part.y_names)), (), terms, 0.01)
    assert [(v.row, v.kind) for v in found if v.kind == "mass_balance"] == [(2, "mass_balance")]


def test_the_balance_does_not_apply_where_an_amount_is_not_measured(tmp_path: Path) -> None:
    projected = read_data_config(write_data(tmp_path, n_subjects=48, observed='"projected"'))
    part = generate_data(projected).subset("test")
    assert "Agut" not in part.y_names
    assert balance_terms(projected.balance, part, mechanistic_model(projected)) is None
    assert mass_balance(part.y_clean, part, None, 0.01) == {"applicable": False}
    assert balance_terms(None, part, None) is None


def test_violations_are_negative_values_a_drug_before_the_dose_and_a_falling_cumulative_amount(
    part: SyntheticData,
) -> None:
    floors = np.full(len(part.y_names), 1e-3)
    clean = part.y_clean
    assert violations(clean, part, floors, ("Aelim",), None, 0.01) == []
    broken = clean.copy()
    c, aelim = part.y_names.index("C"), part.y_names.index("Aelim")
    broken[0, 3, c] = -1.0
    broken[1, 0, c] = 5.0
    broken[3, 5:, aelim] = 0.0
    found = {(v.row, v.kind, v.observable) for v in violations(broken, part, floors, ("Aelim",), None, 0.01)}
    assert (0, "negative", "C") in found
    assert (1, "before_dose", "C") in found
    assert (3, "decrease", "Aelim") in found


def test_a_surrogate_is_timed_against_the_mechanistic_model(
    small_config: DataConfig, part: SyntheticData
) -> None:
    class Constant:
        """A surrogate which does no work: faster than any solve."""

        output = "b_simple_nn"

        def predict(self, times: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
            return jnp.zeros((len(x), len(times), len(part.y_names))) + x[:, :1, None]

    model = MechanisticModel.create(small_config, part, {})
    timing = speed(Constant(), model, part, read_protocol())
    assert timing["patients"] == len(part.x)
    assert 0 < timing["seconds_per_patient"] < timing["mechanistic_seconds_per_patient"]
    assert timing["speedup"] == pytest.approx(
        timing["mechanistic_seconds_per_patient"] / timing["seconds_per_patient"]
    )


def test_the_balance_of_a_data_file_is_checked(small_data: Path, tmp_path: Path) -> None:
    text = small_data.read_text()
    for wrong, right, message in (
        ('total = "Agut"', 'total = "Nothing"', "not a quantity of"),
        ("Aelim = 1.0", "Nothing = 1.0", "are not observables"),
        ('C = "Vplasma"', 'C = "Nothing"', "not inputs of the model"),
    ):
        path = tmp_path / "wrong.toml"
        assert wrong in text
        path.write_text(text.replace(wrong, right))
        with pytest.raises(ConfigError, match=message):
            mechanistic_model(read_data_config(path))
    assert Balance("Agut", {"Agut": 1.0}).terms == {"Agut": 1.0}
