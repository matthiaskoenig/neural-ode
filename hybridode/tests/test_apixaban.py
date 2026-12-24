"""The apixaban data of `configs/`: its ids exist in the pinned model (downloads the model once)."""

from pathlib import Path

import numpy as np

from hybridode.data.config import read_data_config
from hybridode.data.dataset import generate_panel

from .conftest import write_data


def test_small_apixaban_panel(tmp_path: Path) -> None:
    config = read_data_config(
        write_data(tmp_path, "apixaban.toml", n_subjects=4, times="[0, 60, 240, 1440]", regime='"noise_free"')
    )
    panel = generate_panel(config)
    assert (
        panel.x_names == ("PODOSE_api", "BW", "KI__f_renal_function", "f_cirrhosis") and panel.n_initial == 1
    )
    # the full vector: the 51 states and the 5 primary markers, observed without noise
    assert len(panel.y_names) == 56 and panel.y_names == config.full_names
    assert panel.y_clean.shape == (4, 4, 56) and np.all(np.isfinite(panel.y_clean))
    np.testing.assert_array_equal(panel.y, panel.y_clean)
    amount, pt = (panel.y_clean[..., panel.y_names.index(name)] for name in ("Cve_api_amount", "PT"))
    # no drug before the dose; the drug prolongs the prothrombin time
    assert np.all(amount[:, 0] == 0) and np.all(amount[:, 1] > 0)
    assert np.all(pt[:, 1] > pt[:, 0])
    # the dose of every patient is the exact initial value of its dose state
    np.testing.assert_array_equal(panel.u0[:, panel.u0_names.index("PODOSE_api")], panel.x[:, 0])


def test_the_projection_to_the_clinical_observables(tmp_path: Path) -> None:
    config = read_data_config(
        write_data(
            tmp_path, "apixaban.toml", n_subjects=4, times="[0, 60, 240, 1440]", observed='"projected"'
        )
    )
    panel = generate_panel(config)
    assert len(panel.y_names) == 20 and panel.y.shape == (4, 4, 20)
    concentration = panel.y_clean[..., panel.y_names.index("Cve_api")]
    assert np.all(concentration[:, 0] == 0) and np.all(concentration[:, 1] > 0)
    # the full vector is kept as the exact initial values
    assert len(panel.u0_names) == 56
