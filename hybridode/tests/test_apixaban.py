"""The apixaban data of `configs/data/`: its ids exist in the pinned model (downloads the model once)."""

from pathlib import Path

import numpy as np

from hybridode.data.config import read_data_config
from hybridode.data.dataset import generate_panel

from .conftest import write_data


def test_small_apixaban_panel(tmp_path: Path) -> None:
    config = read_data_config(write_data(tmp_path, "apixaban.toml", n_subjects=4, times="[0, 60, 240, 1440]"))
    panel = generate_panel(config)
    assert panel.x_names == ("PODOSE_api", "BW", "KI__f_renal_function", "f_cirrhosis")
    assert panel.y_names == (
        *("Cve_api", "Cve_m1", "Cve_m7"),
        *("Aurine_api", "Aurine_m1", "Aurine_m7"),
        *("Afeces_api", "Afeces_m1", "Afeces_m2", "Afeces_m7"),
        *("antiXa_activity", "PT", "aPTT", "INR", "mPT"),
    )
    assert panel.y_clean.shape == (4, 4, 15) and np.all(np.isfinite(panel.y_clean))
    concentration, pt = (panel.y_clean[..., panel.y_names.index(name)] for name in ("Cve_api", "PT"))
    # no drug before the dose; the drug prolongs the prothrombin time
    assert np.all(concentration[:, 0] == 0) and np.all(concentration[:, 1] > 0)
    assert np.all(pt[:, 1] > pt[:, 0])
