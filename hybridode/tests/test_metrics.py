"""The formulas of the errors, which the tuning and the evaluation share."""

import numpy as np
import pytest

from hybridode.data.dataset import Panel
from hybridode.shared.metrics import nrmse, panel_metrics, r2, rmse


def test_formulas() -> None:
    reference = np.array([1.0, 2.0, 3.0, 4.0])
    assert rmse(reference, reference) == 0 and r2(reference, reference) == 1
    np.testing.assert_allclose(rmse(reference + 1, reference), 1.0)
    # the mask keeps the values which exist
    np.testing.assert_allclose(rmse(reference + 1, reference, np.array([True, True, False, False])), 1.0)
    # the mean explains nothing
    mean = np.full(4, reference.mean())
    np.testing.assert_allclose([r2(mean, reference), nrmse(mean, reference)], [0.0, 1.0], atol=1e-12)
    # a constant reference has no variance to relate to
    assert np.isnan(r2(reference, np.ones(4))) and np.isnan(nrmse(reference, np.ones(4)))


def test_panel_metrics(small_panel: Panel) -> None:
    valid = small_panel.subset("valid")
    perfect = panel_metrics(valid.y_clean, valid)
    assert (perfect["split"], perfect["n_subjects"]) == ("valid", 10)
    for name, k in (("C", 0), ("E", 1)):
        values = perfect["observables"][name]
        assert values["rmse_truth"] == 0 and values["r2_truth"] == 1
        noise = (valid.y - valid.y_clean)[..., k][valid.mask[..., k]]
        np.testing.assert_allclose(values["rmse_data"], np.sqrt(np.mean(noise**2)), rtol=1e-12)
    # predicting the mean of every observable explains nothing
    mean = np.broadcast_to(valid.y_clean.mean(axis=(0, 1)), valid.y.shape)
    for values in panel_metrics(mean, valid)["observables"].values():
        np.testing.assert_allclose([values["r2_truth"], values["nrmse_truth"]], [0.0, 1.0], atol=1e-12)


def test_panel_metrics_name_the_part_of_the_split(small_panel: Panel) -> None:
    """The result says on which patients it was computed, so a number cannot be mistaken for another."""
    assert (
        panel_metrics(small_panel.y_clean[small_panel.split == "test"], small_panel.subset("test"))["split"]
        == "test"
    )
    with pytest.raises(ValueError, match="one part of the split"):
        panel_metrics(small_panel.y_clean, small_panel)
