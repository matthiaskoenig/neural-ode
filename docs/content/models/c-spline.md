# C, spline: a whole curve at once

Variant C is the [SimpleNN of variant B](b-simple-nn.md) with another last layer: instead of the observables at one time, the network gives the coefficients of a spline per observable, so one evaluation is the whole curve. It is a surrogate without mechanism, like B. What is the same for both (the [task](b-simple-nn.md#the-task), [data and network as two files](b-simple-nn.md#data-and-network-are-two-files), the [generated files](b-simple-nn.md#generated-files-are-not-in-the-repository) and [how it works](b-simple-nn.md#how-it-works)) is on the page of B.

## The spline output

| | inputs of the network | outputs of the network |
| --- | --- | --- |
| C, `c_spline` | dose, covariates | $M$ spline coefficients per observable, $M \times K$ values |

C predicts a whole curve in one call as a sum of fixed cubic B-splines, $\hat y_k(t) = \sum_{m=1}^{M} c_{mk} B_m(t)$, with the coefficients $c_{mk}$ from the network. The curve is smooth by construction and exists at any time from the first to the last sampling time. The knots are equally spaced in $\log(1 + t / \Delta t)$ with the smallest sampling interval $\Delta t$, dense early. $M$ is `basis_functions` of `[network]` (12 by default): too few round off steep parts, too many let the curve wiggle.

The outputs are scaled with one mean and standard deviation per observable over all times, as in B.

## Running it

Environment, data and network files as in [B](b-simple-nn.md#running-it); only the variant differs:

```bash
cd hybridode
uv run hybridode train configs/data/apixaban.toml configs/networks/mlp_64x3_nll.toml --variant c_spline
```

The run directory is `<data>/<network>/c_spline/<time>-<commit>`.

## Walk-through

[Walk-through of the spline variant](walkthrough-c-spline.md) is the notebook `hybridode/notebooks/walkthrough_c_spline.ipynb`, executed when the documentation is built.

## Result for apixaban

The data, the split and the network file are those of [B](b-simple-nn.md#result-for-apixaban). Errors of the spline network against the mechanistic model without noise, on the validation patients, R² / RMSE relative to the standard deviation:

| observable | R² / RMSE relative to the standard deviation |
| --- | --- |
| `Cve_api` | 1.000 / 0.021 |
| `Cve_m1` | 1.000 / 0.016 |
| `Cve_m7` | 1.000 / 0.014 |
| `Aurine_api` | 1.000 / 0.012 |
| `Aurine_m1` | 1.000 / 0.014 |
| `Aurine_m7` | 1.000 / 0.013 |
| `Afeces_api` | 1.000 / 0.007 |
| `Afeces_m1` | 1.000 / 0.015 |
| `Afeces_m2` | 1.000 / 0.014 |
| `Afeces_m7` | 1.000 / 0.014 |
| `antiXa_activity` | 1.000 / 0.021 |
| `PT` | 0.999 / 0.024 |
| `aPTT` | 0.999 / 0.022 |
| `INR` | 0.999 / 0.033 |
| `mPT` | 1.000 / 0.019 |

| | B | C |
| --- | --- | --- |
| parameters of the network | 9743 | 20340 |
| training time on a CPU | 401 s | 58 s |

C reaches the accuracy of B with twice the parameters and a seventh of the training time, because on a fixed time window the shape of a curve is a few spline coefficients and the network does not have to be run for every time. It cannot predict a time outside the first and the last sampling time.

## References

As for [B](b-simple-nn.md#references).
