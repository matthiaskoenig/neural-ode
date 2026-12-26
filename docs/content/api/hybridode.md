# hybridode

Neural networks on PK/PD data, in five packages: the data, then the three parts of a model, the setup (configuration, building blocks, the variants, the saved model), the tuning (loss, training, fitting, the choice of the setting) and the evaluation (the final assessment on the test patients), and the reports on top. See [Models](../models/index.md).

## hybridode.data

The data comes first and knows nothing of the rest of the package.

::: hybridode.data.config

::: hybridode.data.population

::: hybridode.data.simulate

::: hybridode.data.dataset

::: hybridode.data.fitdata

::: hybridode.data.io

::: hybridode.data.studies

::: hybridode.data.study_split

::: hybridode.data.overview

## hybridode.setup

What a model is made of: the configuration of the learning, the building blocks of the networks, the model of each variant and the files of a run. The layers import each other in this order: `config`, `blocks`, `variants`, `io`.

::: hybridode.setup.config

### hybridode.setup.blocks

::: hybridode.setup.blocks.mlp

::: hybridode.setup.blocks.scaling

::: hybridode.setup.blocks.error_model

::: hybridode.setup.blocks.initial

::: hybridode.setup.blocks.ode

::: hybridode.setup.blocks.weights

::: hybridode.setup.blocks.metrics

::: hybridode.setup.blocks.numerics

::: hybridode.setup.blocks.plotting

### hybridode.setup.variants

::: hybridode.setup.variants.base

::: hybridode.setup.variants.a_mechanistic

::: hybridode.setup.variants.b_simple_nn

::: hybridode.setup.variants.c_spline

::: hybridode.setup.variants.d_neural_ode

::: hybridode.setup.variants.e_latent_ode

### hybridode.setup.io

::: hybridode.setup.io.runs

::: hybridode.setup.io.checkpoint

::: hybridode.setup.io.load

## hybridode.tuning

What the training minimizes and how it runs, with the diagnosis of a run on the training and validation patients, on which the model is chosen.

::: hybridode.tuning.objective

::: hybridode.tuning.fit

::: hybridode.tuning.diagnostics

::: hybridode.tuning.train

The studies of the tuning, on top of the runs.

::: hybridode.tuning.space

::: hybridode.tuning.study

::: hybridode.tuning.rounds

::: hybridode.tuning.numerics

::: hybridode.tuning.learning_curve

::: hybridode.tuning.repeat

::: hybridode.tuning.study_plots

::: hybridode.tuning.record

### hybridode.tuning.fitting

The fit of the mechanistic model (variant A): the cost, the multistart, the stages and the strategy of the fit, the identifiability and the recovery of the parameters.

::: hybridode.tuning.fitting.objective

::: hybridode.tuning.fitting.optimize

::: hybridode.tuning.fitting.stages

::: hybridode.tuning.fitting.strategy

::: hybridode.tuning.fitting.identifiability

::: hybridode.tuning.fitting.recovery

::: hybridode.tuning.fitting.plots

::: hybridode.tuning.fitting.run

## hybridode.evaluation

The final assessment on the test patients, with the evaluation protocol and the fit measures of the published model.

::: hybridode.evaluation.evaluate

::: hybridode.evaluation.protocol

::: hybridode.evaluation.pkpd_metrics

::: hybridode.evaluation.solver_checks

::: hybridode.evaluation.surrogates

::: hybridode.evaluation.information

::: hybridode.evaluation.uncertainty

::: hybridode.evaluation.extrapolation

::: hybridode.evaluation.interpolation

::: hybridode.evaluation.oscillation

::: hybridode.evaluation.recovery

::: hybridode.evaluation.ensemble

::: hybridode.evaluation.summary

::: hybridode.evaluation.report

::: hybridode.evaluation.fit_metrics

::: hybridode.evaluation.fit_plots

::: hybridode.evaluation.figures

::: hybridode.evaluation.plots

## hybridode.reporting

The report of a variant, written once the setting is chosen: the study and the final runs in one folder, and the comparison of the variants.

::: hybridode.reporting.summary_report

::: hybridode.reporting.evaluation_section

::: hybridode.reporting.claims

::: hybridode.reporting.comparison

::: hybridode.reporting.summary_plots

::: hybridode.reporting.text

::: hybridode.reporting.pdf
