# hybridode

Neural networks on PK/PD data, in the three parts of a model: the setup (configuration, networks, the variants, the saved model), the tuning (loss, training) and the evaluation (metrics and figures), after the data. See [Models](../models/index.md).

## hybridode.data

The data comes first and knows nothing of the rest of the package.

::: hybridode.data.config

::: hybridode.data.population

::: hybridode.data.simulate

::: hybridode.data.dataset

::: hybridode.data.io

::: hybridode.data.studies

## hybridode.setup

What a model is made of: the configuration of the learning, the building blocks of the networks, the networks of the variants, the model of each variant and the files of a run.

::: hybridode.setup.config

::: hybridode.setup.mlp

::: hybridode.setup.scaling

::: hybridode.setup.error_model

::: hybridode.setup.ode

::: hybridode.setup.checkpoint

::: hybridode.setup.load

::: hybridode.setup.runs

### hybridode.setup.nn

::: hybridode.setup.nn.simple_nn

::: hybridode.setup.nn.neural_ode

::: hybridode.setup.nn.latent_ode

### hybridode.setup.variants

::: hybridode.setup.variants.simple_nn_surrogate

::: hybridode.setup.variants.neural_ode_surrogate

::: hybridode.setup.variants.latent_ode_surrogate

## hybridode.tuning

What the training minimizes and how it runs, with the diagnosis of a run on the training and validation patients, on which the model is chosen.

::: hybridode.tuning.objective

::: hybridode.tuning.fit

::: hybridode.tuning.diagnostics

::: hybridode.tuning.seeds

::: hybridode.tuning.train

The studies of the tuning, on top of the runs.

::: hybridode.tuning.space

::: hybridode.tuning.study

::: hybridode.tuning.numerics

::: hybridode.tuning.learning_curve

::: hybridode.tuning.repeat

::: hybridode.tuning.study_plots

::: hybridode.tuning.record

## hybridode.evaluation

The final assessment on the test patients.

::: hybridode.evaluation.evaluate

::: hybridode.evaluation.pkpd_metrics

::: hybridode.evaluation.solver_checks

::: hybridode.evaluation.information

::: hybridode.evaluation.report

::: hybridode.evaluation.summary

::: hybridode.evaluation.plots

## hybridode.reporting

The report of a variant, written once the setting is chosen: the study and the final runs in one folder.

::: hybridode.reporting.summary_report

::: hybridode.reporting.summary_plots

## Shared by the tuning and the evaluation

::: hybridode.shared.metrics

::: hybridode.shared.plotting
