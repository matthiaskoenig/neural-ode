#!/usr/bin/env sh
# Executes the walk-through notebooks of the modules, each in the environment of
# its module, and writes them as pages of the documentation. The pages and their
# figures are generated, not committed (see .gitignore). Run from anywhere:
#
#   sh docs/walkthroughs.sh
set -eu
docs=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# generated files of the hybridode notebook (datasets, runs) go to the temporary directory
export HYBRIDODE_RUNS="$work/runs"

# page MODULE NOTEBOOK PAGE: executes MODULE/notebooks/NOTEBOOK.ipynb, writes content/PAGE.md
page() {
    module=$1 notebook=$2 page=$3
    run="uv run --directory $docs/../$module --extra dev --locked jupyter nbconvert"
    $run --to notebook --execute "notebooks/$notebook.ipynb" --output-dir "$work" --output "$notebook"
    # figures of an earlier version of the page
    rm -rf "$docs/content/${page}_files"
    # a second pass merges the stream outputs, which the execution writes in pieces
    $run --to markdown --CoalesceStreamsPreprocessor.enabled=True "$work/$notebook.ipynb" \
        --output-dir "$docs/content/$(dirname "$page")" --output "$(basename "$page")"
}

page sbml2jax walkthrough sbml2jax/walkthrough
page hybridode walkthrough_a_mechanistic models/walkthrough-a-mechanistic
page hybridode walkthrough_b_simple_nn models/walkthrough-b-simple-nn
page hybridode walkthrough_c_spline models/walkthrough-c-spline
page hybridode walkthrough_d_neural_ode models/walkthrough-d-neural-ode
page hybridode walkthrough_e_latent_ode models/walkthrough-e-latent-ode
page hybridode walkthrough_model_comparison models/walkthrough-model-comparison
# notebooks/walkthrough_a_studydataexploration.ipynb is not a page: it needs a local copy of the study data
