"""Where generated files go: datasets, weights, logs and figures are not part of the repository.

All of them are written below one directory, `HYBRIDODE_RUNS` or
`~/.cache/hybridode/runs`. In Colab the variable points to a folder of Google
Drive. Every run records the commit, the configuration and the seed which
produced it.
"""

import json
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

from hybridode.data.config import DataConfig
from hybridode.data.io import dataset_path, runs_dir
from hybridode.setup.config import LearningConfig, check_variant

#: the file of the covariances of the fitted stages of variant A, in the directory of its run
COVARIANCE_FILE = "fisher_covariance.json"


def commit() -> tuple[str, bool]:
    """The commit of the code and whether it has uncommitted changes.

    Read from the git repository of an editable installation, else from the
    installation record of pip (`pip install git+...`); `("unknown", False)`
    if neither exists.
    """
    directory = Path(__file__).parent
    try:
        head = subprocess.run(  # noqa: S603
            ["git", "-C", str(directory), "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(  # noqa: S603
            ["git", "-C", str(directory), "status", "--porcelain"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return head, bool(status)
    except (OSError, subprocess.CalledProcessError):
        pass
    try:
        direct_url = metadata.distribution("hybridode").read_text("direct_url.json")
        return json.loads(direct_url or "{}")["vcs_info"]["commit_id"], False
    except (metadata.PackageNotFoundError, KeyError, json.JSONDecodeError):
        return "unknown", False


def update_record(directory: Path, **fields: object) -> None:
    """Adds fields to the `run.json` of a run, for what is only known after the training."""
    path = directory / "run.json"
    record = json.loads(path.read_text())
    record.update(fields)
    path.write_text(json.dumps(record, indent=2) + "\n")


def new_run(
    data: DataConfig,
    learning: LearningConfig | None,
    variant: str = "b_simple_nn",
    directory: Path | None = None,
) -> Path:
    """Creates the directory of a new run with `data.toml`, `network.toml` and `run.json`.

    The directory is `<runs>/<data>/<network>/<variant>/<time>-<commit>`. `run.json`
    holds what produced the run: the names of the data and the network, the variant,
    commit, the seeds of the data and the training, dataset, versions of the packages
    and the device. A study gives the `directory`
    of its trials itself, which must not exist. The mechanistic model has no network: with
    `learning=None` the directory is `<runs>/<data>/<variant>/<time>-<commit>`, there is no
    `network.toml` and `network` in `run.json` is `null`.
    """
    import jax

    head, dirty = commit()
    started = datetime.now().astimezone()
    if directory is None:
        kind = check_variant(variant)
        parent = runs_dir() / data.name / ("" if learning is None else learning.name)
        directory = parent / kind / f"{started:%Y%m%d-%H%M%S}-{head[:7]}"
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "data.toml").write_text(data.text)
    if learning is not None:
        (directory / "network.toml").write_text(learning.text)
    record = {
        "data": data.name,
        "network": None if learning is None else learning.name,
        "variant": variant,
        "started": started.isoformat(timespec="seconds"),
        "commit": head,
        "uncommitted_changes": dirty,
        "seed": data.seed,
        "training_seed": data.seed
        if learning is None or learning.training.seed is None
        else learning.training.seed,
        "dataset": str(dataset_path(data).relative_to(runs_dir())),
        # where the model file was found, which the copy of the data file in the run may not lead to
        **({"model_path": str(data.model.path.resolve())} if data.model.path is not None else {}),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device": jax.default_backend(),
        "precision": "float64" if jax.config.x64_enabled else "float32",
        "generator": {
            "solver": data.generator_solver,
            "rtol": data.rtol,
            "atol": data.atol,
            "times": data.times,
        },
        "mechanistic_solver": data.numerics.mechanistic_solver,
        "packages": {
            name: metadata.version(name)
            for name in ("hybridode", "sbml2jax", "jax", "equinox", "optax", "diffrax", "numpy")
        },
    }
    (directory / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    return directory
