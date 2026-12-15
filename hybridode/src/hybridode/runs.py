"""Where generated files go: datasets, weights, logs and figures are not part of the repository.

All of them are written below one directory, `HYBRIDODE_RUNS` or
`~/.cache/hybridode/runs`. In Colab the variable points to a folder of Google
Drive. Every run records the commit, the configuration and the seed which
produced it.
"""

import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

from hybridode.config import DataConfig, LearningConfig

#: environment variable with the directory of the generated files
RUNS_ENV = "HYBRIDODE_RUNS"


def runs_dir() -> Path:
    """Root of the generated files, `HYBRIDODE_RUNS` or `~/.cache/hybridode/runs`."""
    return Path(os.environ.get(RUNS_ENV, Path.home() / ".cache" / "hybridode" / "runs"))


def dataset_path(config: DataConfig) -> Path:
    """File of the dataset of the data; a change of the data settings gives another file."""
    return runs_dir() / "datasets" / f"{config.name}-{config.data_hash()}" / "dataset.npz"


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


def new_run(
    data: DataConfig, learning: LearningConfig, variant: str = "simple_nn", output: str = "pointwise"
) -> Path:
    """Creates the directory of a new run with `data.toml`, `network.toml` and `run.json`.

    The directory is `<runs>/<data>/<network>/<output>/<time>-<commit>` for the
    SimpleNN-Surrogate and `<runs>/<data>/<network>/<variant>/<time>-<commit>` for
    the other variants, which have no output form. `run.json` holds what produced
    the run: the names of the data and the network, the variant, the output form
    (SimpleNN-Surrogate only), commit, the seeds of the data and the training,
    dataset, versions of the packages and the device.
    """
    import jax

    head, dirty = commit()
    started = datetime.now().astimezone()
    kind = output if variant == "simple_nn" else variant
    directory = runs_dir() / data.name / learning.name / kind / f"{started:%Y%m%d-%H%M%S}-{head[:7]}"
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "data.toml").write_text(data.text)
    (directory / "network.toml").write_text(learning.text)
    record = {
        "data": data.name,
        "network": learning.name,
        "variant": variant,
        **({"output": output} if variant == "simple_nn" else {}),
        "started": started.isoformat(timespec="seconds"),
        "commit": head,
        "uncommitted_changes": dirty,
        "seed": data.seed,
        "training_seed": data.seed if learning.training.seed is None else learning.training.seed,
        "dataset": str(dataset_path(data).relative_to(runs_dir())),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device": jax.default_backend(),
        "packages": {
            name: metadata.version(name)
            for name in ("hybridode", "sbml2jax", "jax", "equinox", "optax", "diffrax", "numpy")
        },
    }
    (directory / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    return directory
