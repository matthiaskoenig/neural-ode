"""HTML tables for the synthetic walkthroughs, built from SBML metadata and the experiment."""

from html import escape

from hybridode.data.config import DataConfig, Distribution
from hybridode.data.simulate import mechanistic_model


def _distribution(d: Distribution) -> str:
    if d.kind == "choice":
        return f"choice {d.values}"
    return f"{d.kind}({d.low:g}, {d.high:g})"


def system_overview(config: DataConfig) -> str:
    """Render the five vectors with effective noise, reference values and units."""
    model = mechanistic_model(config)
    module = model.module
    initial, _ = module.initial(model.p, config.times[0])
    states = dict(zip(module.STATES, initial, strict=True))
    inputs = dict(zip(module.INPUTS, model.p, strict=True))
    sections = [f"<h4>Time unit: {escape(module.TIME_UNIT or 'unspecified')}</h4>"]

    def table(title: str, column: str, entries: dict[str, str]) -> None:
        if not entries:
            return
        rows = []
        for key, value in entries.items():
            name, unit = module.METADATA.get(key, ("", ""))
            cells = (key, name or "-", unit or "-", value)
            rows.append("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in cells) + "</tr>")
        header = f"<table><tr><th>ID</th><th>Meaning</th><th>Unit</th><th>{column}</th></tr>"
        sections.append(f"<h4>{title}</h4>" + header + "".join(rows[:10]) + "</table>")
        if len(rows) > 10:
            sections.append(
                f"<details><summary>{len(rows) - 10} more</summary>"
                + header
                + "".join(rows[10:])
                + "</table></details>"
            )

    table(
        "Dynamic states",
        "Initial value",
        {
            k: _distribution(config.initial[k]) if k in config.initial else f"{float(v):g}"
            for k, v in states.items()
        },
    )
    table(
        "Derived quantities",
        "Role",
        {k: o.role for k, o in config.observables.items() if o.role == "derived"},
    )
    table("Covariates", "Distribution", {k: _distribution(d) for k, d in config.covariates.items()})
    varying = config.varying_parameters
    table(
        "Model parameters",
        "Reference or distribution",
        {
            k: _distribution(varying[k]) if k in varying else f"{float(inputs[k]):g}"
            for k in config.parameters
        },
    )
    names = config.measured_names
    table(
        "Observations",
        "Noise (additive, proportional)",
        {k: f"{a:g}, {b:g}" for k, a, b in zip(names, *config.noise(names), strict=True)},
    )
    other = set(module.CONSTANTS) - set(config.parameters) - set(config.initial) - set(config.covariates)
    sections.append(f"<p>Other model constants: {len(other)}</p>")
    return "".join(sections)
