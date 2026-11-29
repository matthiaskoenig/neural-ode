"""Generation of the Python module of a model.

`generate` writes a `ModelSystem` as the source of a module with

- `INPUTS`, `INPUT_VALUES`: names and SBML values of the inputs `p`,
- `STATES`, `CONSTANTS`, `OUTPUTS`: names of `y`, `c` and the outputs,
- `SPECIES`: compartment and `hasOnlySubstanceUnits` of every species,
- `initial(p, t=0.0) -> (y0, c)`: the state and the constants at the start,
- `rhs(t, y, c) -> dy/dt`: the right-hand side for diffrax,
- `outputs(t, y, c)`: the SBML values of all outputs at one time point,
- `EVENTS` and, for a model with events, the functions of their triggers,
  delays, priorities and assignments (`event_triggers`, `event_conditions`,
  `event_delay`, `event_priorities`, `event_values`, `event_assign`), which
  `model.JaxModel.simulate` executes.

Every function evaluates only the definitions it needs, in an order in which
each definition comes after the ones it uses (topological order). The module
is plain Python with `jax.numpy`: readable, versioned with the model and
traceable with `jit`, `grad` and `vmap`.
"""

import math
from collections.abc import Iterable

from sbml2jax import __version__
from sbml2jax.analysis import EventInfo, ModelSystem
from sbml2jax.jaxmath import Expr


class CodegenError(ValueError):
    """The system cannot be written, e.g. a cyclic or missing definition."""


def order(needed: Iterable[str], definitions: dict[str, Expr], known: set[str]) -> list[str]:
    """Return the definitions `needed` requires, each after its dependencies.

    Args:
        needed: identifiers whose values are required.
        definitions: identifier -> expression.
        known: identifiers which have values already (arguments).

    Returns:
        The identifiers to define, in topological order.

    Raises:
        CodegenError: a dependency cycle (e.g. assignment rules which use each
            other) or an identifier without definition.
    """
    result: list[str] = []
    done: set[str] = set(known)
    active: list[str] = []

    def visit(name: str) -> None:
        if name in done:
            return
        if name in active:
            cycle = " -> ".join([*active[active.index(name) :], name])
            raise CodegenError(f"cyclic definitions: {cycle}")
        if name not in definitions:
            raise CodegenError(f"'{name}' has no definition")
        active.append(name)
        for dep in sorted(definitions[name].deps):
            visit(dep)
        active.pop()
        done.add(name)
        result.append(name)

    for name in needed:
        visit(name)
    return result


def _float(value: float) -> str:
    """Return the source of a float, `float("nan")` and `float("inf")` for special values."""
    if math.isfinite(value):
        return repr(float(value))
    return f'float("{value}")'


def _tuple(values: Iterable[str]) -> str:
    """Return the source of a tuple of strings."""
    items = [repr(v) for v in values]
    if len(items) == 1:
        return f"({items[0]},)"
    return "(\n" + "".join(f"    {item},\n" for item in items) + ")"


def _array(names: list[str], indent: str = "    ") -> str:
    """Return the source of `jnp.array` of the identifiers `names`."""
    return f"{indent}return jnp.array([" + ", ".join(names) + "])\n"


def _function(
    signature: str,
    doc: str,
    unpack: list[tuple[str, str]],
    lines: list[tuple[str, Expr]],
    result: str,
) -> str:
    """Return the source of a function."""
    out = [f"def {signature}:\n", f'    """{doc}"""\n']
    out += [f"    {name} = {vector}\n" for name, vector in unpack]
    out += [f"    {name} = {expr.code}\n" for name, expr in lines]
    out.append(result)
    return "".join(out)


def _expr_function(
    signature: str,
    doc: str,
    system: ModelSystem,
    unpack: list[tuple[str, str]],
    exprs: list[Expr],
    result: str,
) -> str:
    """Return a function of `(t, y, c)` which evaluates `exprs` into `result`."""
    known = set(system.states) | set(system.constants) | {"t"}
    needed = sorted(set().union(*(e.deps for e in exprs)) - {"t"})
    lines = order(needed, system.computed, known)
    used = set(needed)
    for name in lines:
        used |= system.computed[name].deps
    return _function(
        signature,
        doc,
        [(name, vector) for name, vector in unpack if name in used],
        [(name, system.computed[name]) for name in lines],
        result,
    )


def _float_array(codes: list[str]) -> str:
    """Return the source of `return jnp.array([...], dtype=float)`."""
    return "    return jnp.array([" + ", ".join(codes) + "], dtype=float)\n"


def _switch(signature: str, doc: str, functions: list[str], arguments: str) -> str:
    """Return a function which calls the function of the index `k`."""
    return (
        f"def {signature}:\n"
        f'    """{doc}"""\n'
        f"    return jax.lax.switch(k, [{', '.join(functions)}], {arguments})\n"
    )


def _index(system: ModelSystem, name: str, vector: str) -> int:
    """Return the index of `name` in the states (`y`) or the constants (`c`)."""
    return (system.states if vector == "y" else system.constants).index(name)


def _event(
    system: ModelSystem, unpack: list[tuple[str, str]], k: int, event: EventInfo, width: int
) -> list[str]:
    """Return the functions of the event `k`: delay, values, sizes and assignment."""
    out: list[str] = []
    if event.delay is not None:
        out.append(
            _expr_function(
                f"_event{k}_delay(t, y, c)",
                f"Return the delay of `{event.sid}`, evaluated when its trigger turns true.",
                system,
                unpack,
                [event.delay],
                f"    return jnp.asarray({event.delay.code}, dtype=float)\n",
            )
        )
    values = [a.value for a in event.assignments]
    padding = ["0.0"] * (width - len(values))
    out.append(
        _expr_function(
            f"_event{k}_values(t, y, c)",
            f"Return the values `{event.sid}` assigns.",
            system,
            unpack,
            values,
            _float_array([v.code for v in values] + padding),
        )
    )
    compartments = sorted(
        {a.compartment for a in event.assignments if a.compartment} | {comp for _, comp in event.rescaled}
    )
    if compartments:
        out.append(
            _expr_function(
                f"_event{k}_sizes(t, y, c)",
                f"Return the sizes of the compartments of the species `{event.sid}` assigns or rescales.",
                system,
                unpack,
                [Expr(name, frozenset({name})) for name in compartments],
                _float_array(compartments),
            )
        )
    lines = [f"def _event{k}_assign(t, y, c, values):\n", f'    """Execute `{event.sid}`."""\n']
    if event.rescaled:
        lines.append(f"    sizes_before = _event{k}_sizes(t, y, c)\n")
    for j, a in enumerate(event.assignments):
        if a.compartment is None:
            index = _index(system, a.target, a.vector)
            lines.append(f"    {a.vector} = {a.vector}.at[{index}].set(values[{j}])\n")
    if compartments:
        lines.append(f"    sizes = _event{k}_sizes(t, y, c)\n")
    for j, a in enumerate(event.assignments):
        if a.compartment is not None:
            index = _index(system, a.target, a.vector)
            size = compartments.index(a.compartment)
            lines.append(f"    {a.vector} = {a.vector}.at[{index}].set(values[{j}] * sizes[{size}])\n")
    for state, compartment in event.rescaled:
        index = system.states.index(state)
        size = compartments.index(compartment)
        lines.append(f"    y = y.at[{index}].set(y[{index}] * sizes_before[{size}] / sizes[{size}])\n")
    lines.append("    return y, c\n")
    out.append("".join(lines))
    return out


def _event_functions(system: ModelSystem, unpack: list[tuple[str, str]]) -> str:
    """Return the source of the event functions of `system`."""
    events = system.events
    width = max([len(e.assignments) for e in events] + [1])
    out: list[str] = [
        _expr_function(
            "event_triggers(t, y, c)",
            "Return the root function of each trigger, positive where it holds.",
            system,
            unpack,
            [e.root for e in events],
            _float_array([e.root.code for e in events]),
        ),
        _expr_function(
            "event_conditions(t, y, c)",
            "Return whether the trigger of each event holds.",
            system,
            unpack,
            [e.trigger for e in events],
            "    return jnp.array([" + ", ".join(e.trigger.code for e in events) + "], dtype=bool)\n",
        ),
    ]
    priorities = [e.priority if e.priority is not None else Expr("0.0") for e in events]
    out.append(
        _expr_function(
            "event_priorities(t, y, c)",
            "Return the priority of each event, 0 for an event without a priority.",
            system,
            unpack,
            priorities,
            _float_array([p.code for p in priorities]),
        )
    )
    for k, event in enumerate(events):
        out += _event(system, unpack, k, event, width)
    out.append(
        "def _no_delay(t, y, c):\n"
        '    """Return the delay of an event without a delay."""\n'
        "    return jnp.asarray(0.0)\n"
    )
    delays = [f"_event{k}_delay" if e.delay is not None else "_no_delay" for k, e in enumerate(events)]
    out.append(_switch("event_delay(k, t, y, c)", "Return the delay of the event `k`.", delays, "t, y, c"))
    out.append(
        _switch(
            "event_values(k, t, y, c)",
            f"Return the values the event `k` assigns, padded to {width}.",
            [f"_event{k}_values" for k in range(len(events))],
            "t, y, c",
        )
    )
    out.append(
        _switch(
            "event_assign(k, t, y, c, values)",
            "Execute the event `k`: the states and constants with its values.",
            [f"_event{k}_assign" for k in range(len(events))],
            "t, y, c, values",
        )
    )
    return "\n\n".join(out)


def _bools(values: Iterable[bool]) -> str:
    """Return the source of a tuple of booleans."""
    items = [repr(bool(v)) for v in values]
    return "(" + ", ".join(items) + ("," if len(items) == 1 else "") + ")"


def generate(system: ModelSystem, source: str = "") -> str:
    """Return the source of the Python module of `system`.

    Args:
        system: the analysed model.
        source: name of the SBML file, for the docstring.

    Returns:
        The module source.
    """
    inputs = list(system.inputs)
    output_ids = list(system.outputs)
    output_names = [system.outputs[sid] for sid in output_ids]

    # initial(p, t): inputs -> states and constants at the start
    known_initial = set(inputs) | {"t"}
    initial_lines = order([*system.states, *system.constants], system.initial, known_initial)
    initial_fn = _function(
        "initial(p, t=0.0)",
        "Return the states `y0` and the constants `c` at the start time `t`.",
        [(name, f"p[{k}]") for k, name in enumerate(inputs)],
        [(name, system.initial[name]) for name in initial_lines],
        "    return "
        + "jnp.array(["
        + ", ".join(system.states)
        + "]), jnp.array(["
        + ", ".join(system.constants)
        + "])\n",
    )

    # rhs(t, y, c) and outputs(t, y, c): states and constants -> computed
    known = set(system.states) | set(system.constants) | {"t"}
    unpack = [(name, f"y[{k}]") for k, name in enumerate(system.states)]
    unpack += [(name, f"c[{k}]") for k, name in enumerate(system.constants)]
    derivative_names = [system.derivatives[s] for s in system.states]

    rhs_lines = order(derivative_names, system.computed, known)
    rhs_fn = _function(
        "rhs(t, y, c)",
        "Return the derivatives of the states `y` at time `t`.",
        _used(unpack, rhs_lines, system, derivative_names),
        [(name, system.computed[name]) for name in rhs_lines],
        _array(derivative_names),
    )
    output_lines = order(output_names, system.computed, known)
    outputs_fn = _function(
        "outputs(t, y, c)",
        "Return the values of `OUTPUTS` at time `t`.",
        _used(unpack, output_lines, system, output_names),
        [(name, system.computed[name]) for name in output_lines],
        _array(output_names),
    )

    species = "".join(
        f"    {info.sid!r}: ({info.compartment!r}, {info.only_substance_units!r}),\n"
        for info in system.species.values()
    )
    values = "".join(f"    {_float(value)},\n" for value in system.inputs.values())
    events = system.events
    event_constants = ""
    if events:
        event_constants = (
            f"EVENT_INITIAL_VALUES = {_bools(e.initial_value for e in events)}\n\n"
            f"EVENT_PERSISTENT = {_bools(e.persistent for e in events)}\n\n"
            f"EVENT_USE_TRIGGER_VALUES = {_bools(e.use_values_from_trigger_time for e in events)}\n\n"
            f"EVENT_WIDTH = {max([len(e.assignments) for e in events] + [1])}\n\n"
        )
    header = (
        f'"""JAX model of `{system.model_id}`'
        + (f" generated from `{source}`" if source else "")
        + f" by sbml2jax {__version__}.\n\nDo not edit, regenerate the module from the SBML model.\n"
        + '"""\n\n'
        + ("import jax\n" if events else "")
        + "import jax.numpy as jnp\n"
        + "from jax.scipy import special  # noqa: F401\n\n"
        + f"MODEL_ID = {system.model_id!r}\n\n"
        + f"INPUTS = {_tuple(inputs) if inputs else '()'}\n\n"
        + f"INPUT_VALUES = (\n{values})\n\n"
        + f"STATES = {_tuple(system.states)}\n\n"
        + f"CONSTANTS = {_tuple(system.constants) if system.constants else '()'}\n\n"
        + f"OUTPUTS = {_tuple(output_ids) if output_ids else '()'}\n\n"
        + f"SPECIES = {{\n{species}}}\n\n"
        + f"EVENTS = {_tuple(e.sid for e in events) if events else '()'}\n\n"
        + event_constants
        + "\n"
    )
    module = header + initial_fn + "\n\n" + rhs_fn + "\n\n" + outputs_fn
    if events:
        module += "\n\n" + _event_functions(system, unpack)
    return module.replace("jnp.array([])", "jnp.zeros(0)")


def _used(
    unpack: list[tuple[str, str]], lines: list[str], system: ModelSystem, results: list[str]
) -> list[tuple[str, str]]:
    """Return the unpacked arguments which the function body uses."""
    used = set(results)
    for name in lines:
        used |= system.computed[name].deps
    return [(name, vector) for name, vector in unpack if name in used]
