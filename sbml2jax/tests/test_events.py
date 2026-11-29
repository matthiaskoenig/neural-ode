"""Events and the other constructs of the conversion, on small models built here.

The models are SBML L3V2 written with libsbml, so the tests need no network:
an event at a time and at a state, delays, priorities, values from the
trigger time, persistence, a rate rule of a stoichiometry, the defaults of
libroadrunner, level 2 models and long sums. Every simulation is compared
with the analytic solution; the derivatives with central differences.
"""

from pathlib import Path

import diffrax
import jax
import jax.numpy as jnp
import libsbml
import numpy as np
import pytest

from sbml2jax.analysis import analyse
from sbml2jax.model import JaxModel, Segment, SolverSettings
from sbml2jax.sbml import read_document

SETTINGS = SolverSettings(rtol=1e-10, atol=1e-12)


def write_model(
    path: Path,
    parameters: dict[str, float | None],
    rate_rules: dict[str, str] | None = None,
    events: list[dict] | None = None,
    assignment_rules: dict[str, str] | None = None,
) -> Path:
    """Write a model of parameters, rate rules, assignment rules and events."""
    doc = libsbml.SBMLDocument(3, 2)
    model = doc.createModel()
    model.setId("events")
    for pid, value in parameters.items():
        parameter = model.createParameter()
        parameter.setId(pid)
        parameter.setConstant(False)
        if value is not None:
            parameter.setValue(value)
    for variable, formula in (rate_rules or {}).items():
        rule = model.createRateRule()
        rule.setVariable(variable)
        rule.setMath(libsbml.parseL3Formula(formula))
    for variable, formula in (assignment_rules or {}).items():
        rule = model.createAssignmentRule()
        rule.setVariable(variable)
        rule.setMath(libsbml.parseL3Formula(formula))
    for k, definition in enumerate(events or []):
        event = model.createEvent()
        event.setId(definition.get("id", f"e{k}"))
        event.setUseValuesFromTriggerTime(definition.get("use_values", True))
        trigger = event.createTrigger()
        trigger.setMath(libsbml.parseL3Formula(definition["trigger"]))
        trigger.setInitialValue(definition.get("initial_value", True))
        trigger.setPersistent(definition.get("persistent", True))
        if "delay" in definition:
            event.createDelay().setMath(libsbml.parseL3Formula(definition["delay"]))
        if "priority" in definition:
            event.createPriority().setMath(libsbml.parseL3Formula(definition["priority"]))
        for variable, formula in definition["assign"].items():
            assignment = event.createEventAssignment()
            assignment.setVariable(variable)
            assignment.setMath(libsbml.parseL3Formula(formula))
    libsbml.writeSBMLToFile(doc, str(path))
    return path


def simulate(model: JaxModel, ts: np.ndarray, name: str, **kwargs: object) -> np.ndarray:
    return np.asarray(model.simulate(ts, settings=SolverSettings(rtol=1e-10, atol=1e-12, **kwargs)))[
        :, model.module.OUTPUTS.index(name)
    ]


@pytest.fixture
def dosing(tmp_path: Path) -> JaxModel:
    """`A` decays with `k`; at `t_dose` the dose `D` is added to it."""
    path = write_model(
        tmp_path / "dosing.xml",
        {"A": 0.0, "k": 0.5, "t_dose": 1.5, "D": 2.0},
        rate_rules={"A": "-k * A"},
        events=[{"trigger": "time >= t_dose", "assign": {"A": "A + D"}}],
    )
    return JaxModel.from_sbml(path)


def dosing_solution(ts: np.ndarray, k: float = 0.5, t_dose: float = 1.5, dose: float = 2.0) -> np.ndarray:
    return np.where(ts >= t_dose, dose * np.exp(-k * (ts - t_dose)), 0.0)


def test_event_at_a_time(dosing: JaxModel) -> None:
    ts = np.linspace(0.0, 5.0, 11)
    np.testing.assert_allclose(simulate(dosing, ts, "A"), dosing_solution(ts), atol=1e-8)


def test_event_at_a_state(tmp_path: Path) -> None:
    """`A` decays from 1; whenever it falls below 0.5 it is reset to 1."""
    path = write_model(
        tmp_path / "reset.xml",
        {"A": 1.0, "k": 1.0},
        rate_rules={"A": "-k * A"},
        events=[{"trigger": "A < 0.5", "assign": {"A": "1"}}],
    )
    model = JaxModel.from_sbml(path)
    period = np.log(2.0)
    ts = np.linspace(0.0, 3.0, 31)
    expected = np.exp(-np.mod(ts, period))
    np.testing.assert_allclose(simulate(model, ts, "A"), expected, atol=1e-7)


def test_delay_and_values_from_the_trigger_time(tmp_path: Path) -> None:
    """At t = 1 an event copies `x` (which grows with rate 1) into `a` after a delay of 1."""
    events = [
        {"id": "trigger_time", "trigger": "time >= 1", "delay": "1", "assign": {"a": "x"}},
        {"id": "execution", "trigger": "time >= 1", "delay": "1", "use_values": False, "assign": {"b": "x"}},
    ]
    path = write_model(tmp_path / "delay.xml", {"x": 0.0, "a": 0.0, "b": 0.0}, {"x": "1"}, events)
    model = JaxModel.from_sbml(path)
    ts = np.asarray([0.0, 1.5, 2.0, 3.0])
    np.testing.assert_allclose(simulate(model, ts, "a"), [0.0, 0.0, 1.0, 1.0], atol=1e-8)
    np.testing.assert_allclose(simulate(model, ts, "b"), [0.0, 0.0, 2.0, 2.0], atol=1e-8)


def test_persistence(tmp_path: Path) -> None:
    """The trigger holds from 1 to 1.5, the delay is 1: only the persistent event executes."""
    trigger = "(time >= 1) && (time < 1.5)"
    events = [
        {"trigger": trigger, "delay": "1", "assign": {"kept": "1"}},
        {"trigger": trigger, "delay": "1", "persistent": False, "assign": {"dropped": "1"}},
    ]
    path = write_model(tmp_path / "persistent.xml", {"kept": 0.0, "dropped": 0.0}, events=events)
    model = JaxModel.from_sbml(path)
    ts = np.linspace(0.0, 3.0, 31)
    assert simulate(model, ts, "kept")[-1] == 1.0
    assert simulate(model, ts, "dropped")[-1] == 0.0


@pytest.mark.parametrize(("first", "expected"), [("double", 3.0), ("increment", 4.0)])
def test_priority(tmp_path: Path, first: str, expected: float) -> None:
    """Two events at t = 1: the one of the higher priority is executed first.

    Their values are evaluated at the execution, so the order shows in the result.
    """
    priorities = {first: "2", ("increment" if first == "double" else "double"): "1"}
    events = [
        {
            "id": name,
            "trigger": "time >= 1",
            "priority": priorities[name],
            "assign": {"x": formula},
            "use_values": False,
        }
        for name, formula in (("double", "2 * x"), ("increment", "x + 1"))
    ]
    path = write_model(tmp_path / "priority.xml", {"x": 1.0}, events=events)
    model = JaxModel.from_sbml(path)
    assert simulate(model, np.asarray([0.0, 2.0]), "x")[-1] == expected


def test_initial_value_false_fires_at_the_start(tmp_path: Path) -> None:
    events = [{"trigger": "time >= 0", "initial_value": False, "assign": {"x": "5"}}]
    path = write_model(tmp_path / "initial.xml", {"x": 1.0}, events=events)
    model = JaxModel.from_sbml(path)
    np.testing.assert_allclose(simulate(model, np.asarray([0.0, 1.0]), "x"), [5.0, 5.0])


def test_events_with_segments(dosing: JaxModel) -> None:
    """A change of a segment and an event in one timecourse."""
    ts = np.linspace(0.0, 5.0, 11)
    ys = dosing.simulate(ts, [Segment(end=1.0), Segment(end=5.0, changes={"A": 1.0})], SETTINGS)
    a = np.asarray(ys[:, dosing.module.OUTPUTS.index("A")])
    expected = np.where(ts >= 1.0, np.exp(-0.5 * (ts - 1.0)), 0.0) + dosing_solution(ts)
    np.testing.assert_allclose(a, expected, atol=1e-8)


def test_jit_and_vmap_with_events(dosing: JaxModel) -> None:
    ts = np.linspace(0.0, 5.0, 11)
    k = dosing.module.INPUTS.index("t_dose")

    def run(t_dose: jax.Array) -> jax.Array:
        return JaxModel(p=dosing.p.at[k].set(t_dose), module=dosing.module).simulate(ts, settings=SETTINGS)

    times = jnp.asarray([1.0, 1.5, 2.25])
    batch = jax.jit(jax.vmap(run))(times)
    a = dosing.module.OUTPUTS.index("A")
    for row, t_dose in zip(batch, times, strict=True):
        np.testing.assert_allclose(row[:, a], dosing_solution(ts, t_dose=float(t_dose)), atol=1e-8)


@pytest.mark.parametrize("adjoint", ["RecursiveCheckpointAdjoint", "ForwardMode"])
def test_gradient_through_the_event_time(dosing: JaxModel, adjoint: str) -> None:
    """The derivative includes the shift of the event time with the inputs.

    No output time is at the event, where the solution jumps.
    """
    ts = np.linspace(0.0, 5.0, 9)
    a = dosing.module.OUTPUTS.index("A")
    settings = SolverSettings(rtol=1e-10, atol=1e-12, adjoint=adjoint)

    def loss(p: jax.Array) -> jax.Array:
        return jnp.sum(JaxModel(p=p, module=dosing.module).simulate(ts, settings=settings)[:, a])

    derivative = jax.grad(loss) if adjoint == "RecursiveCheckpointAdjoint" else jax.jacfwd(loss)
    gradient = np.asarray(derivative(dosing.p))
    for name in ("t_dose", "k", "D"):
        k = dosing.module.INPUTS.index(name)
        h = 1e-5
        up, down = dosing.p.at[k].add(h), dosing.p.at[k].add(-h)
        finite = (loss(up) - loss(down)) / (2 * h)
        assert gradient[k] == pytest.approx(float(finite), rel=1e-4), name


def test_rate_rule_of_a_stoichiometry(tmp_path: Path) -> None:
    """`A -> B` at rate 1 with a stoichiometry `s` of `B` which grows with rate 1."""
    doc = libsbml.SBMLDocument(3, 2)
    model = doc.createModel()
    compartment = model.createCompartment()
    compartment.setId("V")
    compartment.setSize(1.0)
    compartment.setConstant(True)
    for sid, value in (("A", 100.0), ("B", 0.0)):
        species = model.createSpecies()
        species.setId(sid)
        species.setCompartment("V")
        species.setInitialAmount(value)
        species.setHasOnlySubstanceUnits(True)
        species.setBoundaryCondition(False)
        species.setConstant(False)
    reaction = model.createReaction()
    reaction.setId("r")
    reaction.setReversible(False)
    reactant = reaction.createReactant()
    reactant.setSpecies("A")
    reactant.setStoichiometry(1.0)
    reactant.setConstant(True)
    product = reaction.createProduct()
    product.setSpecies("B")
    product.setId("s")
    product.setStoichiometry(1.0)
    product.setConstant(False)
    reaction.createKineticLaw().setMath(libsbml.parseL3Formula("1"))
    rule = model.createRateRule()
    rule.setVariable("s")
    rule.setMath(libsbml.parseL3Formula("1"))
    path = tmp_path / "stoichiometry.xml"
    libsbml.writeSBMLToFile(doc, str(path))
    jax_model = JaxModel.from_sbml(path)
    ts = np.linspace(0.0, 2.0, 5)
    # dB/dt = s(t) = 1 + t, B = t + t^2 / 2
    np.testing.assert_allclose(simulate(jax_model, ts, "B"), ts + ts**2 / 2, atol=1e-8)


def test_defaults_of_libroadrunner(tmp_path: Path) -> None:
    """A compartment without a size has the size 1, a reaction without a kinetic law the rate 0."""
    doc = libsbml.SBMLDocument(3, 2)
    model = doc.createModel()
    compartment = model.createCompartment()
    compartment.setId("V")
    compartment.setConstant(True)
    species = model.createSpecies()
    species.setId("S")
    species.setCompartment("V")
    species.setInitialAmount(2.0)
    species.setHasOnlySubstanceUnits(False)
    species.setBoundaryCondition(False)
    species.setConstant(False)
    reaction = model.createReaction()
    reaction.setId("r")
    reaction.setReversible(False)
    reactant = reaction.createReactant()
    reactant.setSpecies("S")
    reactant.setStoichiometry(1.0)
    reactant.setConstant(True)
    path = tmp_path / "defaults.xml"
    libsbml.writeSBMLToFile(doc, str(path))
    jax_model = JaxModel.from_sbml(path)
    ts = np.asarray([0.0, 1.0])
    np.testing.assert_allclose(simulate(jax_model, ts, "V"), [1.0, 1.0])
    np.testing.assert_allclose(simulate(jax_model, ts, "S"), [2.0, 2.0])
    np.testing.assert_allclose(simulate(jax_model, ts, "r"), [0.0, 0.0])


def test_level_2_is_read_as_level_3(tmp_path: Path) -> None:
    path = write_model(tmp_path / "l3.xml", {"A": 1.0, "k": 1.0}, rate_rules={"A": "-k * A"})
    doc = libsbml.readSBMLFromFile(str(path))
    assert doc.setLevelAndVersion(2, 4, False)
    l2 = tmp_path / "l2.xml"
    libsbml.writeSBMLToFile(doc, str(l2))
    assert read_document(l2).getLevel() == 3
    ts = np.linspace(0.0, 1.0, 3)
    np.testing.assert_allclose(simulate(JaxModel.from_sbml(l2), ts, "A"), np.exp(-ts), atol=1e-8)


def test_long_sum(tmp_path: Path) -> None:
    """A sum of 3000 terms, a chain of binary nodes 3000 levels deep, is converted."""
    n = 3000
    parameters = {f"x{k}": 1.0 for k in range(n)} | {"total": None}
    path = write_model(
        tmp_path / "sum.xml", parameters, assignment_rules={"total": " + ".join(f"x{k}" for k in range(n))}
    )
    model = read_document(path).getModel()
    assert len(analyse(model).computed["total"].deps) == n


def test_trigger_without_a_root_function_is_unsupported(tmp_path: Path) -> None:
    from sbml2jax.jaxmath import UnsupportedError

    events = [{"trigger": "time == 1", "assign": {"x": "2"}}]
    path = write_model(tmp_path / "equal.xml", {"x": 1.0}, events=events)
    with pytest.raises(UnsupportedError, match="continuous root function"):
        analyse(read_document(path).getModel())


def test_chord_in_the_implicit_solver() -> None:
    """Kvaerno5 uses the chord method which ends at an increment below the tolerances."""
    from sbml2jax.model import Chord, _solver

    solver = _solver(SolverSettings())
    assert isinstance(solver, diffrax.Kvaerno5)
    assert isinstance(solver.root_finder, Chord)
    assert isinstance(_solver(SolverSettings(solver="Tsit5")), diffrax.Tsit5)
