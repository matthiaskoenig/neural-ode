"""Translation of libsbml formula trees into JAX source code.

`translate` walks a `libsbml.ASTNode` and returns an `Expr`: the source of a
`jax.numpy` expression and the identifiers it depends on. The formula is never
turned into text and parsed again, ids are resolved by the `resolve` callable
of the caller (which knows local parameters and the naming of the generated
module), `rateOf` by the `rate_of` callable.

Conventions of the generated code: `jnp` is `jax.numpy`, `special` is
`jax.scipy.special`, `t` is the time. Piecewise becomes nested `jnp.where`,
relations and logical operators the element-wise functions of `jnp`, so every
formula traces under `jit`, `grad` and `vmap`.
"""

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import libsbml

#: value of the avogadro csymbol fixed by the SBML L3 specification (CODATA 2006),
#: not the exact SI value 6.02214076e23 of 2019 (test cases 00960, 01323)
AVOGADRO = 6.02214179e23


class UnsupportedError(ValueError):
    """A construct of the SBML model is not supported by the converter."""

    def __init__(self, feature: str, detail: str = "") -> None:
        """Create the error for `feature` with an optional detail."""
        self.feature = feature
        super().__init__(f"unsupported: {feature}" + (f" ({detail})" if detail else ""))


@dataclass(frozen=True)
class Expr:
    """Source code of an expression and the identifiers it uses."""

    code: str
    deps: frozenset[str] = field(default_factory=frozenset)


def number(value: float) -> Expr:
    """Return the source of a float literal (`jnp.inf`, `jnp.nan` for special values)."""
    if math.isnan(value):
        return Expr("jnp.nan")
    if math.isinf(value):
        return Expr("jnp.inf" if value > 0 else "(-jnp.inf)")
    code = repr(float(value))
    return Expr(f"({code})" if value < 0 else code)


def _literal(node: libsbml.ASTNode) -> float | None:
    """Return the value of a number in the formula, None for any other node."""
    t = node.getType()
    if t == libsbml.AST_INTEGER:
        return float(node.getInteger())
    if t in (libsbml.AST_REAL, libsbml.AST_REAL_E, libsbml.AST_RATIONAL):
        return float(node.getReal())
    if t == libsbml.AST_MINUS and node.getNumChildren() == 1:
        value = _literal(node.getChild(0))
        return None if value is None else -value
    return None


def _power(a: Expr, b: Expr, exponent: float | None) -> Expr:
    """Return `a ** b` with finite gradients where a real power is not defined.

    A power with a non-integer exponent is NaN for a negative base. An implicit
    solver can evaluate the right-hand side slightly below zero for a quantity
    which is zero (a concentration before the dose); it rejects that step, but
    the NaN of the rejected step makes every gradient through the solve NaN.
    Such a power is therefore continued with its value at zero for a negative
    base, with a zero derivative; the value at zero itself is the same and the
    derivative there is zero instead of infinite for exponents below one. For
    a positive base nothing changes. Integer exponents are the plain power,
    which is defined for every base.

    Args:
        a: the base.
        b: the exponent.
        exponent: the value of the exponent if it is a number in the formula.
    """
    deps = a.deps | b.deps
    if exponent is not None and exponent == round(exponent):
        return Expr(f"jnp.power({a.code}, {b.code})", deps)
    if exponent is not None:
        valid = f"({a.code} > 0.0)"
        at_zero = "0.0" if exponent > 0 else "jnp.inf"
    else:
        # the exponent is only known in the simulation
        valid = f"(({a.code} > 0.0) | ({b.code} == jnp.round({b.code})))"
        at_zero = f"jnp.power(0.0, {b.code})"
    root = exponent == 0.5
    safe = f"jnp.where({valid}, {a.code}, 1.0)"
    value = f"jnp.sqrt({safe})" if root else f"jnp.power({safe}, {b.code})"
    return Expr(f"jnp.where({valid}, {value}, {at_zero})", deps)


_UNARY: dict[int, str] = {
    libsbml.AST_FUNCTION_ABS: "jnp.abs",
    libsbml.AST_FUNCTION_EXP: "jnp.exp",
    libsbml.AST_FUNCTION_LN: "jnp.log",
    libsbml.AST_FUNCTION_FLOOR: "jnp.floor",
    libsbml.AST_FUNCTION_CEILING: "jnp.ceil",
    libsbml.AST_FUNCTION_SIN: "jnp.sin",
    libsbml.AST_FUNCTION_COS: "jnp.cos",
    libsbml.AST_FUNCTION_TAN: "jnp.tan",
    libsbml.AST_FUNCTION_SINH: "jnp.sinh",
    libsbml.AST_FUNCTION_COSH: "jnp.cosh",
    libsbml.AST_FUNCTION_TANH: "jnp.tanh",
    libsbml.AST_FUNCTION_ARCSIN: "jnp.arcsin",
    libsbml.AST_FUNCTION_ARCCOS: "jnp.arccos",
    libsbml.AST_FUNCTION_ARCTAN: "jnp.arctan",
    libsbml.AST_FUNCTION_ARCSINH: "jnp.arcsinh",
    libsbml.AST_FUNCTION_ARCCOSH: "jnp.arccosh",
    libsbml.AST_FUNCTION_ARCTANH: "jnp.arctanh",
}

#: reciprocal functions: f(x) = 1 / g(x)
_RECIPROCAL: dict[int, str] = {
    libsbml.AST_FUNCTION_SEC: "jnp.cos",
    libsbml.AST_FUNCTION_CSC: "jnp.sin",
    libsbml.AST_FUNCTION_COT: "jnp.tan",
    libsbml.AST_FUNCTION_SECH: "jnp.cosh",
    libsbml.AST_FUNCTION_CSCH: "jnp.sinh",
    libsbml.AST_FUNCTION_COTH: "jnp.tanh",
}

#: inverse reciprocal functions: f(x) = g(1 / x)
_INVERSE_RECIPROCAL: dict[int, str] = {
    libsbml.AST_FUNCTION_ARCSEC: "jnp.arccos",
    libsbml.AST_FUNCTION_ARCCSC: "jnp.arcsin",
    libsbml.AST_FUNCTION_ARCCOT: "jnp.arctan",
    libsbml.AST_FUNCTION_ARCSECH: "jnp.arccosh",
    libsbml.AST_FUNCTION_ARCCSCH: "jnp.arcsinh",
    libsbml.AST_FUNCTION_ARCCOTH: "jnp.arctanh",
}

_RELATIONAL: dict[int, str] = {
    libsbml.AST_RELATIONAL_EQ: "==",
    libsbml.AST_RELATIONAL_NEQ: "!=",
    libsbml.AST_RELATIONAL_LT: "<",
    libsbml.AST_RELATIONAL_LEQ: "<=",
    libsbml.AST_RELATIONAL_GT: ">",
    libsbml.AST_RELATIONAL_GEQ: ">=",
}

_LOGICAL: dict[int, str] = {
    libsbml.AST_LOGICAL_AND: "jnp.logical_and",
    libsbml.AST_LOGICAL_OR: "jnp.logical_or",
    libsbml.AST_LOGICAL_XOR: "jnp.logical_xor",
}


def _fold(function: str, args: list[Expr], empty: Expr) -> Expr:
    """Fold `args` with the binary `function` from the left."""
    if not args:
        return empty
    result = args[0]
    for arg in args[1:]:
        result = Expr(f"{function}({result.code}, {arg.code})", result.deps | arg.deps)
    return result


def _join(args: list[Expr], operator: str, empty: str) -> Expr:
    """Join `args` with an infix `operator`."""
    if not args:
        return Expr(empty)
    deps = frozenset().union(*(a.deps for a in args))
    if len(args) == 1:
        return args[0]
    return Expr("(" + f" {operator} ".join(a.code for a in args) + ")", deps)


#: operators whose binary chains are read as one flat list of operands
_ASSOCIATIVE = frozenset(
    {libsbml.AST_PLUS, libsbml.AST_TIMES, libsbml.AST_LOGICAL_AND, libsbml.AST_LOGICAL_OR}
)


def _operands(node: libsbml.ASTNode) -> list[libsbml.ASTNode]:
    """Return the operands of `node`, a chain of the same associative operator flattened.

    libsbml reads the sum `a + b + c + ...` of a formula string as a chain of
    binary nodes, so a sum of 1000 terms is 1000 levels deep. The chain is
    walked with a stack instead of recursion, so its length is not limited
    by the recursion depth of Python.
    """
    t = node.getType()
    children = [node.getChild(k) for k in range(node.getNumChildren())]
    if t not in _ASSOCIATIVE:
        return children
    operands: list[libsbml.ASTNode] = []
    stack = list(reversed(children))
    while stack:
        child = stack.pop()
        if child.getType() == t:
            stack.extend(reversed([child.getChild(k) for k in range(child.getNumChildren())]))
        else:
            operands.append(child)
    return operands


def translate(
    node: libsbml.ASTNode,
    resolve: Callable[[str], str],
    rate_of: Callable[[str], Expr] | None = None,
) -> Expr:
    """Translate the formula `node` into a JAX expression.

    Args:
        node: the libsbml formula.
        resolve: maps an SBML id (or local parameter id) to the identifier of
            the generated code.
        rate_of: returns the expression of `rateOf(id)`; None if rateOf is not
            available in the context (initial values).

    Returns:
        The expression and the identifiers it uses.

    Raises:
        UnsupportedError: delay, lambda, unexpanded function calls, rateOf in
            a context without derivatives, or math nested deeper than the
            recursion limit of Python (a chain of one associative operator
            is flat and has no such limit).
    """
    try:
        return _translate(node, resolve, rate_of)
    except RecursionError as err:
        raise UnsupportedError("math nested too deeply", libsbml.formulaToL3String(node)[:80]) from err


def _translate(
    node: libsbml.ASTNode,
    resolve: Callable[[str], str],
    rate_of: Callable[[str], Expr] | None,
) -> Expr:
    """Translate `node`, see `translate`."""

    def tr(n: libsbml.ASTNode) -> Expr:
        return _translate(n, resolve, rate_of)

    t = node.getType()
    children = _operands(node)

    # numbers and constants
    if t == libsbml.AST_INTEGER:
        return number(float(node.getInteger()))
    if t in (libsbml.AST_REAL, libsbml.AST_REAL_E, libsbml.AST_RATIONAL):
        return number(node.getValue())
    if t == libsbml.AST_CONSTANT_PI:
        return Expr("jnp.pi")
    if t == libsbml.AST_CONSTANT_E:
        return Expr("jnp.e")
    if t == libsbml.AST_CONSTANT_TRUE:
        return Expr("True")
    if t == libsbml.AST_CONSTANT_FALSE:
        return Expr("False")
    if t == libsbml.AST_NAME_AVOGADRO:
        return number(AVOGADRO)
    if t == libsbml.AST_NAME_TIME:
        return Expr("t", frozenset({"t"}))
    if t == libsbml.AST_NAME:
        name = resolve(node.getName())
        return Expr(name, frozenset({name}))

    # arithmetic
    if t == libsbml.AST_PLUS:
        return _join([tr(c) for c in children], "+", "0.0")
    if t == libsbml.AST_TIMES:
        return _join([tr(c) for c in children], "*", "1.0")
    if t == libsbml.AST_MINUS:
        args = [tr(c) for c in children]
        if len(args) == 1:
            return Expr(f"(-{args[0].code})", args[0].deps)
        return Expr(f"({args[0].code} - {args[1].code})", args[0].deps | args[1].deps)
    if t == libsbml.AST_DIVIDE:
        a, b = (tr(c) for c in children)
        return Expr(f"({a.code} / {b.code})", a.deps | b.deps)
    if t in (libsbml.AST_POWER, libsbml.AST_FUNCTION_POWER):
        a, b = (tr(c) for c in children)
        return _power(a, b, _literal(children[1]))
    if t == libsbml.AST_FUNCTION_ROOT:
        if len(children) == 1:
            return _power(tr(children[0]), Expr("0.5"), 0.5)
        n, a = (tr(c) for c in children)
        degree = _literal(children[0])
        exponent = 1.0 / degree if degree else None
        return _power(a, Expr(f"(1.0 / {n.code})", n.deps), exponent)
    if t == libsbml.AST_FUNCTION_LOG:
        if len(children) == 1:
            a = tr(children[0])
            return Expr(f"jnp.log10({a.code})", a.deps)
        b, a = (tr(c) for c in children)
        return Expr(f"(jnp.log({a.code}) / jnp.log({b.code}))", a.deps | b.deps)
    if t == libsbml.AST_FUNCTION_FACTORIAL:
        a = tr(children[0])
        return Expr(f"jnp.exp(special.gammaln({a.code} + 1.0))", a.deps)
    if t in _UNARY:
        a = tr(children[0])
        return Expr(f"{_UNARY[t]}({a.code})", a.deps)
    if t in _RECIPROCAL:
        a = tr(children[0])
        return Expr(f"(1.0 / {_RECIPROCAL[t]}({a.code}))", a.deps)
    if t in _INVERSE_RECIPROCAL:
        a = tr(children[0])
        return Expr(f"{_INVERSE_RECIPROCAL[t]}(1.0 / {a.code})", a.deps)
    if t == libsbml.AST_FUNCTION_MIN:
        return _fold("jnp.minimum", [tr(c) for c in children], Expr("jnp.nan"))
    if t == libsbml.AST_FUNCTION_MAX:
        return _fold("jnp.maximum", [tr(c) for c in children], Expr("jnp.nan"))
    if t == libsbml.AST_FUNCTION_REM:
        a, b = (tr(c) for c in children)
        return Expr(f"jnp.fmod({a.code}, {b.code})", a.deps | b.deps)
    if t == libsbml.AST_FUNCTION_QUOTIENT:
        a, b = (tr(c) for c in children)
        return Expr(f"jnp.trunc({a.code} / {b.code})", a.deps | b.deps)

    # relations, chained for more than two arguments (a < b < c)
    if t in _RELATIONAL:
        args = [tr(c) for c in children]
        pairs = [
            Expr(f"({a.code} {_RELATIONAL[t]} {b.code})", a.deps | b.deps)
            for a, b in itertools.pairwise(args)
        ]
        return _fold("jnp.logical_and", pairs, Expr("True"))

    # logic
    if t in _LOGICAL:
        empty = Expr("False") if t != libsbml.AST_LOGICAL_AND else Expr("True")
        return _fold(_LOGICAL[t], [tr(c) for c in children], empty)
    if t == libsbml.AST_LOGICAL_NOT:
        a = tr(children[0])
        return Expr(f"jnp.logical_not({a.code})", a.deps)
    if t == libsbml.AST_LOGICAL_IMPLIES:
        a, b = (tr(c) for c in children)
        return Expr(f"jnp.logical_or(jnp.logical_not({a.code}), {b.code})", a.deps | b.deps)

    # piecewise(value1, condition1, value2, condition2, ..., otherwise)
    if t == libsbml.AST_FUNCTION_PIECEWISE:
        args = [tr(c) for c in children]
        result = args[-1] if len(args) % 2 == 1 else Expr("jnp.nan")
        pieces = args[: len(args) - len(args) % 2]
        for k in range(len(pieces) - 2, -1, -2):
            value, condition = pieces[k], pieces[k + 1]
            result = Expr(
                f"jnp.where({condition.code}, {value.code}, {result.code})",
                value.deps | condition.deps | result.deps,
            )
        return result

    if t == libsbml.AST_FUNCTION_RATE_OF:
        if rate_of is None:
            raise UnsupportedError("rateOf", "in an initial value")
        return rate_of(children[0].getName())
    if t == libsbml.AST_FUNCTION_DELAY:
        raise UnsupportedError("delay")
    if t == libsbml.AST_LAMBDA:
        raise UnsupportedError("lambda")
    if t == libsbml.AST_FUNCTION:
        raise UnsupportedError("function call", node.getName())
    raise UnsupportedError("formula node", f"{node.getName() or t}")


#: relations which hold where the left operand minus the right one is positive,
#: and those where it is negative
_GREATER = frozenset({libsbml.AST_RELATIONAL_GT, libsbml.AST_RELATIONAL_GEQ})
_LESS = frozenset({libsbml.AST_RELATIONAL_LT, libsbml.AST_RELATIONAL_LEQ})


def _negated(expr: Expr) -> Expr:
    return Expr(f"(-{expr.code})", expr.deps)


def trigger_root(
    node: libsbml.ASTNode,
    resolve: Callable[[str], str],
    rate_of: Callable[[str], Expr] | None = None,
) -> Expr:
    """Return the root function of an event trigger: positive where it holds.

    An integrator finds the time at which a trigger changes as a root of a
    continuous function whose sign is the truth value of the trigger:

    - `a > b`, `a >= b` is `a - b`; `a < b`, `a <= b` is `b - a`; a relation of
      more than two operands, `a < b < c`, is the minimum of its pairs;
    - `x && y` is the minimum, `x || y` the maximum of the root functions of
      the operands, `!x` is the negated root function of `x`;
    - `xor(x, y)` is `max(min(x, -y), min(-x, y))`, `implies(x, y)` is
      `max(-x, y)`;
    - `true` is 1, `false` is -1, a number is true unless it is 0.

    Strict and non-strict relations have the same root function; at the root
    itself the trigger (`translate`) decides.

    Args:
        node: the math of the trigger.
        resolve: see `translate`.
        rate_of: see `translate`.

    Returns:
        The root function.

    Raises:
        UnsupportedError: a trigger without a continuous root function: an
            equality or inequality, which holds at a single point, or a boolean
            which is neither a relation, a logical operator nor a constant
            (a boolean variable, a `piecewise`).
    """
    t = node.getType()
    children = _operands(node)

    if t in _GREATER or t in _LESS:
        if len(children) < 2:
            raise UnsupportedError("event trigger", "a relation of a single operand")
        roots = []
        for left, right in itertools.pairwise(children):
            larger, smaller = (left, right) if t in _GREATER else (right, left)
            a, b = translate(larger, resolve, rate_of), translate(smaller, resolve, rate_of)
            roots.append(Expr(f"({a.code} - {b.code})", a.deps | b.deps))
        return _fold("jnp.minimum", roots, number(1.0))
    value = _literal(node)
    if value is not None:
        return number(-1.0 if value == 0 else 1.0)
    if t == libsbml.AST_CONSTANT_TRUE:
        return number(1.0)
    if t == libsbml.AST_CONSTANT_FALSE:
        return number(-1.0)
    if t == libsbml.AST_LOGICAL_AND:
        return _fold("jnp.minimum", [trigger_root(c, resolve, rate_of) for c in children], number(1.0))
    if t == libsbml.AST_LOGICAL_OR:
        return _fold("jnp.maximum", [trigger_root(c, resolve, rate_of) for c in children], number(-1.0))
    if t == libsbml.AST_LOGICAL_NOT and len(children) == 1:
        return _negated(trigger_root(children[0], resolve, rate_of))
    if t == libsbml.AST_LOGICAL_XOR:
        roots = [trigger_root(c, resolve, rate_of) for c in children]
        if not roots:
            return number(-1.0)
        root = roots[0]
        for other in roots[1:]:
            only_first = _fold("jnp.minimum", [root, _negated(other)], number(1.0))
            only_other = _fold("jnp.minimum", [_negated(root), other], number(1.0))
            root = _fold("jnp.maximum", [only_first, only_other], number(-1.0))
        return root
    if t == libsbml.AST_LOGICAL_IMPLIES and len(children) == 2:
        x, y = (trigger_root(c, resolve, rate_of) for c in children)
        return _fold("jnp.maximum", [_negated(x), y], number(-1.0))
    raise UnsupportedError(
        "event trigger without a continuous root function", libsbml.formulaToL3String(node)
    )
