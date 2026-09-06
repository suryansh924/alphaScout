"""Expression AST: typed nodes, evaluation against a panel, serialise/parse.

A hypothesis is a TEMPLATE, not a fixed expression: `ts_delta(close, w)` with
`w` a free `Param` is one hypothesis with a param_space, and sweeping `w` over
{3,5,10,20,60} produces five CONFIGS of it, not five hypotheses. That
distinction is the whole project (see Project_Spec_AlphaScout.md, Phase 1 of
BUILD_AlphaScout.md) -- Param exists specifically to keep it structural rather
than by convention.

Four node types:
  Field(name)   -- a panel matrix, e.g. "close", "returns"
  Const(value)  -- a fixed literal baked into the template (not swept)
  Param(name)   -- a placeholder resolved from a config dict at evaluate() time
  Op(name, args)-- a call into ops.REGISTRY; args are nodes, Params, or Consts

`Op` args may also be bare Python numbers, treated as an inline Const --
convenient when writing templates by hand.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from alphascout.grammar.ops import REGISTRY

Number = (int, float)


@dataclass(frozen=True)
class Field:
    name: str


@dataclass(frozen=True)
class Const:
    value: float


@dataclass(frozen=True)
class Param:
    name: str


@dataclass(frozen=True)
class Op:
    name: str
    args: tuple

    def __post_init__(self):
        if self.name not in REGISTRY:
            raise ValueError(f"unknown operator {self.name!r}")
        object.__setattr__(self, "args", tuple(
            a if isinstance(a, (Field, Const, Param, Op)) else Const(a)
            for a in self.args
        ))


ASTNode = Field | Const | Param | Op


def free_params(node: ASTNode) -> set[str]:
    """Every Param name reachable from this node -- what a param_space must cover."""
    if isinstance(node, Param):
        return {node.name}
    if isinstance(node, Op):
        return set().union(*(free_params(a) for a in node.args)) if node.args else set()
    return set()


def evaluate(node: ASTNode, panel: dict[str, pd.DataFrame],
             params: dict[str, float] | None = None):
    """Evaluate a node against a panel of (date x security) matrices.

    `params` resolves every Param in the tree; a Param used in an Op that
    expects a DataFrame (e.g. as the first arg of `ts_mean`) is the caller's
    error, not something this function guards against -- ops.REGISTRY raises
    naturally on a type mismatch.
    """
    params = params or {}
    if isinstance(node, Field):
        if node.name not in panel:
            raise KeyError(f"field {node.name!r} not in panel; have {sorted(panel)}")
        return panel[node.name]
    if isinstance(node, Const):
        return node.value
    if isinstance(node, Param):
        if node.name not in params:
            raise KeyError(f"param {node.name!r} not supplied; need {free_params(node)}")
        return params[node.name]
    if isinstance(node, Op):
        args = [evaluate(a, panel, params) for a in node.args]
        return REGISTRY[node.name](*args)
    raise TypeError(f"not an ASTNode: {node!r}")


# ---------------------------------------------------------------- serialise
def serialize(node: ASTNode) -> str:
    if isinstance(node, Field):
        return f"field({node.name})"
    if isinstance(node, Const):
        v = node.value
        return f"const({int(v) if float(v).is_integer() else v})"
    if isinstance(node, Param):
        return f"param({node.name})"
    if isinstance(node, Op):
        return f"{node.name}({', '.join(serialize(a) for a in node.args)})"
    raise TypeError(f"not an ASTNode: {node!r}")


_TOKEN = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|[(),]|-?\d+\.?\d*")


def parse(s: str) -> ASTNode:
    """Inverse of `serialize`. A small recursive-descent parser -- the grammar
    is fully parenthesised and unambiguous, so no operator precedence is needed.
    """
    tokens = _TOKEN.findall(s)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def advance():
        nonlocal pos
        t = tokens[pos]
        pos += 1
        return t

    def parse_node() -> ASTNode:
        nonlocal pos
        name = advance()
        if peek() != "(":
            raise ValueError(f"expected '(' after {name!r} in {s!r}")
        advance()  # "("
        if name == "field":
            arg = advance()
            node = Field(arg)
        elif name == "const":
            arg = advance()
            node = Const(float(arg))
        elif name == "param":
            arg = advance()
            node = Param(arg)
        else:
            args = []
            if peek() != ")":
                args.append(parse_node())
                while peek() == ",":
                    advance()
                    args.append(parse_node())
            node = Op(name, tuple(args))
        if peek() != ")":
            raise ValueError(f"expected ')' closing {name!r} in {s!r}")
        advance()  # ")"
        return node

    node = parse_node()
    if pos != len(tokens):
        raise ValueError(f"trailing tokens after parsing {s!r}: {tokens[pos:]}")
    return node
