"""Parts plans: build simple designs from a JSON list of parts instead of model-written code.

Small models are far more reliable at filling in a structured plan than at writing OpenSCAD
geometry (a torus needs rotate_extrude; they tend to fake it with cylinders). So for anything
that can be made from SHEP's shape library and the basic solids, the model writes:

    {"buildable": true, "name": "torus",
     "variables": {"R": 30, "r": 5},
     "parts": [{"op": "add", "shape": "torus", "params": {"R": "R", "r": "r"}}]}

and compile_plan() turns it into OpenSCAD deterministically. Parts are applied in order: "add"
joins a part on, "subtract" cuts it out of everything added before it.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from .cad import library

# Built-in solids the plan may use, with their parameters. "fn" becomes $fn.
BUILTINS: Dict[str, Tuple[str, ...]] = {
    "cube": ("size", "center"),
    "cylinder": ("h", "d", "d1", "d2", "r", "r1", "r2", "center", "fn"),
    "sphere": ("d", "r", "fn"),
}
BUILTIN_DOCS = """- cube(size = [x, y, z], center = false): box; corner at the origin unless center = true
- cylinder(h, d, d1, d2, center = false, fn): solid cylinder or cone, standing on z = 0, centred in X/Y
- sphere(d, fn): ball centred on the origin"""

_EXPR = re.compile(r"^[A-Za-z0-9_+\-*/(). ]+$")
_IDENT = re.compile(r"[A-Za-z_]\w*")
_FUNCS = {"sqrt", "sin", "cos", "tan", "abs", "min", "max", "PI", "true", "false"}


class PlanError(ValueError):
    pass


def _params_of(shape: str) -> Tuple[str, ...]:
    if shape in BUILTINS:
        return BUILTINS[shape]
    mod = library().get(shape)
    if not mod:
        return ()
    inside = mod.signature.split("(", 1)[1].rsplit(")", 1)[0]
    return tuple(p.split("=")[0].strip() for p in inside.split(",") if p.strip())


def shapes_available() -> List[str]:
    return list(BUILTINS) + list(library())


def _value(v: Any, variables: Dict[str, Any], where: str) -> str:
    """A plan value as OpenSCAD source: numbers, booleans, strings (text or an expression of
    variables), and lists of those."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(round(float(v), 4)).rstrip("0").rstrip(".") if isinstance(v, float) else str(v)
    if isinstance(v, list):
        return "[" + ", ".join(_value(x, variables, where) for x in v) + "]"
    if isinstance(v, str):
        s = v.strip()
        if _EXPR.match(s) and any(c.isalpha() for c in s):
            unknown = [w for w in _IDENT.findall(s) if w not in variables and w not in _FUNCS]
            if not unknown:
                return s
            if any(op in s for op in "+-*/()"):
                raise PlanError(f"{where}: unknown variable(s) {', '.join(unknown)} in {s!r}")
        if _EXPR.match(s) and not any(c.isalpha() for c in s):
            return s  # a plain numeric expression like "60/2"
        return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'   # text
    raise PlanError(f"{where}: can't use value {v!r}")


def _part_code(part: Dict[str, Any], variables: Dict[str, Any], i: int) -> Tuple[str, List[str]]:
    warnings: List[str] = []
    shape = str(part.get("shape", "")).strip()
    allowed = _params_of(shape)
    if not allowed:
        raise PlanError(f"part {i + 1}: unknown shape {shape!r}. Shapes: {', '.join(shapes_available())}")
    args = []
    for key, value in (part.get("params") or {}).items():
        if key not in allowed:
            warnings.append(f"part {i + 1} ({shape}): ignored unknown parameter {key!r}")
            continue
        name = "$fn" if key == "fn" and shape in BUILTINS else key
        args.append(f"{name} = {_value(value, variables, f'part {i + 1} {shape}.{key}')}")
    call = f"{shape}({', '.join(args)});"
    for key, kind in (("rotate", "rotate"), ("at", "translate")):  # rotate first, then move into place
        vec = part.get(key)
        if vec in (None, [], [0, 0, 0]):
            continue
        if not isinstance(vec, list) or len(vec) != 3:
            raise PlanError(f"part {i + 1}: {key} must be [x, y, z]")
        call = f"{kind}({_value(vec, variables, f'part {i + 1} {key}')}) {call}"
    return call, warnings


def compile_plan(plan: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Plan -> (OpenSCAD source, warnings). Raises PlanError if it can't be built."""
    parts = plan.get("parts") or []
    if not isinstance(parts, list) or not parts:
        raise PlanError("the plan has no parts")
    variables: Dict[str, Any] = {}
    for k, v in (plan.get("variables") or {}).items():
        if not re.match(r"^[A-Za-z_]\w*$", str(k)):
            raise PlanError(f"bad variable name {k!r}")
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            raise PlanError(f"variable {k} must be a number, not {v!r}")
        variables[str(k)] = v
    warnings: List[str] = []
    expr = ""
    for i, part in enumerate(parts):
        if not isinstance(part, dict):
            raise PlanError(f"part {i + 1} isn't an object")
        code, w = _part_code(part, variables, i)
        warnings += w
        op = str(part.get("op", "add")).lower()
        if not expr:
            if op == "subtract":
                raise PlanError("the first part must be added, not subtracted")
            expr = code
        elif op == "subtract":
            expr = f"difference() {{\n{_indent(expr)}\n    {code}\n}}"
        else:
            expr = f"union() {{\n{_indent(expr)}\n    {code}\n}}"
    name = re.sub(r"[^\w -]", "", str(plan.get("name") or "design")).strip() or "design"
    lines = [f"// {name}: built by SHEP from a parts plan",
             f"// parts: " + ", ".join(f"{p.get('op', 'add')} {p.get('shape')}" for p in parts), ""]
    if variables:
        lines.append("// key dimensions (mm)")
        lines += [f"{k} = {_value(v, variables, k)};" for k, v in variables.items()]
        lines.append("")
    lines.append(expr)
    return "\n".join(lines) + "\n", warnings


def _indent(text: str) -> str:
    return "\n".join("    " + line for line in text.splitlines())


PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "buildable": {"type": "boolean"},
        "name": {"type": "string"},
        "variables": {"type": "object"},
        "parts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["add", "subtract"]},
                    "shape": {"type": "string"},
                    "params": {"type": "object"},
                    "at": {"type": "array", "items": {"type": "number"}},
                    "rotate": {"type": "array", "items": {"type": "number"}},
                },
                "required": ["op", "shape", "params"],
            },
        },
        "summary": {"type": "string"},
    },
    "required": ["buildable", "parts"],
}
