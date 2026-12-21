# MITNC-1.0 License (see repository root LICENSE)
"""Instrumented ISO 32000-1 (§7.10.5) PDF FunctionType 4 PostScript Calculator VM.

Validates that a Type-4 PostScript program:
  1. Uses ONLY operators from ISO 32000-1 Table 42.
  2. Never underflows or overflows the operand stack (measuring exact high-water mark).
  3. Leaves exact expected output count (3 values: R, G, B) on the stack.
  4. Evaluates numerically identically to compliant PDF renderers (sin/cos in degrees).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Sequence, Tuple, Union


# Complete set of ISO 32000-1 Table 42 PostScript Calculator operators.
ALLOWED_OPERATORS = frozenset({
    # Arithmetic
    "abs", "add", "atan", "ceiling", "cos", "cvi", "cvr", "div", "exp",
    "floor", "idiv", "ln", "log", "mod", "mul", "neg", "round", "sin",
    "sqrt", "sub", "truncate",
    # Relational, boolean, bitwise
    "and", "bitshift", "eq", "false", "ge", "gt", "le", "lt", "ne",
    "not", "or", "true", "xor",
    # Conditional
    "if", "ifelse",
    # Stack
    "copy", "dup", "exch", "index", "pop", "roll",
})


@dataclass
class VMStats:
    token_count: int
    max_stack_depth: int
    ops_executed: int
    invalid_operators: List[str]


def tokenize_type4(source: str) -> List[str]:
    """Tokenize a PostScript Type-4 stream into flat tokens including `{` and `}`."""
    tokens: List[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch.isspace():
            i += 1
        elif ch == "%":
            # PostScript comment to end of line
            while i < n and source[i] not in "\r\n":
                i += 1
        elif ch in "{}":
            tokens.append(ch)
            i += 1
        else:
            j = i
            while j < n and (not source[j].isspace()) and source[j] not in "{}%":
                j += 1
            tokens.append(source[i:j])
            i = j
    return tokens


def parse_type4(source: str) -> Tuple[List[Any], int, List[str]]:
    """Parse Type-4 tokens into nested procedure lists and validate all operators.

    Returns: (ast_body, flat_token_count, invalid_operators).
    """
    tokens = tokenize_type4(source)
    if not tokens or tokens[0] != "{" or tokens[-1] != "}":
        raise ValueError("FunctionType 4 program must be enclosed in '{' ... '}'")

    invalid: List[str] = []
    stack: List[List[Any]] = []
    cur: List[Any] = []
    # Strip outer braces
    for tok in tokens[1:-1]:
        if tok == "{":
            stack.append(cur)
            cur = []
        elif tok == "}":
            if not stack:
                raise ValueError("Unbalanced '}' in FunctionType 4 program")
            proc = cur
            cur = stack.pop()
            cur.append(proc)
        else:
            # ISO 32000-1 §7.3.3 forbids scientific notation (e/E) in PDF numeric objects and Type-4 streams.
            if ("e" in tok or "E" in tok) and tok not in ALLOWED_OPERATORS:
                invalid.append(tok)
                cur.append(tok)
                continue
            try:
                if "." in tok:
                    val: Union[int, float, str] = float(tok)
                else:
                    val = int(tok)
                cur.append(val)
            except ValueError:
                if tok not in ALLOWED_OPERATORS:
                    invalid.append(tok)
                cur.append(tok)
    if stack:
        raise ValueError("Unbalanced '{' in FunctionType 4 program")
    return cur, len(tokens), invalid


class Type4VM:
    """Exact instrumented evaluator for ISO 32000-1 FunctionType 4 programs."""

    def __init__(self, source: str, domain: Sequence[float] = (-1.0, 1.0, -1.0, 1.0),
                 output_range: Sequence[float] = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0)):
        self.source = source
        self.domain = list(domain)
        self.output_range = list(output_range)
        self.ast, self.token_count, self.invalid_operators = parse_type4(source)
        self.max_stack_depth = 0
        self.ops_executed = 0

    def _exec_block(self, block: List[Any], st: List[Any]) -> None:
        max_d = self.max_stack_depth
        ops = self.ops_executed
        for item in block:
            if isinstance(item, list):
                st.append(item)
                if len(st) > max_d:
                    max_d = len(st)
                continue
            if not isinstance(item, str):
                st.append(float(item))
                if len(st) > max_d:
                    max_d = len(st)
                ops += 1
                continue

            ops += 1
            op = item
            if op == "add":
                b = st.pop(); st[-1] = st[-1] + b
            elif op == "sub":
                b = st.pop(); st[-1] = st[-1] - b
            elif op == "mul":
                b = st.pop(); st[-1] = st[-1] * b
            elif op == "div":
                b = st.pop(); st[-1] = st[-1] / b
            elif op == "neg":
                st[-1] = -st[-1]
            elif op == "abs":
                st[-1] = abs(st[-1])
            elif op == "sin":
                st[-1] = math.sin(math.radians(st[-1]))
            elif op == "cos":
                st[-1] = math.cos(math.radians(st[-1]))
            elif op == "sqrt":
                st[-1] = math.sqrt(max(0.0, st[-1]))
            elif op == "exp":
                e = st.pop(); base = st.pop(); st.append(math.pow(base, e))
            elif op == "ln":
                st[-1] = math.log(st[-1])
            elif op == "log":
                st[-1] = math.log10(st[-1])
            elif op == "atan":
                den = st.pop(); num = st.pop()
                ang = math.degrees(math.atan2(num, den))
                if ang < 0.0:
                    ang += 360.0
                st.append(ang)
            elif op == "ceiling":
                st[-1] = float(math.ceil(st[-1]))
            elif op == "floor":
                st[-1] = float(math.floor(st[-1]))
            elif op == "round":
                st[-1] = float(math.floor(st[-1] + 0.5))
            elif op == "truncate":
                st[-1] = float(math.trunc(st[-1]))
            elif op == "cvi":
                st[-1] = float(int(math.trunc(st[-1])))
            elif op == "cvr":
                st[-1] = float(st[-1])
            elif op == "idiv":
                b = int(st.pop()); a = int(st.pop()); st.append(float(int(a / b)))
            elif op == "mod":
                b = int(st.pop()); a = int(st.pop()); st.append(float(a - int(a / b) * b))
            elif op == "dup":
                st.append(st[-1])
                if len(st) > max_d:
                    max_d = len(st)
            elif op == "exch":
                st[-1], st[-2] = st[-2], st[-1]
            elif op == "pop":
                st.pop()
            elif op == "index":
                idx = int(st.pop())
                if idx < 0 or idx >= len(st):
                    raise IndexError(f"index {idx} out of range for stack depth {len(st)}")
                st.append(st[-1 - idx])
                if len(st) > max_d:
                    max_d = len(st)
            elif op == "copy":
                n = int(st.pop())
                if n < 0 or n > len(st):
                    raise IndexError(f"copy {n} out of range for stack depth {len(st)}")
                if n > 0:
                    st.extend(st[-n:])
                    if len(st) > max_d:
                        max_d = len(st)
            elif op == "roll":
                j = int(st.pop())
                n = int(st.pop())
                if n < 0 or n > len(st):
                    raise IndexError(f"roll {n} {j} out of range for stack depth {len(st)}")
                if n > 1:
                    j %= n
                    if j != 0:
                        seg = st[-n:]
                        # PostScript roll: positive j moves top j elements down to bottom of n-slice
                        st[-n:] = seg[-j:] + seg[:-j]
            elif op == "true":
                st.append(True)
                if len(st) > max_d:
                    max_d = len(st)
            elif op == "false":
                st.append(False)
                if len(st) > max_d:
                    max_d = len(st)
            elif op == "eq":
                b = st.pop(); st[-1] = (st[-1] == b)
            elif op == "ne":
                b = st.pop(); st[-1] = (st[-1] != b)
            elif op == "lt":
                b = st.pop(); st[-1] = (st[-1] < b)
            elif op == "le":
                b = st.pop(); st[-1] = (st[-1] <= b)
            elif op == "gt":
                b = st.pop(); st[-1] = (st[-1] > b)
            elif op == "ge":
                b = st.pop(); st[-1] = (st[-1] >= b)
            elif op == "and":
                b = st.pop(); a = st.pop()
                st.append((a and b) if isinstance(a, bool) else float(int(a) & int(b)))
            elif op == "or":
                b = st.pop(); a = st.pop()
                st.append((a or b) if isinstance(a, bool) else float(int(a) | int(b)))
            elif op == "xor":
                b = st.pop(); a = st.pop()
                st.append((a != b) if isinstance(a, bool) else float(int(a) ^ int(b)))
            elif op == "not":
                a = st.pop()
                st.append((not a) if isinstance(a, bool) else float(~int(a)))
            elif op == "bitshift":
                shift = int(st.pop()); val = int(st.pop())
                st.append(float((val << shift) if shift >= 0 else (val >> (-shift))))
            elif op == "if":
                proc = st.pop()
                cond = st.pop()
                if not isinstance(proc, list):
                    raise TypeError("'if' expects a procedure on top of stack")
                if cond:
                    self.max_stack_depth = max_d
                    self.ops_executed = ops
                    self._exec_block(proc, st)
                    max_d = self.max_stack_depth
                    ops = self.ops_executed
            elif op == "ifelse":
                proc_false = st.pop()
                proc_true = st.pop()
                cond = st.pop()
                if not (isinstance(proc_true, list) and isinstance(proc_false, list)):
                    raise TypeError("'ifelse' expects two procedures on top of stack")
                self.max_stack_depth = max_d
                self.ops_executed = ops
                self._exec_block(proc_true if cond else proc_false, st)
                max_d = self.max_stack_depth
                ops = self.ops_executed
            else:
                raise ValueError(f"Unsupported ISO 32000-1 Table 42 operator: {op!r}")

        self.max_stack_depth = max_d
        self.ops_executed = ops

    def eval_point(self, x: float, y: float) -> Tuple[float, float, float]:
        """Evaluate at domain point (x, y) with ISO 32000 domain/range clamping."""
        x = min(max(float(x), self.domain[0]), self.domain[1])
        y = min(max(float(y), self.domain[2]), self.domain[3])
        st: List[Any] = [x, y]
        if len(st) > self.max_stack_depth:
            self.max_stack_depth = len(st)
        self._exec_block(self.ast, st)
        expected = len(self.output_range) // 2
        if len(st) != expected:
            raise RuntimeError(f"Stack arity mismatch: expected {expected} outputs, got {len(st)}")
        out = []
        for i in range(expected):
            lo = self.output_range[2 * i]
            hi = self.output_range[2 * i + 1]
            out.append(min(max(float(st[i]), lo), hi))
        return (out[0], out[1], out[2])

    def probe_grid(self, n: int = 9) -> VMStats:
        """Evaluate across an n x n grid spanning the domain to measure worst-case stack depth."""
        self.max_stack_depth = 0
        self.ops_executed = 0
        xmin, xmax, ymin, ymax = self.domain
        for iy in range(n):
            y = ymin + (ymax - ymin) * (iy + 0.5) / n
            for ix in range(n):
                x = xmin + (xmax - xmin) * (ix + 0.5) / n
                self.eval_point(x, y)
        return VMStats(
            token_count=self.token_count,
            max_stack_depth=self.max_stack_depth,
            ops_executed=self.ops_executed // (n * n),
            invalid_operators=list(self.invalid_operators),
        )
