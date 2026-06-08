from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .ir import (
    ArrayAssign,
    ArrayDecl,
    ArrayRead,
    Assign,
    AssignMode,
    BinOp,
    Block,
    Compare,
    Expr,
    FloatConst,
    If,
    IfFromLog,
    IntConst,
    PutChar,
    PutsString,
    PrintInt,
    Program,
    PushBranch,
    PushLoopCount,
    Require,
    RestoreArrayValue,
    RestoreValue,
    SaveArrayValue,
    SaveValue,
    TernaryOp,
    UnaryOp,
    Var,
    VariableDecl,
    ScalarType,
    While,
    WhileFromLog,
)
from .transform import build_forward_program, build_reverse_program

if TYPE_CHECKING:
    from .history_analysis import HistoryShape


RUNTIME_HEADER = Path(__file__).with_name("runtime").joinpath("rcc_runtime.h")

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def emit_c_header(program: Program, *, history_mode: str = "dynamic") -> str:
    """Emit a C header declaring the state struct and forward/reverse functions.

    history_mode:
      "dynamic" – use the malloc-based RCCHistory (default, always safe)
      "static"  – use a program-specific fixed-size history struct (loop-free only)
      "auto"    – use static when the program is loop-free, dynamic otherwise
    """
    use_static, shape = _resolve_history_mode(program, history_mode)
    forward = build_forward_program(program)
    state_struct_name = _state_struct_name(program.name)
    hist_type_name = _hist_type_name(program.name) if use_static else "RCCHistory"

    lines = [
        f"#ifndef {_header_guard(program.name)}",
        f"#define {_header_guard(program.name)}",
        "",
        "#include <stdint.h>" if use_static else '#include "rcc_runtime.h"',
        "",
    ]
    if use_static:
        assert shape is not None
        lines.append(_emit_static_hist_struct(hist_type_name, shape))
        lines.append("")
    lines.append(_emit_state_struct(state_struct_name, forward.variable_decls))
    lines.append("")
    lines.append(
        _emit_function_signature("void", f"{program.name}_init_state", [f"{state_struct_name} *st"]) + ";"
    )
    if use_static:
        assert shape is not None
        lines.append(
            _emit_function_signature("void", f"{program.name}_init_hist", [f"{hist_type_name} *hist"]) + ";"
        )
    lines.append(
        _emit_function_signature(
            "void",
            f"{program.name}_forward",
            [f"{state_struct_name} *st", f"{hist_type_name} *hist"],
        )
        + ";"
    )
    lines.append(
        _emit_function_signature(
            "void",
            f"{program.name}_reverse",
            [f"{state_struct_name} *st", f"{hist_type_name} *hist"],
        )
        + ";"
    )
    lines.append("")
    lines.append(f"#endif /* {_header_guard(program.name)} */")
    return "\n".join(lines)


def emit_c_source(program: Program, *, header_name: str = "generated.h", history_mode: str = "dynamic") -> str:
    """Emit a C source file that #includes the header."""
    use_static, shape = _resolve_history_mode(program, history_mode)
    forward = build_forward_program(program)
    reverse = build_reverse_program(program)
    state_struct_name = _state_struct_name(program.name)
    hist_type_name = _hist_type_name(program.name) if use_static else "RCCHistory"

    includes = ['#include "generated.h"' if header_name == "generated.h" else f'#include "{header_name}"']
    if _contains_require(forward.body) or _contains_require(reverse.body):
        includes.insert(0, "#include <stdlib.h>")
    if _contains_stdio(forward.body) or _contains_stdio(reverse.body):
        includes.insert(0, "#include <stdio.h>")

    parts = ["\n".join(includes), ""]
    parts.append(_emit_init_function(program.name, state_struct_name, forward.initial_state))
    if use_static:
        assert shape is not None
        parts.append(_emit_init_hist_function(program.name, hist_type_name, shape))
    parts.append(_emit_function(forward, state_struct_name, static_mode=use_static, hist_type_name=hist_type_name))
    parts.append(_emit_function(reverse, state_struct_name, static_mode=use_static, hist_type_name=hist_type_name))
    return "\n\n".join(parts)


def emit_c_bundle(program: Program, *, history_mode: str = "dynamic") -> str:
    """Emit a self-contained C bundle (no separate header needed)."""
    use_static, shape = _resolve_history_mode(program, history_mode)
    forward = build_forward_program(program)
    reverse = build_reverse_program(program)
    state_struct_name = _state_struct_name(program.name)
    hist_type_name = _hist_type_name(program.name) if use_static else "RCCHistory"

    includes: list[str] = []
    if use_static:
        includes.append("#include <stdint.h>")
    else:
        includes.append('#include "rcc_runtime.h"')
    if _contains_stdio(forward.body) or _contains_stdio(reverse.body):
        includes.insert(0, "#include <stdio.h>")

    parts = ["\n".join(includes), ""]
    if use_static:
        assert shape is not None
        parts.append(_emit_static_hist_struct(hist_type_name, shape))
    parts.append(_emit_state_struct(state_struct_name, forward.variable_decls))
    parts.append(_emit_init_function(program.name, state_struct_name, forward.initial_state))
    if use_static:
        assert shape is not None
        parts.append(_emit_init_hist_function(program.name, hist_type_name, shape))
    parts.append(_emit_function(forward, state_struct_name, static_mode=use_static, hist_type_name=hist_type_name))
    parts.append(_emit_function(reverse, state_struct_name, static_mode=use_static, hist_type_name=hist_type_name))
    return "\n\n".join(parts)


def runtime_header_path() -> Path:
    return RUNTIME_HEADER


# ---------------------------------------------------------------------------
# History mode resolution
# ---------------------------------------------------------------------------


def _resolve_history_mode(program: Program, history_mode: str) -> tuple[bool, HistoryShape | None]:
    """Return (use_static, shape_or_None) for the given history_mode string."""
    if history_mode == "dynamic":
        return False, None
    if history_mode in ("static", "auto"):
        from .history_analysis import analyze_history_shape
        shape = analyze_history_shape(program)
        if history_mode == "static" and not shape.is_static:
            raise ValueError(
                f"history_mode='static' requested but program '{program.name}' contains loops; "
                "use history_mode='auto' or 'dynamic' instead"
            )
        return shape.is_static, shape
    raise ValueError(f"unknown history_mode: {history_mode!r}; expected 'dynamic', 'static', or 'auto'")


# ---------------------------------------------------------------------------
# Name helpers
# ---------------------------------------------------------------------------


def _state_struct_name(program_name: str) -> str:
    return f"{program_name.capitalize()}State"


def _hist_type_name(program_name: str) -> str:
    return f"{program_name.capitalize()}Hist"


def _header_guard(program_name: str) -> str:
    return f"RCC_GENERATED_{program_name.upper()}_H"


# ---------------------------------------------------------------------------
# Static history struct helpers
# ---------------------------------------------------------------------------


def _emit_static_hist_struct(name: str, shape: HistoryShape) -> str:
    n_value = max(1, shape.value_count)
    n_words = shape.branch_words
    lines = [
        f"/* static history: {shape.value_count} value slot(s), "
        f"{shape.branch_count} branch bit(s) packed in {n_words} word(s) */",
        f"typedef struct {name} {{",
        f"    double   value_buf[{n_value}];",
        f"    int      value_idx;",
        f"    uint32_t branch_buf[{n_words}];",
        f"    int      branch_idx;",
        f"}} {name};",
    ]
    return "\n".join(lines)


def _emit_init_hist_function(program_name: str, hist_type_name: str, shape: HistoryShape) -> str:
    n_words = shape.branch_words
    lines = [
        _emit_function_signature("void", f"{program_name}_init_hist", [f"{hist_type_name} *hist"]),
        "{",
        "    hist->value_idx = 0;",
        "    hist->branch_idx = 0;",
    ]
    for i in range(n_words):
        lines.append(f"    hist->branch_buf[{i}] = 0;")
    lines.append("}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# State struct and function emission
# ---------------------------------------------------------------------------


def _emit_state_struct(name: str, variable_decls: tuple[VariableDecl, ...]) -> str:
    lines = [f"typedef struct {name} {{"]
    for decl in variable_decls:
        lines.append(f"    {_emit_scalar_type(decl.scalar_type)} {decl.name};")
    lines.append(f"}} {name};")
    return "\n".join(lines)


def _emit_scalar_type(scalar_type: ScalarType) -> str:
    if scalar_type is ScalarType.INT:
        return "int"
    if scalar_type is ScalarType.UNSIGNED_INT:
        return "unsigned int"
    if scalar_type is ScalarType.UNSIGNED_CHAR:
        return "unsigned char"
    if scalar_type is ScalarType.UNSIGNED_SHORT:
        return "unsigned short"
    if scalar_type is ScalarType.UNSIGNED_LONG:
        return "unsigned long"
    if scalar_type is ScalarType.FLOAT:
        return "float"
    if scalar_type is ScalarType.DOUBLE:
        return "double"
    if scalar_type is ScalarType.CHAR:
        return "char"
    if scalar_type is ScalarType.SHORT:
        return "short"
    if scalar_type is ScalarType.LONG:
        return "long"
    raise AssertionError(f"unexpected scalar type: {scalar_type}")


def _emit_function(
    program: Program,
    state_struct_name: str,
    *,
    static_mode: bool = False,
    hist_type_name: str = "RCCHistory",
) -> str:
    lines = [
        _emit_function_signature("void", program.name, [f"{state_struct_name} *st", f"{hist_type_name} *hist"]),
        "{",
    ]
    lines.extend(_emit_block(program.body, 1, static_mode=static_mode))
    lines.append("}")
    return "\n".join(lines)


def _emit_init_function(program_name: str, state_struct_name: str, initial_state: dict[str, int]) -> str:
    lines = [_emit_function_signature("void", f"{program_name}_init_state", [f"{state_struct_name} *st"]), "{"]
    for name, value in initial_state.items():
        lines.append(f"    st->{name} = {value};")
    lines.append("}")
    return "\n".join(lines)


def _emit_block(block: Block, indent: int, *, static_mode: bool = False) -> list[str]:
    lines: list[str] = []
    for stmt in block.statements:
        lines.extend(_emit_stmt(stmt, indent, static_mode=static_mode))
    return lines


def _contains_stdio(block: Block) -> bool:
    for stmt in block.statements:
        if isinstance(stmt, Block):
            if _contains_stdio(stmt):
                return True
            continue
        if isinstance(stmt, PrintInt) or isinstance(stmt, PutChar) or isinstance(stmt, PutsString):
            return True
        if isinstance(stmt, If) or isinstance(stmt, IfFromLog):
            if _contains_stdio(stmt.then_block) or _contains_stdio(stmt.else_block):
                return True
            continue
        if isinstance(stmt, While) or isinstance(stmt, WhileFromLog):
            if _contains_stdio(stmt.body):
                return True
    return False


def _contains_require(block: Block) -> bool:
    for stmt in block.statements:
        if isinstance(stmt, Block):
            if _contains_require(stmt):
                return True
            continue
        if isinstance(stmt, Require):
            return True
        if isinstance(stmt, If) or isinstance(stmt, IfFromLog):
            if _contains_require(stmt.then_block) or _contains_require(stmt.else_block):
                return True
            continue
        if isinstance(stmt, While) or isinstance(stmt, WhileFromLog):
            if _contains_require(stmt.body):
                return True
    return False


def _emit_stmt(stmt, indent: int, *, static_mode: bool = False) -> list[str]:
    pad = "    " * indent
    if isinstance(stmt, Block):
        lines = [f"{pad}{{"]
        lines.extend(_emit_block(stmt, indent + 1, static_mode=static_mode))
        lines.append(f"{pad}}}")
        return lines
    if isinstance(stmt, Assign):
        return [_emit_assignment_stmt(f"st->{stmt.target}", stmt.value,
                                      stmt.mode, pad)]
    if isinstance(stmt, ArrayDecl):
        return [f"{pad}{_emit_scalar_type(stmt.scalar_type)} {stmt.name}[{_emit_expr(stmt.size)}];"]
    if isinstance(stmt, ArrayAssign):
        return [_emit_assignment_stmt(
            f"{stmt.array_name}[{_emit_expr(stmt.index)}]",
            stmt.value,
            stmt.mode,
            pad,
        )]
    if isinstance(stmt, SaveValue):
        return [_emit_value_push(f"st->{stmt.target}", pad, static_mode)]
    if isinstance(stmt, SaveArrayValue):
        return [_emit_value_push(
            f"{stmt.array_name}[{_emit_expr(stmt.index)}]",
            pad,
            static_mode,
        )]
    if isinstance(stmt, PrintInt):
        return [f'{pad}printf("%d\\n", {_emit_expr(stmt.value)});']
    if isinstance(stmt, PutChar):
        return [f"{pad}putchar({_emit_expr(stmt.value)});"]
    if isinstance(stmt, PutsString):
        return [f"{pad}puts({stmt.value});"]
    if isinstance(stmt, Require):
        return [
            f"{pad}if (!{_emit_expr(stmt.condition)}) {{",
            f'{pad}    /* {stmt.message} */',
            f"{pad}    abort();",
            f"{pad}}}",
        ]
    if isinstance(stmt, RestoreValue):
        return [_emit_value_pop(f"st->{stmt.target}", pad, static_mode)]
    if isinstance(stmt, RestoreArrayValue):
        return [_emit_value_pop(
            f"{stmt.array_name}[{_emit_expr(stmt.index)}]",
            pad,
            static_mode,
        )]
    if isinstance(stmt, PushBranch):
        if static_mode:
            if stmt.taken:
                return [
                    f"{pad}hist->branch_buf[hist->branch_idx >> 5] |= (uint32_t)1 << (hist->branch_idx & 31);",
                    f"{pad}hist->branch_idx++;",
                ]
            else:
                return [
                    f"{pad}hist->branch_buf[hist->branch_idx >> 5] &= ~((uint32_t)1 << (hist->branch_idx & 31));",
                    f"{pad}hist->branch_idx++;",
                ]
        return [f"{pad}rcc_push_branch(hist, {1 if stmt.taken else 0});"]
    if isinstance(stmt, PushLoopCount):
        assert not static_mode, "PushLoopCount should not appear in static-mode programs"
        return [f"{pad}rcc_push_loop(hist, {_emit_expr(stmt.count_expr)});"]
    if isinstance(stmt, If):
        lines = [f"{pad}if ({_emit_expr(stmt.condition)}) {{"]
        lines.extend(_emit_block(stmt.then_block, indent + 1, static_mode=static_mode))
        lines.append(f"{pad}}} else {{")
        lines.extend(_emit_block(stmt.else_block, indent + 1, static_mode=static_mode))
        lines.append(f"{pad}}}")
        return lines
    if isinstance(stmt, IfFromLog):
        if static_mode:
            lines = [
                f"{pad}hist->branch_idx--;",
                f"{pad}if ((hist->branch_buf[hist->branch_idx >> 5] >> (hist->branch_idx & 31)) & 1) {{",
            ]
            lines.extend(_emit_block(stmt.then_block, indent + 1, static_mode=True))
            lines.append(f"{pad}}} else {{")
            lines.extend(_emit_block(stmt.else_block, indent + 1, static_mode=True))
            lines.append(f"{pad}}}")
            return lines
        lines = [f"{pad}if (rcc_pop_branch(hist)) {{"]
        lines.extend(_emit_block(stmt.then_block, indent + 1))
        lines.append(f"{pad}}} else {{")
        lines.extend(_emit_block(stmt.else_block, indent + 1))
        lines.append(f"{pad}}}")
        return lines
    if isinstance(stmt, While):
        lines = [f"{pad}while ({_emit_expr(stmt.condition)}) {{"]
        lines.extend(_emit_block(stmt.body, indent + 1, static_mode=static_mode))
        lines.append(f"{pad}}}")
        return lines
    if isinstance(stmt, WhileFromLog):
        assert not static_mode, "WhileFromLog should not appear in static-mode programs"
        lines = [f"{pad}st->{stmt.counter_name} = rcc_pop_loop(hist);"]
        lines.append(f"{pad}while (st->{stmt.counter_name} > 0) {{")
        lines.extend(_emit_block(stmt.body, indent + 1))
        lines.append(f"{pad}    st->{stmt.counter_name} -= 1;")
        lines.append(f"{pad}}}")
        return lines
    raise AssertionError(f"unexpected statement type: {type(stmt).__name__}")


def _emit_expr(expr: Expr) -> str:
    if isinstance(expr, Var):
        return f"st->{expr.name}"
    if isinstance(expr, ArrayRead):
        return f"{expr.array_name}[{_emit_expr(expr.index)}]"
    if isinstance(expr, IntConst):
        return str(expr.value)
    if isinstance(expr, FloatConst):
        return repr(expr.value)
    if isinstance(expr, UnaryOp):
        return f"({expr.op}{_emit_expr(expr.operand)})"
    if isinstance(expr, TernaryOp):
        return f"({_emit_expr(expr.condition)} ? {_emit_expr(expr.then_expr)} : {_emit_expr(expr.else_expr)})"
    if isinstance(expr, Compare):
        return f"({_emit_expr(expr.left)} {expr.op} {_emit_expr(expr.right)})"
    if isinstance(expr, BinOp):
        return f"({_emit_expr(expr.left)} {expr.op} {_emit_expr(expr.right)})"
    raise AssertionError(f"unexpected expression type: {type(expr).__name__}")


def _emit_assignment_stmt(target: str, value: Expr, mode: AssignMode, pad: str) -> str:
    return f"{pad}{target} {_emit_assign_op(mode)} {_emit_expr(value)};"


def _emit_assign_op(mode: AssignMode) -> str:
    if mode is AssignMode.SET:
        return "="
    if mode is AssignMode.UPDATE_ADD:
        return "+="
    if mode is AssignMode.UPDATE_SUB:
        return "-="
    if mode is AssignMode.UPDATE_XOR:
        return "^="
    raise AssertionError(f"unexpected assignment mode: {mode}")


def _emit_value_push(source: str, pad: str, static_mode: bool) -> str:
    if static_mode:
        return f"{pad}hist->value_buf[hist->value_idx++] = (double){source};"
    return f"{pad}rcc_push_value(hist, {source});"


def _emit_value_pop(target: str, pad: str, static_mode: bool) -> str:
    if static_mode:
        return f"{pad}{target} = hist->value_buf[--hist->value_idx];"
    return f"{pad}{target} = rcc_pop_value(hist);"


def _emit_function_signature(return_type: str, name: str, parameters: list[str]) -> str:
    return f"{return_type} {name}({', '.join(parameters)})"
