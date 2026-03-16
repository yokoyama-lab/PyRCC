from __future__ import annotations

from .ir import (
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
    RestoreValue,
    SaveValue,
    TernaryOp,
    UnaryOp,
    Var,
    VariableDecl,
    While,
    WhileFromLog,
)


def format_program(program: Program) -> str:
    lines = [f"program {program.name}({', '.join(_format_decl(decl) for decl in program.variable_decls)})", "{"]
    lines.extend(_format_block(program.body, 1))
    lines.append("}")
    return "\n".join(lines)


def _format_block(block: Block, indent: int) -> list[str]:
    lines: list[str] = []
    for stmt in block.statements:
        lines.extend(_format_stmt(stmt, indent))
    return lines


def _format_stmt(stmt, indent: int) -> list[str]:
    pad = "  " * indent
    if isinstance(stmt, Block):
        lines = [f"{pad}block {{"]
        lines.extend(_format_block(stmt, indent + 1))
        lines.append(f"{pad}}}")
        return lines
    if isinstance(stmt, Assign):
        return [f"{pad}{stmt.target} { _assign_op(stmt.mode) } {_format_expr(stmt.value)}"]
    if isinstance(stmt, PrintInt):
        return [f"{pad}print_int {_format_expr(stmt.value)}"]
    if isinstance(stmt, PutChar):
        return [f"{pad}putchar {_format_expr(stmt.value)}"]
    if isinstance(stmt, PutsString):
        return [f"{pad}puts {stmt.value}"]
    if isinstance(stmt, SaveValue):
        return [f"{pad}save_value {stmt.target}"]
    if isinstance(stmt, RestoreValue):
        return [f"{pad}restore_value {stmt.target}"]
    if isinstance(stmt, PushBranch):
        return [f"{pad}push_branch {1 if stmt.taken else 0}"]
    if isinstance(stmt, PushLoopCount):
        return [f"{pad}push_loop_count {_format_expr(stmt.count_expr)}"]
    if isinstance(stmt, If):
        lines = [f"{pad}if {_format_expr(stmt.condition)} {{"]
        lines.extend(_format_block(stmt.then_block, indent + 1))
        lines.append(f"{pad}}} else {{")
        lines.extend(_format_block(stmt.else_block, indent + 1))
        lines.append(f"{pad}}}")
        return lines
    if isinstance(stmt, IfFromLog):
        lines = [f"{pad}if_from_log {{"]
        lines.extend(_format_block(stmt.then_block, indent + 1))
        lines.append(f"{pad}}} else {{")
        lines.extend(_format_block(stmt.else_block, indent + 1))
        lines.append(f"{pad}}}")
        return lines
    if isinstance(stmt, While):
        lines = [f"{pad}while {_format_expr(stmt.condition)} {{"]
        lines.extend(_format_block(stmt.body, indent + 1))
        lines.append(f"{pad}}}")
        return lines
    if isinstance(stmt, WhileFromLog):
        lines = [f"{pad}while_from_log {stmt.counter_name} {{"]
        lines.extend(_format_block(stmt.body, indent + 1))
        lines.append(f"{pad}}}")
        return lines
    raise AssertionError(f"unexpected statement type: {type(stmt).__name__}")


def _assign_op(mode: AssignMode) -> str:
    if mode is AssignMode.SET:
        return ":="
    if mode is AssignMode.UPDATE_ADD:
        return "+="
    if mode is AssignMode.UPDATE_SUB:
        return "-="
    if mode is AssignMode.UPDATE_XOR:
        return "^="
    raise AssertionError(f"unexpected assignment mode: {mode}")


def _format_decl(decl: VariableDecl) -> str:
    suffix = ""
    if decl.initial_value is not None:
        suffix = f"={decl.initial_value}"
    if decl.name == decl.source_name:
        return f"{decl.name}:{decl.role.value}{suffix}"
    return f"{decl.name}:{decl.role.value}<{decl.source_name}>{suffix}"


def _format_expr(expr: Expr) -> str:
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, IntConst):
        return str(expr.value)
    if isinstance(expr, FloatConst):
        return repr(expr.value)
    if isinstance(expr, UnaryOp):
        return f"({expr.op}{_format_expr(expr.operand)})"
    if isinstance(expr, TernaryOp):
        return f"({_format_expr(expr.condition)} ? {_format_expr(expr.then_expr)} : {_format_expr(expr.else_expr)})"
    if isinstance(expr, Compare):
        return f"({_format_expr(expr.left)} {expr.op} {_format_expr(expr.right)})"
    if isinstance(expr, BinOp):
        return f"({_format_expr(expr.left)} {expr.op} {_format_expr(expr.right)})"
    raise AssertionError(f"unexpected expression type: {type(expr).__name__}")
