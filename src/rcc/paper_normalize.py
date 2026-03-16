from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pycparser import c_ast, c_parser

from .errors import ParseError, RCCError, UnsupportedSyntaxError, ValidationError
from .frontend import parse_program
from .ir import Assign, AssignMode, BinOp, Block, Compare, Expr, If, IntConst, Program, UnaryOp, Var, VariableDecl, VariableRole, While


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Normalize supported C into the paper-aligned RCC source subset.")
    parser.add_argument("input", type=Path, help="input C file")
    parser.add_argument("-o", "--output", type=Path, help="output normalized C file, defaults to stdout")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        source = args.input.read_text(encoding="utf-8")
        normalized = normalize_source(source)
        if args.output is None:
            sys.stdout.write(normalized)
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(normalized, encoding="ascii")
        return 0
    except (OSError, RCCError, ValueError) as exc:
        parser.exit(2, f"rcc: error: {exc}\n")


def normalize_source(source: str) -> str:
    file_ast = _parse_file_ast(source)
    _validate_normalizer_input_ast(file_ast)
    program = parse_program(source)
    return format_normalized_c(program)


def format_normalized_c(program: Program) -> str:
    _validate_program_shape(program)

    global_decls = [decl for decl in program.user_variable_decls if decl.role is VariableRole.GLOBAL]
    local_decls = [decl for decl in program.user_variable_decls if decl.role is not VariableRole.GLOBAL]

    lines: list[str] = []
    for decl in global_decls:
        lines.append(_format_global_decl(decl))

    if global_decls:
        lines.append("")

    lines.append(f"void {program.name}(void)")
    lines.append("{")
    for decl in local_decls:
        lines.append(f"    int {decl.name};")
    if local_decls and program.body.statements:
        lines.append("")
    lines.extend(_format_block(program.body, 1))
    lines.append("}")
    return "\n".join(lines) + "\n"


def _validate_program_shape(program: Program) -> None:
    for decl in program.variable_decls:
        if decl.scalar_type.value != "int":
            raise ValidationError("paper normalizer currently only supports int declarations")
        if decl.role in {VariableRole.TEMP_EXPR, VariableRole.TEMP_LOOP_COUNTER}:
            raise ValidationError("paper normalizer currently only supports paper-core user variables")


def _format_global_decl(decl: VariableDecl) -> str:
    if decl.initial_value is None:
        return f"int {decl.name};"
    return f"int {decl.name} = {int(decl.initial_value)};"


def _format_block(block: Block, indent: int) -> list[str]:
    lines: list[str] = []
    for stmt in block.statements:
        lines.extend(_format_stmt(stmt, indent))
    return lines


def _format_stmt(stmt, indent: int) -> list[str]:
    pad = "    " * indent
    if isinstance(stmt, Block):
        lines = [f"{pad}{{"]
        lines.extend(_format_block(stmt, indent + 1))
        lines.append(f"{pad}}}")
        return lines
    if isinstance(stmt, Assign):
        return [f"{pad}{stmt.target} = {_format_assignment_value(stmt)};"]
    if isinstance(stmt, If):
        lines = [f"{pad}if ({_format_expr(stmt.condition)}) {{"]
        lines.extend(_format_block(stmt.then_block, indent + 1))
        if stmt.else_block.statements:
            lines.append(f"{pad}}} else {{")
            lines.extend(_format_block(stmt.else_block, indent + 1))
        lines.append(f"{pad}}}")
        return lines
    if isinstance(stmt, While):
        lines = [f"{pad}while ({_format_expr(stmt.condition)}) {{"]
        lines.extend(_format_block(stmt.body, indent + 1))
        lines.append(f"{pad}}}")
        return lines
    raise ValidationError(f"paper normalizer does not support statement node {type(stmt).__name__}")


def _format_assignment_value(stmt: Assign) -> str:
    if stmt.mode is AssignMode.SET:
        return _format_expr(stmt.value)
    if stmt.mode is AssignMode.UPDATE_ADD:
        return f"({stmt.target} + {_format_expr(stmt.value)})"
    if stmt.mode is AssignMode.UPDATE_SUB:
        return f"({stmt.target} - {_format_expr(stmt.value)})"
    raise ValidationError(f"paper normalizer does not support assignment mode {stmt.mode.value}")


def _format_expr(expr: Expr) -> str:
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, IntConst):
        return str(expr.value)
    if isinstance(expr, UnaryOp):
        return f"({expr.op}{_format_expr(expr.operand)})"
    if isinstance(expr, Compare):
        return f"({_format_expr(expr.left)} {expr.op} {_format_expr(expr.right)})"
    if isinstance(expr, BinOp):
        return f"({_format_expr(expr.left)} {expr.op} {_format_expr(expr.right)})"
    raise ValidationError(f"paper normalizer does not support expression node {type(expr).__name__}")


def _parse_file_ast(source: str) -> c_ast.FileAST:
    parser = c_parser.CParser()
    try:
        return parser.parse(source)
    except Exception as exc:
        raise ParseError(str(exc)) from exc


def _validate_normalizer_input_ast(file_ast: c_ast.FileAST) -> None:
    func_defs = [ext for ext in file_ast.ext if isinstance(ext, c_ast.FuncDef)]
    if len(func_defs) != 1:
        raise ValidationError("paper normalizer requires exactly one function definition")

    for ext in file_ast.ext:
        if isinstance(ext, c_ast.Decl):
            if isinstance(ext.type, c_ast.FuncDecl):
                raise UnsupportedSyntaxError("paper normalizer does not support function declarations")
            _validate_global_decl(ext)
            continue
        if isinstance(ext, c_ast.FuncDef):
            _validate_function(ext)
            continue
        raise UnsupportedSyntaxError(f"paper normalizer does not support top-level {type(ext).__name__}")


def _validate_global_decl(node: c_ast.Decl) -> None:
    if not _is_plain_int_decl(node):
        raise UnsupportedSyntaxError("paper normalizer only supports int global variable declarations")
    if node.init is not None:
        _validate_expr_node(node.init)


def _validate_function(node: c_ast.FuncDef) -> None:
    if node.decl.name != "step":
        raise UnsupportedSyntaxError("paper normalizer only supports a single void step(void) entry function")
    if not isinstance(node.decl.type, c_ast.FuncDecl):
        raise ValidationError("function declaration is malformed")
    func_decl = node.decl.type
    if _has_non_void_params(func_decl):
        raise UnsupportedSyntaxError("paper normalizer does not support function parameters")
    if not isinstance(func_decl.type, c_ast.TypeDecl) or not isinstance(func_decl.type.type, c_ast.IdentifierType):
        raise UnsupportedSyntaxError("paper normalizer only supports a single void step(void) entry function")
    if func_decl.type.type.names != ["void"]:
        raise UnsupportedSyntaxError("paper normalizer only supports a single void step(void) entry function")
    if not isinstance(node.body, c_ast.Compound):
        raise ValidationError("function body must be a compound statement")
    _validate_stmt(node.body)


def _validate_stmt(node: c_ast.Node) -> None:
    if isinstance(node, c_ast.Compound):
        for item in node.block_items or []:
            if isinstance(item, c_ast.Decl):
                if not _is_plain_int_decl(item):
                    raise UnsupportedSyntaxError("paper normalizer only supports int local variable declarations")
                if item.init is not None:
                    _validate_expr_node(item.init)
                continue
            _validate_stmt(item)
        return
    if isinstance(node, c_ast.Assignment):
        if node.op != "=":
            raise UnsupportedSyntaxError("paper normalizer only supports '=' assignments")
        if not isinstance(node.lvalue, c_ast.ID):
            raise UnsupportedSyntaxError("paper normalizer only supports simple variable assignment targets")
        _validate_expr_node(node.rvalue)
        return
    if isinstance(node, c_ast.If):
        _validate_condition_node(node.cond)
        _validate_stmt(node.iftrue)
        if node.iffalse is not None:
            _validate_stmt(node.iffalse)
        return
    if isinstance(node, c_ast.While):
        _validate_condition_node(node.cond)
        _validate_stmt(node.stmt)
        return
    if isinstance(node, c_ast.For):
        if node.init is not None:
            _validate_for_clause_assignment(node.init, context="initializer")
        if node.cond is not None:
            _validate_condition_node(node.cond)
        if node.next is not None:
            _validate_for_clause_assignment(node.next, context="update")
        _validate_stmt(node.stmt)
        return
    if isinstance(node, c_ast.DoWhile):
        _validate_stmt(node.stmt)
        _validate_condition_node(node.cond)
        return
    if isinstance(node, c_ast.Break):
        raise UnsupportedSyntaxError("paper normalizer does not support break statements")
    if isinstance(node, c_ast.Continue):
        raise UnsupportedSyntaxError("paper normalizer does not support continue statements")
    if isinstance(node, c_ast.EmptyStatement):
        raise UnsupportedSyntaxError("paper normalizer does not support empty statements")
    raise UnsupportedSyntaxError(f"paper normalizer does not support {type(node).__name__}")


def _validate_for_clause_assignment(node: c_ast.Node, *, context: str) -> None:
    if isinstance(node, c_ast.ExprList):
        raise UnsupportedSyntaxError(f"paper normalizer does not support comma expressions in for {context}")
    if isinstance(node, c_ast.DeclList):
        if context != "initializer":
            raise UnsupportedSyntaxError(f"paper normalizer only supports assignments in for {context}")
        if len(node.decls) != 1:
            raise UnsupportedSyntaxError("paper normalizer only supports a single int declaration in for initializer")
        decl = node.decls[0]
        if not _is_plain_int_decl(decl):
            raise UnsupportedSyntaxError("paper normalizer only supports int declarations in for initializer")
        if decl.init is not None:
            _validate_expr_node(decl.init)
        return
    if not isinstance(node, c_ast.Assignment):
        raise UnsupportedSyntaxError(f"paper normalizer only supports simple assignments in for {context}")
    if node.op != "=":
        raise UnsupportedSyntaxError(f"paper normalizer only supports '=' assignments in for {context}")
    if not isinstance(node.lvalue, c_ast.ID):
        raise UnsupportedSyntaxError(f"paper normalizer only supports simple variable targets in for {context}")
    _validate_expr_node(node.rvalue)


def _validate_condition_node(node: c_ast.Node) -> None:
    if isinstance(node, c_ast.BinaryOp) and node.op in {"==", "!=", "<", "<=", ">", ">="}:
        _validate_expr_node(node.left)
        _validate_expr_node(node.right)
        return
    _validate_expr_node(node)


def _validate_expr_node(node: c_ast.Node) -> None:
    if isinstance(node, c_ast.ID):
        return
    if isinstance(node, c_ast.Constant):
        if node.type != "int":
            raise UnsupportedSyntaxError("paper normalizer only supports int constants")
        return
    if isinstance(node, c_ast.BinaryOp):
        if node.op not in {"+", "-", "*", "==", "!=", "<", "<=", ">", ">="}:
            raise UnsupportedSyntaxError(f"paper normalizer does not support binary operator {node.op!r}")
        _validate_expr_node(node.left)
        _validate_expr_node(node.right)
        return
    if isinstance(node, c_ast.UnaryOp):
        if node.op not in {"+", "-"}:
            raise UnsupportedSyntaxError(f"paper normalizer does not support unary operator {node.op!r}")
        _validate_expr_node(node.expr)
        return
    raise UnsupportedSyntaxError(f"paper normalizer does not support expression node {type(node).__name__}")


def _is_plain_int_decl(node: c_ast.Decl) -> bool:
    if not isinstance(node.type, c_ast.TypeDecl):
        return False
    if not isinstance(node.type.type, c_ast.IdentifierType):
        return False
    return node.type.type.names == ["int"]


def _has_non_void_params(func_decl: c_ast.FuncDecl) -> bool:
    if func_decl.args is None or not func_decl.args.params:
        return False
    if len(func_decl.args.params) != 1:
        return True
    only_param = func_decl.args.params[0]
    if not isinstance(only_param, c_ast.Typename):
        return True
    if not isinstance(only_param.type, c_ast.TypeDecl):
        return True
    if not isinstance(only_param.type.type, c_ast.IdentifierType):
        return True
    return only_param.type.type.names != ["void"]


if __name__ == "__main__":
    raise SystemExit(main())
