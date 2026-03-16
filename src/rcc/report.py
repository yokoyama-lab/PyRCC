from __future__ import annotations

from dataclasses import dataclass

from .ir import Assign, AssignMode, BinOp, Block, Compare, Expr, FloatConst, If, IntConst, PrintInt, Program, PutChar, PutsString, TernaryOp, UnaryOp, Var, VariableDecl, While


@dataclass(frozen=True)
class VariableReport:
    internal_name: str
    source_name: str
    role: str
    initial_value: int | float | None
    coord: str | None
    alpha_renamed: bool


@dataclass(frozen=True)
class AssignmentReport:
    target: str
    target_source_name: str
    coord: str | None
    statement: str
    classification: str
    history: str
    reason: str
    mode: str


@dataclass(frozen=True)
class ControlSiteReport:
    kind: str
    coord: str | None
    condition: str
    history: str
    detail: str


@dataclass(frozen=True)
class ProgramReport:
    program_name: str
    variables: tuple[VariableReport, ...]
    assignments: tuple[AssignmentReport, ...]
    control_sites: tuple[ControlSiteReport, ...]


def build_report(program: Program) -> ProgramReport:
    decl_by_name = {decl.name: decl for decl in program.variable_decls}
    assignments: list[AssignmentReport] = []
    control_sites: list[ControlSiteReport] = []
    _collect_reports(program.body, decl_by_name, assignments, control_sites)
    variables = tuple(_build_variable_report(decl) for decl in program.variable_decls)
    return ProgramReport(
        program_name=program.name,
        variables=variables,
        assignments=tuple(assignments),
        control_sites=tuple(control_sites),
    )


def format_report(report: ProgramReport) -> str:
    lines = [f"program {report.program_name}", ""]
    lines.extend(_format_summary(report))
    lines.append("")
    lines.append("variable_lowering")
    for variable in report.variables:
        lines.append(f"  - {_format_variable_line(variable)}")
    if not report.variables:
        lines.append("  - none")
    lines.append("")
    lines.append("assignment_classification")
    for index, assignment in enumerate(report.assignments, start=1):
        lines.append(f"  - [{index}] {_headline(assignment.coord, assignment.statement)}")
        lines.append(f"    classification: {assignment.classification}")
        lines.append(f"    history: {assignment.history}")
        lines.append(f"    reason: {assignment.reason}")
    if not report.assignments:
        lines.append("  - none")
    lines.append("")
    lines.append("control_history")
    for index, site in enumerate(report.control_sites, start=1):
        lines.append(f"  - [{index}] {_headline(site.coord, f'{site.kind} {site.condition}')}")
        lines.append(f"    history: {site.history}")
        lines.append(f"    detail: {site.detail}")
    if not report.control_sites:
        lines.append("  - none")
    return "\n".join(lines)


def report_to_dict(report: ProgramReport) -> dict[str, object]:
    reversible_count = sum(1 for item in report.assignments if item.classification == "reversible_update")
    loop_count = sum(1 for item in report.control_sites if item.kind == "while")
    branch_count = sum(1 for item in report.control_sites if item.kind == "if")
    return {
        "program_name": report.program_name,
        "summary": {
            "variable_count": len(report.variables),
            "assignment_count": len(report.assignments),
            "reversible_assignment_count": reversible_count,
            "logged_assignment_count": len(report.assignments) - reversible_count,
            "branch_site_count": branch_count,
            "loop_site_count": loop_count,
        },
        "variables": [
            {
                "internal_name": variable.internal_name,
                "source_name": variable.source_name,
                "role": variable.role,
                "initial_value": variable.initial_value,
                "coord": variable.coord,
                "alpha_renamed": variable.alpha_renamed,
            }
            for variable in report.variables
        ],
        "assignments": [
            {
                "target": assignment.target,
                "target_source_name": assignment.target_source_name,
                "coord": assignment.coord,
                "statement": assignment.statement,
                "classification": assignment.classification,
                "history": assignment.history,
                "reason": assignment.reason,
                "mode": assignment.mode,
            }
            for assignment in report.assignments
        ],
        "control_sites": [
            {
                "kind": site.kind,
                "coord": site.coord,
                "condition": site.condition,
                "history": site.history,
                "detail": site.detail,
            }
            for site in report.control_sites
        ],
    }


def _collect_reports(
    block: Block,
    decl_by_name: dict[str, VariableDecl],
    assignments: list[AssignmentReport],
    control_sites: list[ControlSiteReport],
) -> None:
    for stmt in block.statements:
        if isinstance(stmt, Block):
            _collect_reports(stmt, decl_by_name, assignments, control_sites)
            continue
        if isinstance(stmt, Assign):
            assignments.append(_build_assignment_report(stmt, decl_by_name))
            continue
        if isinstance(stmt, PrintInt):
            continue
        if isinstance(stmt, PutChar):
            continue
        if isinstance(stmt, PutsString):
            continue
        if isinstance(stmt, If):
            control_sites.append(
                ControlSiteReport(
                    kind="if",
                    coord=stmt.coord,
                    condition=_format_expr(stmt.condition),
                    history="branch_log",
                    detail="record the chosen branch after the selected branch body finishes",
                )
            )
            _collect_reports(stmt.then_block, decl_by_name, assignments, control_sites)
            _collect_reports(stmt.else_block, decl_by_name, assignments, control_sites)
            continue
        if isinstance(stmt, While):
            control_sites.append(
                ControlSiteReport(
                    kind="while",
                    coord=stmt.coord,
                    condition=_format_expr(stmt.condition),
                    history="loop_log",
                    detail="record the completed iteration count after the loop exits",
                )
            )
            _collect_reports(stmt.body, decl_by_name, assignments, control_sites)


def _build_variable_report(decl: VariableDecl) -> VariableReport:
    return VariableReport(
        internal_name=decl.name,
        source_name=decl.source_name,
        role=decl.role.value,
        initial_value=decl.initial_value,
        coord=decl.coord,
        alpha_renamed=decl.name != decl.source_name,
    )


def _build_assignment_report(stmt: Assign, decl_by_name: dict[str, VariableDecl]) -> AssignmentReport:
    decl = decl_by_name.get(stmt.target)
    target_source_name = decl.source_name if decl is not None else stmt.target
    classification, history, reason = _classify_assignment(stmt)
    return AssignmentReport(
        target=stmt.target,
        target_source_name=target_source_name,
        coord=stmt.coord,
        statement=_format_assignment(stmt),
        classification=classification,
        history=history,
        reason=reason,
        mode=stmt.mode.value,
    )


def _classify_assignment(stmt: Assign) -> tuple[str, str, str]:
    if stmt.mode is AssignMode.UPDATE_ADD:
        return ("reversible_update", "none", "additive update has a local inverse, so reverse code subtracts the same delta")
    if stmt.mode is AssignMode.UPDATE_SUB:
        return ("reversible_update", "none", "subtractive update has a local inverse, so reverse code adds the same delta")
    if stmt.mode is AssignMode.UPDATE_XOR:
        return ("reversible_update", "none", "xor update is its own local inverse, so no value_log entry is needed")
    if _is_multiplicative_target_update(stmt):
        return (
            "logged_assignment",
            "value_log",
            "multiplicative updates are treated as irreversible in this prototype, so the old value is saved",
        )
    if _contains_var(stmt.value, stmt.target):
        return (
            "logged_assignment",
            "value_log",
            "the right-hand side depends on the previous target value in a non-local-invertible way, so the old value is saved",
        )
    return (
        "logged_assignment",
        "value_log",
        "plain overwrites discard the previous target value, so reverse code must restore it from value_log",
    )


def _is_multiplicative_target_update(stmt: Assign) -> bool:
    if not isinstance(stmt.value, BinOp) or stmt.value.op != "*":
        return False
    if isinstance(stmt.value.left, Var) and stmt.value.left.name == stmt.target:
        return True
    if isinstance(stmt.value.right, Var) and stmt.value.right.name == stmt.target:
        return True
    return False


def _contains_var(expr: Expr, name: str) -> bool:
    if isinstance(expr, Var):
        return expr.name == name
    if isinstance(expr, IntConst):
        return False
    if isinstance(expr, FloatConst):
        return False
    if isinstance(expr, UnaryOp):
        return _contains_var(expr.operand, name)
    if isinstance(expr, TernaryOp):
        return (
            _contains_var(expr.condition, name)
            or _contains_var(expr.then_expr, name)
            or _contains_var(expr.else_expr, name)
        )
    if isinstance(expr, BinOp):
        return _contains_var(expr.left, name) or _contains_var(expr.right, name)
    if isinstance(expr, Compare):
        return _contains_var(expr.left, name) or _contains_var(expr.right, name)
    raise AssertionError(f"unexpected expression type: {type(expr).__name__}")


def _format_summary(report: ProgramReport) -> list[str]:
    reversible_count = sum(1 for item in report.assignments if item.classification == "reversible_update")
    return [
        "summary",
        f"  variables: {len(report.variables)}",
        f"  assignments: {len(report.assignments)}",
        f"  reversible_updates: {reversible_count}",
        f"  logged_assignments: {len(report.assignments) - reversible_count}",
        f"  branch_history_sites: {sum(1 for item in report.control_sites if item.kind == 'if')}",
        f"  loop_history_sites: {sum(1 for item in report.control_sites if item.kind == 'while')}",
    ]


def _format_variable_line(variable: VariableReport) -> str:
    renamed = "yes" if variable.alpha_renamed else "no"
    line = f"{variable.source_name} -> {variable.internal_name} [{variable.role}] alpha_renamed={renamed}"
    if variable.initial_value is not None:
        line += f" init={variable.initial_value}"
    if variable.coord is not None:
        line += f" @ {variable.coord}"
    return line


def _headline(coord: str | None, text: str) -> str:
    if coord is None:
        return text
    return f"{coord}: {text}"


def _format_assignment(stmt: Assign) -> str:
    return f"{stmt.target} {_assign_op(stmt.mode)} {_format_expr(stmt.value)}"


def _assign_op(mode: AssignMode) -> str:
    if mode is AssignMode.SET:
        return ":="
    if mode is AssignMode.UPDATE_ADD:
        return "+="
    if mode is AssignMode.UPDATE_SUB:
        return "-="
    raise AssertionError(f"unexpected assignment mode: {mode}")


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
