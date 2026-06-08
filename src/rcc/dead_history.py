from __future__ import annotations

from dataclasses import dataclass, field

from .history_sites import HistorySite, enumerate_history_sites
from .ir import (
    Assign,
    AssignMode,
    BinOp,
    Block,
    Compare,
    Expr,
    FloatConst,
    If,
    IntConst,
    Program,
    Stmt,
    TernaryOp,
    UnaryOp,
    Var,
    VariableRole,
    While,
)


@dataclass(frozen=True)
class EliminationResult:
    eliminated_sites: frozenset[int]
    reasons: dict[int, str]
    restore_values: dict[int, int | float]  # site_id -> value for reverse (Pattern C)


def analyze_dead_history(
    program: Program, sites: list[HistorySite] | None = None
) -> EliminationResult:
    """Analyze the original IR and identify history sites that can be safely eliminated."""
    if sites is None:
        sites = enumerate_history_sites(program)

    eliminated: dict[int, str] = {}
    restore_values: dict[int, int | float] = {}

    # Build variable initial value map (only for non-user variables whose
    # initial values are guaranteed — user variables can be overridden via --init)
    initial_values: dict[str, int | float] = {}
    safe_for_first_write: set[str] = set()
    for decl in program.variable_decls:
        initial_values[decl.name] = decl.initial_value if decl.initial_value is not None else 0
        if decl.role in {VariableRole.BLOCK_LOCAL, VariableRole.TEMP_EXPR,
                         VariableRole.TEMP_LOOP_COUNTER}:
            safe_for_first_write.add(decl.name)

    # Pattern A & C via forward scan with site counter
    counter = [0]
    _scan_block_ac(program.body, eliminated, restore_values,
                   initial_values, safe_for_first_write, counter)

    # Pattern B: constant conditions
    _scan_block_b(program.body, sites, eliminated)

    return EliminationResult(
        eliminated_sites=frozenset(eliminated.keys()),
        reasons=dict(eliminated),
        restore_values=dict(restore_values),
    )


def _collect_reads(expr: Expr) -> set[str]:
    """Collect all variable names read by an expression."""
    if isinstance(expr, Var):
        return {expr.name}
    if isinstance(expr, (IntConst, FloatConst)):
        return set()
    if isinstance(expr, UnaryOp):
        return _collect_reads(expr.operand)
    if isinstance(expr, (BinOp, Compare)):
        return _collect_reads(expr.left) | _collect_reads(expr.right)
    if isinstance(expr, TernaryOp):
        return (_collect_reads(expr.condition)
                | _collect_reads(expr.then_expr)
                | _collect_reads(expr.else_expr))
    return set()


def _scan_block_ac(
    block: Block,
    eliminated: dict[int, str],
    restore_values: dict[int, int | float],
    initial_values: dict[str, int | float],
    safe_for_first_write: set[str],
    counter: list[int],
) -> None:
    """Forward scan for patterns A (consecutive write) and C (first write)."""
    last_save: dict[str, int] = {}
    never_read: set[str] = set(initial_values.keys())

    for stmt in block.statements:
        _scan_stmt_ac(stmt, eliminated, restore_values,
                      initial_values, safe_for_first_write, counter,
                      last_save, never_read)


def _scan_stmt_ac(
    stmt: Stmt,
    eliminated: dict[int, str],
    restore_values: dict[int, int | float],
    initial_values: dict[str, int | float],
    safe_for_first_write: set[str],
    counter: list[int],
    last_save: dict[str, int],
    never_read: set[str],
) -> None:
    if isinstance(stmt, Assign):
        # Record reads from the RHS expression
        reads = _collect_reads(stmt.value)
        if stmt.mode is not AssignMode.SET:
            reads.add(stmt.target)
        never_read -= reads
        # If a variable was read, it breaks any consecutive-write chain
        for var in reads:
            last_save.pop(var, None)

        if stmt.mode is AssignMode.SET:
            site_id = counter[0]
            counter[0] += 1

            # Pattern A: if there's already an unread save for this var,
            # the CURRENT save is redundant (the first save captures the
            # original value needed for full reversal)
            if stmt.target in last_save:
                eliminated[site_id] = (
                    f"consecutive_write: intermediate value, "
                    f"original save at site {last_save[stmt.target]} suffices"
                )
                # Don't update last_save — keep tracking the original
            else:
                # Pattern C: first-write elimination — only safe for
                # variables with guaranteed initial values (block-local,
                # temps), not user variables that can be overridden
                if (stmt.target in never_read
                        and stmt.target in safe_for_first_write):
                    eliminated[site_id] = (
                        f"first_write: initial value "
                        f"{initial_values[stmt.target]} "
                        f"is known from declaration"
                    )
                    restore_values[site_id] = initial_values[stmt.target]
                last_save[stmt.target] = site_id
        return

    if isinstance(stmt, Block):
        for sub in stmt.statements:
            _scan_stmt_ac(sub, eliminated, restore_values,
                          initial_values, safe_for_first_write, counter,
                          last_save, never_read)
        return

    if isinstance(stmt, If):
        reads = _collect_reads(stmt.condition)
        never_read -= reads
        for var in reads:
            last_save.pop(var, None)

        # Consume the branch site
        counter[0] += 1

        # Save state before branching
        saved_never_read = set(never_read)

        # Recurse then-block with fresh last_save
        then_last_save: dict[str, int] = {}
        then_never_read = set(saved_never_read)
        for sub in stmt.then_block.statements:
            _scan_stmt_ac(sub, eliminated, restore_values,
                          initial_values, safe_for_first_write, counter,
                          then_last_save, then_never_read)

        # Recurse else-block with fresh last_save
        else_last_save: dict[str, int] = {}
        else_never_read = set(saved_never_read)
        for sub in stmt.else_block.statements:
            _scan_stmt_ac(sub, eliminated, restore_values,
                          initial_values, safe_for_first_write, counter,
                          else_last_save, else_never_read)

        # After if: conservative merge
        never_read.clear()
        never_read.update(then_never_read & else_never_read)
        last_save.clear()
        return

    if isinstance(stmt, While):
        reads = _collect_reads(stmt.condition)
        never_read -= reads
        for var in reads:
            last_save.pop(var, None)

        # Consume the loop site
        counter[0] += 1

        # Loop body: recurse but results don't carry back
        body_never_read = set(never_read)
        body_last_save: dict[str, int] = {}
        for sub in stmt.body.statements:
            _scan_stmt_ac(sub, eliminated, restore_values,
                          initial_values, safe_for_first_write, counter,
                          body_last_save, body_never_read)

        # After loop: conservative
        never_read.clear()
        never_read.update(body_never_read)
        last_save.clear()
        return

    # Other statements (PrintInt, PutChar, PutsString): check reads
    for attr_name in ("value",):
        child = getattr(stmt, attr_name, None)
        if child is not None and isinstance(child, Expr):
            reads = _collect_reads(child)
            never_read -= reads
            for var in reads:
                last_save.pop(var, None)


def _try_const_eval(expr: Expr) -> int | None:
    """Try to evaluate an expression to a constant integer. Return None if not constant."""
    if isinstance(expr, IntConst):
        return expr.value
    if isinstance(expr, UnaryOp):
        operand = _try_const_eval(expr.operand)
        if operand is None:
            return None
        if expr.op == "!":
            return int(not bool(operand))
        if expr.op == "~":
            return ~operand
        return None
    if isinstance(expr, Compare):
        left = _try_const_eval(expr.left)
        right = _try_const_eval(expr.right)
        if left is None or right is None:
            return None
        ops = {"==": left == right, "!=": left != right,
               "<": left < right, "<=": left <= right,
               ">": left > right, ">=": left >= right}
        result = ops.get(expr.op)
        return int(result) if result is not None else None
    if isinstance(expr, BinOp):
        left = _try_const_eval(expr.left)
        right = _try_const_eval(expr.right)
        if left is None or right is None:
            return None
        ops = {"+": left + right, "-": left - right,
               "*": left * right, "&": left & right,
               "|": left | right, "^": left ^ right}
        if expr.op in ops:
            return ops[expr.op]
        return None
    return None


def _scan_block_b(
    block: Block,
    sites: list[HistorySite],
    eliminated: dict[int, str],
) -> None:
    """Pattern B: identify PushBranch sites for constant-condition if statements."""
    for stmt in block.statements:
        if isinstance(stmt, Block):
            _scan_block_b(stmt, sites, eliminated)
        elif isinstance(stmt, If):
            const_val = _try_const_eval(stmt.condition)
            if const_val is not None:
                for s in sites:
                    if (s.kind == "branch" and s.coord == stmt.coord
                            and s.site_id not in eliminated):
                        eliminated[s.site_id] = (
                            f"constant_condition: always "
                            f"{'true' if const_val else 'false'}"
                        )
                        break
            _scan_block_b(stmt.then_block, sites, eliminated)
            _scan_block_b(stmt.else_block, sites, eliminated)
        elif isinstance(stmt, While):
            _scan_block_b(stmt.body, sites, eliminated)


def format_elimination_result(
    result: EliminationResult, sites: list[HistorySite]
) -> str:
    """Human-readable summary of eliminated sites."""
    lines = [
        f"total sites: {len(sites)}",
        f"eliminated: {len(result.eliminated_sites)}",
    ]
    for site in sites:
        status = "ELIMINATED" if site.site_id in result.eliminated_sites else "kept"
        reason = result.reasons.get(site.site_id, "")
        reason_suffix = f" ({reason})" if reason else ""
        lines.append(
            f"  [{site.site_id}] {site.kind} target={site.target}"
            f"{reason_suffix} [{status}]"
        )
    return "\n".join(lines)
