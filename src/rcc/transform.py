from __future__ import annotations

from collections.abc import Iterator

from .ir import (
    Assign,
    AssignMode,
    Block,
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
    Stmt,
    Var,
    VariableDecl,
    VariableRole,
    While,
    WhileFromLog,
)


def build_forward_program(
    program: Program,
    *,
    eliminated_sites: frozenset[int] = frozenset(),
) -> Program:
    loop_counters = _allocate_loop_counters(program)
    site_map = _build_site_map(program.body) if eliminated_sites else {}
    return Program(
        name=f"{program.name}_forward",
        variable_decls=program.variable_decls + tuple(loop_counters),
        body=_forward_block(program.body, iter(loop_counters),
                            eliminated_sites, site_map),
    )


def build_reverse_program(
    program: Program,
    *,
    eliminated_sites: frozenset[int] = frozenset(),
    restore_values: dict[int, int | float] | None = None,
) -> Program:
    loop_counters = _allocate_loop_counters(program)
    site_map = _build_site_map(program.body) if eliminated_sites else {}
    rv = restore_values or {}
    return Program(
        name=f"{program.name}_reverse",
        variable_decls=program.variable_decls + tuple(loop_counters),
        body=_reverse_block(program.body, iter(loop_counters),
                            eliminated_sites, site_map, rv),
    )


# ---------------------------------------------------------------------------
# Site map: pre-compute id(stmt) -> site_id in forward order
# ---------------------------------------------------------------------------

def _build_site_map(block: Block) -> dict[int, int]:
    """Map id(stmt) -> site_id for SET assignments, If, and While statements."""
    site_map: dict[int, int] = {}
    counter = [0]
    _build_site_map_block(block, site_map, counter)
    return site_map


def _build_site_map_block(block: Block, site_map: dict[int, int],
                           counter: list[int]) -> None:
    for stmt in block.statements:
        _build_site_map_stmt(stmt, site_map, counter)


def _build_site_map_stmt(stmt: Stmt, site_map: dict[int, int],
                          counter: list[int]) -> None:
    if isinstance(stmt, Assign):
        if stmt.mode is AssignMode.SET:
            site_map[id(stmt)] = counter[0]
            counter[0] += 1
    elif isinstance(stmt, Block):
        _build_site_map_block(stmt, site_map, counter)
    elif isinstance(stmt, If):
        site_map[id(stmt)] = counter[0]
        counter[0] += 1
        _build_site_map_block(stmt.then_block, site_map, counter)
        _build_site_map_block(stmt.else_block, site_map, counter)
    elif isinstance(stmt, While):
        site_map[id(stmt)] = counter[0]
        counter[0] += 1
        _build_site_map_block(stmt.body, site_map, counter)


# ---------------------------------------------------------------------------
# Forward transform
# ---------------------------------------------------------------------------

def _forward_block(
    block: Block,
    loop_counters: Iterator[VariableDecl],
    eliminated: frozenset[int],
    site_map: dict[int, int],
) -> Block:
    statements: list[Stmt] = []
    for stmt in block.statements:
        statements.extend(_forward_stmt(stmt, loop_counters,
                                        eliminated, site_map))
    return Block(tuple(statements))


def _forward_stmt(
    stmt: Stmt,
    loop_counters: Iterator[VariableDecl],
    eliminated: frozenset[int],
    site_map: dict[int, int],
) -> list[Stmt]:
    if isinstance(stmt, Block):
        return [_forward_block(stmt, loop_counters, eliminated, site_map)]
    if isinstance(stmt, Assign):
        if stmt.mode is AssignMode.SET:
            site_id = site_map.get(id(stmt))
            if site_id is not None and site_id in eliminated:
                return [stmt]
            return [SaveValue(target=stmt.target), stmt]
        return [stmt]
    if isinstance(stmt, PrintInt):
        return [stmt]
    if isinstance(stmt, PutChar):
        return [stmt]
    if isinstance(stmt, PutsString):
        return [stmt]
    if isinstance(stmt, If):
        site_id = site_map.get(id(stmt))
        then_fwd = _forward_block(stmt.then_block, loop_counters,
                                  eliminated, site_map)
        else_fwd = _forward_block(stmt.else_block, loop_counters,
                                  eliminated, site_map)
        if site_id is not None and site_id in eliminated:
            return [If(condition=stmt.condition, then_block=then_fwd,
                       else_block=else_fwd, coord=stmt.coord)]
        then_block = _append_stmt(then_fwd, PushBranch(True))
        else_block = _append_stmt(else_fwd, PushBranch(False))
        return [If(condition=stmt.condition, then_block=then_block,
                   else_block=else_block, coord=stmt.coord)]
    if isinstance(stmt, While):
        site_id = site_map.get(id(stmt))
        loop_counter = next(loop_counters).name
        body = _forward_block(stmt.body, loop_counters, eliminated, site_map)
        counted_body = _append_stmt(
            body,
            Assign(
                target=loop_counter,
                value=IntConst(1),
                mode=AssignMode.UPDATE_ADD,
            ),
        )
        if site_id is not None and site_id in eliminated:
            return [
                Assign(target=loop_counter, value=IntConst(0),
                       mode=AssignMode.SET),
                While(condition=stmt.condition, body=counted_body,
                      coord=stmt.coord),
                Assign(target=loop_counter, value=IntConst(0),
                       mode=AssignMode.SET),
            ]
        return [
            Assign(target=loop_counter, value=IntConst(0),
                   mode=AssignMode.SET),
            While(condition=stmt.condition, body=counted_body,
                  coord=stmt.coord),
            PushLoopCount(count_expr=Var(loop_counter)),
            Assign(target=loop_counter, value=IntConst(0),
                   mode=AssignMode.SET),
        ]
    raise AssertionError(f"unexpected statement type: {type(stmt).__name__}")


# ---------------------------------------------------------------------------
# Reverse transform
# ---------------------------------------------------------------------------

def _reverse_block(
    block: Block,
    loop_counters: Iterator[VariableDecl],
    eliminated: frozenset[int],
    site_map: dict[int, int],
    restore_values: dict[int, int | float],
) -> Block:
    statements: list[Stmt] = []
    for stmt in reversed(block.statements):
        statements.extend(_reverse_stmt(stmt, loop_counters, eliminated,
                                        site_map, restore_values))
    return Block(tuple(statements))


def _reverse_stmt(
    stmt: Stmt,
    loop_counters: Iterator[VariableDecl],
    eliminated: frozenset[int],
    site_map: dict[int, int],
    restore_values: dict[int, int | float],
) -> list[Stmt]:
    if isinstance(stmt, Block):
        return [_reverse_block(stmt, loop_counters, eliminated, site_map,
                               restore_values)]
    if isinstance(stmt, Assign):
        if stmt.mode is AssignMode.SET:
            site_id = site_map.get(id(stmt))
            if site_id is not None and site_id in eliminated:
                if site_id in restore_values:
                    val = restore_values[site_id]
                    value_expr = (FloatConst(val) if isinstance(val, float)
                                  else IntConst(val))
                    return [Assign(target=stmt.target, value=value_expr,
                                   mode=AssignMode.SET)]
                return []
            return [RestoreValue(target=stmt.target)]
        if stmt.mode is AssignMode.UPDATE_ADD:
            return [Assign(target=stmt.target, value=stmt.value,
                           mode=AssignMode.UPDATE_SUB)]
        if stmt.mode is AssignMode.UPDATE_SUB:
            return [Assign(target=stmt.target, value=stmt.value,
                           mode=AssignMode.UPDATE_ADD)]
        if stmt.mode is AssignMode.UPDATE_XOR:
            return [Assign(target=stmt.target, value=stmt.value,
                           mode=AssignMode.UPDATE_XOR)]
    if isinstance(stmt, PrintInt):
        return []
    if isinstance(stmt, PutChar):
        return []
    if isinstance(stmt, PutsString):
        return []
    if isinstance(stmt, If):
        site_id = site_map.get(id(stmt))
        if site_id is not None and site_id in eliminated:
            return [
                If(
                    condition=stmt.condition,
                    then_block=_reverse_block(stmt.then_block, loop_counters,
                                              eliminated, site_map,
                                              restore_values),
                    else_block=_reverse_block(stmt.else_block, loop_counters,
                                              eliminated, site_map,
                                              restore_values),
                    coord=stmt.coord,
                )
            ]
        return [
            IfFromLog(
                then_block=_reverse_block(stmt.then_block, loop_counters,
                                          eliminated, site_map,
                                          restore_values),
                else_block=_reverse_block(stmt.else_block, loop_counters,
                                          eliminated, site_map,
                                          restore_values),
            )
        ]
    if isinstance(stmt, While):
        site_id = site_map.get(id(stmt))
        loop_counter = next(loop_counters).name
        if site_id is not None and site_id in eliminated:
            return [
                While(
                    condition=stmt.condition,
                    body=_reverse_block(stmt.body, loop_counters, eliminated,
                                        site_map, restore_values),
                    coord=stmt.coord,
                )
            ]
        return [
            WhileFromLog(
                counter_name=loop_counter,
                body=_reverse_block(stmt.body, loop_counters, eliminated,
                                    site_map, restore_values),
            )
        ]
    raise AssertionError(f"unexpected statement type: {type(stmt).__name__}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _append_stmt(block: Block, stmt: Stmt) -> Block:
    return Block(block.statements + (stmt,))


def _next_loop_counter_name(variables: tuple[str, ...]) -> str:
    base = "__rcc_loop_count"
    candidate = base
    index = 0
    used = set(variables)
    while candidate in used:
        index += 1
        candidate = f"{base}_{index}"
    return candidate


def _allocate_loop_counters(program: Program) -> list[VariableDecl]:
    count = _count_loops(program.body)
    counters: list[VariableDecl] = []
    used = set(program.state_variables)
    for _ in range(count):
        counter = _next_loop_counter_name(tuple(used))
        used.add(counter)
        counters.append(
            VariableDecl(
                name=counter,
                role=VariableRole.TEMP_LOOP_COUNTER,
                source_name="__rcc_loop_count",
            )
        )
    return counters


def _count_loops(block: Block) -> int:
    total = 0
    for stmt in block.statements:
        if isinstance(stmt, Block):
            total += _count_loops(stmt)
        elif isinstance(stmt, If):
            total += _count_loops(stmt.then_block)
            total += _count_loops(stmt.else_block)
        elif isinstance(stmt, While):
            total += 1
            total += _count_loops(stmt.body)
    return total
