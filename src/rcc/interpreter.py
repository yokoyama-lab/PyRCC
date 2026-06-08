from __future__ import annotations

from dataclasses import dataclass

from .errors import ValidationError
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
    History,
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
    While,
    WhileFromLog,
)


@dataclass(frozen=True)
class ExecutionResult:
    state: dict[str, int | float]
    history: History


@dataclass(frozen=True)
class TraceEvent:
    message: str
    coord: str | None
    state: dict[str, int | float]
    value_log_size: int
    branch_log_size: int
    loop_log_size: int


@dataclass(frozen=True)
class TraceResult:
    program_name: str
    variables: tuple[str, ...]
    state: dict[str, int | float]
    history: History
    events: tuple[TraceEvent, ...]


def execute_program(
    program: Program,
    initial_state: dict[str, int | float] | None = None,
    history: History | None = None,
) -> ExecutionResult:
    state, runtime_history = _prepare_execution(program, initial_state, history)
    _execute_block(program.body, state, runtime_history)
    return ExecutionResult(state=state, history=runtime_history)


def trace_program(
    program: Program,
    initial_state: dict[str, int | float] | None = None,
    history: History | None = None,
) -> TraceResult:
    state, runtime_history = _prepare_execution(program, initial_state, history)
    trace_events: list[TraceEvent] = []
    _execute_block(program.body, state, runtime_history, trace_events)
    return TraceResult(
        program_name=program.name,
        variables=program.variables,
        state=state,
        history=runtime_history,
        events=tuple(trace_events),
    )


def format_trace(trace: TraceResult) -> str:
    lines = [f"program {trace.program_name}"]
    for index, event in enumerate(trace.events):
        coord = f" @ {event.coord}" if event.coord else ""
        lines.append(
            f"[{index}] {event.message}{coord} | "
            f"state {_format_state(event.state, trace.variables)} | "
            f"logs value={event.value_log_size} branch={event.branch_log_size} loop={event.loop_log_size}"
        )
    lines.append(f"final_state {_format_state(trace.state, trace.variables)}")
    lines.append(
        "final_logs "
        f"value={len(trace.history.value_log)} "
        f"branch={len(trace.history.branch_log)} "
        f"loop={len(trace.history.loop_log)}"
    )
    return "\n".join(lines)


def trace_event_to_dict(event: TraceEvent) -> dict[str, object]:
    return {
        "message": event.message,
        "coord": event.coord,
        "state": dict(event.state),
        "logs": {
            "value": event.value_log_size,
            "branch": event.branch_log_size,
            "loop": event.loop_log_size,
        },
    }


def trace_to_dict(trace: TraceResult) -> dict[str, object]:
    return {
        "program_name": trace.program_name,
        "variables": list(trace.variables),
        "events": [trace_event_to_dict(event) for event in trace.events],
        "final_state": dict(trace.state),
        "final_logs": {
            "value": len(trace.history.value_log),
            "branch": len(trace.history.branch_log),
            "loop": len(trace.history.loop_log),
        },
    }


def _prepare_execution(
    program: Program,
    initial_state: dict[str, int | float] | None,
    history: History | None,
) -> tuple[dict[str, int | float], History]:
    state = dict(program.initial_state)
    if initial_state:
        unknown = sorted(
            name
            for name in set(initial_state) - set(state)
            if not isinstance(initial_state[name], list)
        )
        if unknown:
            raise ValidationError(f"unknown state variables: {', '.join(unknown)}")
        state.update({name: value for name, value in initial_state.items() if name in state})
    runtime_history = history.clone() if history is not None else History()
    return state, runtime_history


def _execute_block(
    block: Block,
    state: dict[str, int | float],
    history: History,
    trace_events: list[TraceEvent] | None = None,
) -> None:
    for stmt in block.statements:
        if isinstance(stmt, Block):
            _execute_block(stmt, state, history, trace_events)
            continue
        if isinstance(stmt, Assign):
            value = _eval_expr(stmt.value, state)
            _apply_assignment(state, stmt.target, stmt.mode, value)
            _record_trace(
                trace_events,
                stmt,
                f"{stmt.target} {_format_assign_op(stmt.mode)} {_format_expr(stmt.value)} -> {state[stmt.target]}",
                state,
                history,
            )
            continue
        if isinstance(stmt, ArrayDecl):
            size = int(_eval_expr(stmt.size, state))
            if size < 0:
                raise ValidationError("array size must be non-negative")
            state[stmt.name] = [0] * size
            _record_trace(
                trace_events,
                stmt,
                f"array_decl {stmt.name}[{size}]",
                state,
                history,
            )
            continue
        if isinstance(stmt, ArrayAssign):
            index = _eval_array_index(stmt.array_name, stmt.index, state)
            value = _eval_expr(stmt.value, state)
            array = _eval_array(stmt.array_name, state)
            _apply_assignment(array, index, stmt.mode, value)
            _record_trace(
                trace_events,
                stmt,
                f"{stmt.array_name}[{index}] {_format_assign_op(stmt.mode)} {_format_expr(stmt.value)} -> {array[index]}",
                state,
                history,
            )
            continue
        if isinstance(stmt, PrintInt):
            _record_trace(
                trace_events,
                stmt,
                f"print_int {_format_expr(stmt.value)} -> {_eval_expr(stmt.value, state)}",
                state,
                history,
            )
            continue
        if isinstance(stmt, PutChar):
            _record_trace(
                trace_events,
                stmt,
                f"putchar {_format_expr(stmt.value)} -> {_eval_expr(stmt.value, state)}",
                state,
                history,
            )
            continue
        if isinstance(stmt, PutsString):
            _record_trace(
                trace_events,
                stmt,
                f"puts {stmt.value}",
                state,
                history,
            )
            continue
        if isinstance(stmt, Require):
            if not _eval_condition(stmt.condition, state):
                raise ValidationError(stmt.message)
            _record_trace(
                trace_events,
                stmt,
                f"require {_format_expr(stmt.condition)}",
                state,
                history,
            )
            continue
        if isinstance(stmt, SaveValue):
            _push_value_log(history, state[stmt.target])
            _record_trace(
                trace_events,
                stmt,
                f"save_value {stmt.target} -> {state[stmt.target]}",
                state,
                history,
            )
            continue
        if isinstance(stmt, SaveArrayValue):
            index = _eval_array_index(stmt.array_name, stmt.index, state)
            value = _eval_array(stmt.array_name, state)[index]
            _push_value_log(history, value)
            _record_trace(
                trace_events,
                stmt,
                f"save_array_value {stmt.array_name}[{index}] -> {value}",
                state,
                history,
            )
            continue
        if isinstance(stmt, RestoreValue):
            state[stmt.target] = _pop_value_log(history)
            _record_trace(
                trace_events,
                stmt,
                f"restore_value {stmt.target} -> {state[stmt.target]}",
                state,
                history,
            )
            continue
        if isinstance(stmt, RestoreArrayValue):
            index = _eval_array_index(stmt.array_name, stmt.index, state)
            value = _pop_value_log(history)
            _eval_array(stmt.array_name, state)[index] = value
            _record_trace(
                trace_events,
                stmt,
                f"restore_array_value {stmt.array_name}[{index}] -> {value}",
                state,
                history,
            )
            continue
        if isinstance(stmt, PushBranch):
            history.branch_log.append(stmt.taken)
            _record_trace(
                trace_events,
                stmt,
                f"push_branch {1 if stmt.taken else 0}",
                state,
                history,
            )
            continue
        if isinstance(stmt, PushLoopCount):
            history.loop_log.append(_eval_expr(stmt.count_expr, state))
            _record_trace(
                trace_events,
                stmt,
                f"push_loop_count {_format_expr(stmt.count_expr)} -> {history.loop_log[-1]}",
                state,
                history,
            )
            continue
        if isinstance(stmt, If):
            taken = _eval_condition(stmt.condition, state)
            branch = stmt.then_block if taken else stmt.else_block
            _record_trace(
                trace_events,
                stmt,
                f"if {_format_expr(stmt.condition)} -> {'then' if taken else 'else'}",
                state,
                history,
            )
            _execute_block(branch, state, history, trace_events)
            continue
        if isinstance(stmt, IfFromLog):
            if not history.branch_log:
                raise ValidationError("branch log underflow")
            taken = history.branch_log.pop()
            branch = stmt.then_block if taken else stmt.else_block
            _record_trace(
                trace_events,
                stmt,
                f"if_from_log -> {'then' if taken else 'else'}",
                state,
                history,
            )
            _execute_block(branch, state, history, trace_events)
            continue
        if isinstance(stmt, While):
            while True:
                taken = _eval_condition(stmt.condition, state)
                _record_trace(
                    trace_events,
                    stmt,
                    f"while {_format_expr(stmt.condition)} -> {'enter' if taken else 'exit'}",
                    state,
                    history,
                )
                if not taken:
                    break
                _execute_block(stmt.body, state, history, trace_events)
            continue
        if isinstance(stmt, WhileFromLog):
            if stmt.counter_name not in state:
                raise ValidationError(f"missing loop counter variable: {stmt.counter_name}")
            if not history.loop_log:
                raise ValidationError("loop log underflow")
            state[stmt.counter_name] = history.loop_log.pop()
            _record_trace(
                trace_events,
                stmt,
                f"while_from_log pop {stmt.counter_name} -> {state[stmt.counter_name]}",
                state,
                history,
            )
            while state[stmt.counter_name] > 0:
                _record_trace(
                    trace_events,
                    stmt,
                    f"while_from_log {stmt.counter_name}={state[stmt.counter_name]} -> enter",
                    state,
                    history,
                )
                _execute_block(stmt.body, state, history, trace_events)
                state[stmt.counter_name] -= 1
                _record_trace(
                    trace_events,
                    stmt,
                    f"while_from_log {stmt.counter_name} -> {state[stmt.counter_name]}",
                    state,
                    history,
                )
            _record_trace(
                trace_events,
                stmt,
                f"while_from_log {stmt.counter_name}=0 -> exit",
                state,
                history,
            )
            continue
        raise AssertionError(f"unexpected statement type: {type(stmt).__name__}")


def _record_trace(
    trace_events: list[TraceEvent] | None,
    stmt,
    message: str,
    state: dict[str, int | float],
    history: History,
) -> None:
    if trace_events is None:
        return
    trace_events.append(
        TraceEvent(
            message=message,
            coord=getattr(stmt, "coord", None),
            state=dict(state),
            value_log_size=len(history.value_log),
            branch_log_size=len(history.branch_log),
            loop_log_size=len(history.loop_log),
        )
    )


def _eval_condition(expr: Expr, state: dict[str, int | float]) -> bool:
    return bool(_eval_expr(expr, state))


def _eval_compare(expr: Compare, state: dict[str, int | float]) -> bool:
    left = _eval_expr(expr.left, state)
    right = _eval_expr(expr.right, state)
    if expr.op == "==":
        return left == right
    if expr.op == "!=":
        return left != right
    if expr.op == "<":
        return left < right
    if expr.op == "<=":
        return left <= right
    if expr.op == ">":
        return left > right
    if expr.op == ">=":
        return left >= right
    raise AssertionError(f"unexpected compare operator: {expr.op}")


def _eval_expr(expr: Expr, state: dict[str, int | float]) -> int | float:
    if isinstance(expr, Var):
        return state[expr.name]
    if isinstance(expr, ArrayRead):
        index = _eval_array_index(expr.array_name, expr.index, state)
        return _eval_array(expr.array_name, state)[index]
    if isinstance(expr, IntConst):
        return expr.value
    if isinstance(expr, FloatConst):
        return expr.value
    if isinstance(expr, UnaryOp):
        operand = _eval_expr(expr.operand, state)
        if expr.op == "!":
            return int(not bool(operand))
        if expr.op == "~":
            return ~operand
        raise AssertionError(f"unexpected unary operator: {expr.op}")
    if isinstance(expr, TernaryOp):
        if bool(_eval_expr(expr.condition, state)):
            return _eval_expr(expr.then_expr, state)
        return _eval_expr(expr.else_expr, state)
    if isinstance(expr, Compare):
        return int(_eval_compare(expr, state))
    if isinstance(expr, BinOp):
        if expr.op == "&&":
            left = _eval_expr(expr.left, state)
            if not bool(left):
                return 0
            return int(bool(_eval_expr(expr.right, state)))
        if expr.op == "||":
            left = _eval_expr(expr.left, state)
            if bool(left):
                return 1
            return int(bool(_eval_expr(expr.right, state)))
        left = _eval_expr(expr.left, state)
        right = _eval_expr(expr.right, state)
        if expr.op == "+":
            return left + right
        if expr.op == "-":
            return left - right
        if expr.op == "*":
            return left * right
        if expr.op == "/":
            if isinstance(left, float) or isinstance(right, float):
                return left / right
            return _c_int_div(left, right)
        if expr.op == "%":
            return _c_int_mod(left, right)
        if expr.op == "&":
            return left & right
        if expr.op == "|":
            return left | right
        if expr.op == "^":
            return left ^ right
        if expr.op == "<<":
            return left << right
        if expr.op == ">>":
            return left >> right
    raise AssertionError(f"unexpected expression type: {type(expr).__name__}")


def _eval_array(name: str, state: dict[str, int | float]) -> list[int | float]:
    array = state.get(name)
    if not isinstance(array, list):
        raise ValidationError(f"missing array variable: {name}")
    return array


def _eval_array_index(name: str, index_expr: Expr, state: dict[str, int | float]) -> int:
    index = int(_eval_expr(index_expr, state))
    array = _eval_array(name, state)
    if index < 0 or index >= len(array):
        raise ValidationError(f"array index out of bounds for {name}: {index}")
    return index


def _apply_assignment(
    target,
    key,
    mode: AssignMode,
    value: int | float,
) -> None:
    if mode is AssignMode.SET:
        target[key] = value
        return
    if mode is AssignMode.UPDATE_ADD:
        target[key] += value
        return
    if mode is AssignMode.UPDATE_SUB:
        target[key] -= value
        return
    if mode is AssignMode.UPDATE_XOR:
        target[key] ^= value
        return
    raise AssertionError(f"unknown assignment mode: {mode}")


def _push_value_log(history: History, value: int | float) -> None:
    history.value_log.append(value)


def _pop_value_log(history: History) -> int | float:
    if not history.value_log:
        raise ValidationError("value log underflow")
    return history.value_log.pop()


def _format_state(state: dict[str, int | float], variables: tuple[str, ...]) -> str:
    if not variables:
        return "<empty>"
    return " ".join(f"{name}={state[name]}" for name in variables)


def _format_assign_op(mode: AssignMode) -> str:
    if mode is AssignMode.SET:
        return ":="
    if mode is AssignMode.UPDATE_ADD:
        return "+="
    if mode is AssignMode.UPDATE_SUB:
        return "-="
    if mode is AssignMode.UPDATE_XOR:
        return "^="
    raise AssertionError(f"unexpected assignment mode: {mode}")


def _format_expr(expr: Expr) -> str:
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, ArrayRead):
        return f"{expr.array_name}[{_format_expr(expr.index)}]"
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


def _c_int_div(left: int, right: int) -> int:
    if right == 0:
        raise ZeroDivisionError("integer division by zero")
    quotient = abs(left) // abs(right)
    return quotient if (left >= 0) == (right >= 0) else -quotient


def _c_int_mod(left: int, right: int) -> int:
    if right == 0:
        raise ZeroDivisionError("integer modulo by zero")
    return left - (_c_int_div(left, right) * right)
