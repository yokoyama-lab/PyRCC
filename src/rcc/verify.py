from __future__ import annotations

import random
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .codegen_c import emit_c_bundle, runtime_header_path
from .errors import VerificationError
from .interpreter import History, execute_program, format_trace, trace_program
from .ir import Program, ScalarType
from .transform import build_forward_program, build_reverse_program


@dataclass(frozen=True)
class VerificationSummary:
    program_name: str
    trials: int
    seed: int
    init_min: int
    init_max: int
    checked_codegen: bool
    max_value_log: int
    max_branch_log: int
    max_loop_log: int


@dataclass(frozen=True)
class VerificationFailure:
    program_name: str
    trial_index: int
    heading: str
    initial_state: dict[str, int | float]
    expected: dict[str, object] | None
    actual: dict[str, object] | None
    checked_codegen: bool
    original_trace: str
    forward_trace: str
    reverse_trace: str | None = None
    codegen_observation: dict[str, dict[str, int | float]] | None = None


@dataclass
class _CompiledDriver:
    binary_path: Path
    tempdir: tempfile.TemporaryDirectory[str]

    def cleanup(self) -> None:
        self.tempdir.cleanup()


def verify_program(
    program: Program,
    *,
    trials: int = 20,
    seed: int = 0,
    init_min: int = -3,
    init_max: int = 5,
    check_codegen: bool = False,
) -> VerificationSummary:
    if trials <= 0:
        raise ValueError("verification trials must be positive")
    if init_min > init_max:
        raise ValueError("verification init range must satisfy min <= max")

    rng = random.Random(seed)
    forward = build_forward_program(program)
    reverse = build_reverse_program(program)
    compiled = _compile_driver(program) if check_codegen else None
    max_value_log = 0
    max_branch_log = 0
    max_loop_log = 0

    try:
        for trial_index in range(1, trials + 1):
            initial_state = generate_initial_state(program, rng, init_min, init_max)
            original_result = execute_program(program, initial_state=initial_state)
            forward_result = execute_program(forward, initial_state=initial_state)
            expected_forward_state = _project_state(original_result.state, program.variables)

            actual_forward_state = _project_state(forward_result.state, program.variables)
            if actual_forward_state != expected_forward_state:
                _raise_verification_failure(
                    program,
                    forward,
                    reverse,
                    heading="python forward state mismatch",
                    trial_index=trial_index,
                    initial_state=initial_state,
                    expected=expected_forward_state,
                    actual=actual_forward_state,
                    forward_state=forward_result.state,
                )

            reverse_result = execute_program(
                reverse,
                initial_state={name: forward_result.state[name] for name in reverse.state_variables if name in forward_result.state},
                history=forward_result.history,
            )
            actual_reverse_state = _project_state(reverse_result.state, program.variables)
            if actual_reverse_state != initial_state:
                _raise_verification_failure(
                    program,
                    forward,
                    reverse,
                    heading="python reverse state mismatch",
                    trial_index=trial_index,
                    initial_state=initial_state,
                    expected=initial_state,
                    actual=actual_reverse_state,
                    forward_state=forward_result.state,
                    forward_history=forward_result.history,
                )
            if reverse_result.history != History():
                _raise_verification_failure(
                    program,
                    forward,
                    reverse,
                    heading="python reverse history mismatch",
                    trial_index=trial_index,
                    initial_state=initial_state,
                    expected={"value": 0, "branch": 0, "loop": 0},
                    actual={
                        "value": len(reverse_result.history.value_log),
                        "branch": len(reverse_result.history.branch_log),
                        "loop": len(reverse_result.history.loop_log),
                    },
                    forward_state=forward_result.state,
                    forward_history=forward_result.history,
                )

            max_value_log = max(max_value_log, len(forward_result.history.value_log))
            max_branch_log = max(max_branch_log, len(forward_result.history.branch_log))
            max_loop_log = max(max_loop_log, len(forward_result.history.loop_log))

            if compiled is not None:
                actual = _run_driver(
                    compiled.binary_path,
                    tuple((decl.name, decl.scalar_type) for decl in program.user_variable_decls),
                    initial_state,
                )
                expected_forward_logs = {
                    "value": len(forward_result.history.value_log),
                    "branch": len(forward_result.history.branch_log),
                    "loop": len(forward_result.history.loop_log),
                }
                if not _states_match(actual["forward_state"], actual_forward_state):
                    _raise_verification_failure(
                        program,
                        forward,
                        reverse,
                        heading="generated C forward state mismatch",
                        trial_index=trial_index,
                        initial_state=initial_state,
                        expected=actual_forward_state,
                        actual=actual["forward_state"],
                        forward_state=forward_result.state,
                        forward_history=forward_result.history,
                        checked_codegen=True,
                        codegen_observation=actual,
                    )
                if actual["forward_logs"] != expected_forward_logs:
                    _raise_verification_failure(
                        program,
                        forward,
                        reverse,
                        heading="generated C forward log mismatch",
                        trial_index=trial_index,
                        initial_state=initial_state,
                        expected=expected_forward_logs,
                        actual=actual["forward_logs"],
                        forward_state=forward_result.state,
                        forward_history=forward_result.history,
                        checked_codegen=True,
                        codegen_observation=actual,
                    )
                if not _states_match(actual["reverse_state"], actual_reverse_state):
                    _raise_verification_failure(
                        program,
                        forward,
                        reverse,
                        heading="generated C reverse state mismatch",
                        trial_index=trial_index,
                        initial_state=initial_state,
                        expected=actual_reverse_state,
                        actual=actual["reverse_state"],
                        forward_state=forward_result.state,
                        forward_history=forward_result.history,
                        checked_codegen=True,
                        codegen_observation=actual,
                    )
                if actual["reverse_logs"] != {"value": 0, "branch": 0, "loop": 0}:
                    _raise_verification_failure(
                        program,
                        forward,
                        reverse,
                        heading="generated C reverse log mismatch",
                        trial_index=trial_index,
                        initial_state=initial_state,
                        expected={"value": 0, "branch": 0, "loop": 0},
                        actual=actual["reverse_logs"],
                        forward_state=forward_result.state,
                        forward_history=forward_result.history,
                        checked_codegen=True,
                        codegen_observation=actual,
                    )
    finally:
        if compiled is not None:
            compiled.cleanup()

    return VerificationSummary(
        program_name=program.name,
        trials=trials,
        seed=seed,
        init_min=init_min,
        init_max=init_max,
        checked_codegen=check_codegen,
        max_value_log=max_value_log,
        max_branch_log=max_branch_log,
        max_loop_log=max_loop_log,
    )


def format_verification_summary(summary: VerificationSummary) -> str:
    codegen_status = "ok" if summary.checked_codegen else "skipped"
    return "\n".join(
        [
            f"program: {summary.program_name}",
            f"trials: {summary.trials}",
            f"seed: {summary.seed}",
            f"initial_range: [{summary.init_min}, {summary.init_max}]",
            "state_projection: user_variables",
            "python_round_trip: ok",
            f"codegen_differential: {codegen_status}",
            (
                "max_forward_logs: "
                f"value={summary.max_value_log} "
                f"branch={summary.max_branch_log} "
                f"loop={summary.max_loop_log}"
            ),
        ]
    )


def verification_summary_to_dict(summary: VerificationSummary) -> dict[str, object]:
    return {
        "program_name": summary.program_name,
        "trials": summary.trials,
        "seed": summary.seed,
        "init_min": summary.init_min,
        "init_max": summary.init_max,
        "checked_codegen": summary.checked_codegen,
        "max_value_log": summary.max_value_log,
        "max_branch_log": summary.max_branch_log,
        "max_loop_log": summary.max_loop_log,
    }


def format_verification_failure(failure: VerificationFailure) -> str:
    lines = [
        f"verification failed at trial {failure.trial_index}: {failure.heading}",
        f"program: {failure.program_name}",
        f"initial_state: {failure.initial_state}",
    ]
    if failure.expected is not None:
        lines.append(f"expected: {failure.expected}")
    if failure.actual is not None:
        lines.append(f"actual: {failure.actual}")
    if failure.codegen_observation is not None:
        lines.append(f"codegen_observation: {failure.codegen_observation}")
    lines.extend(
        [
            "trace_original:",
            failure.original_trace,
            "trace_forward:",
            failure.forward_trace,
        ]
    )
    if failure.reverse_trace is not None:
        lines.extend(["trace_reverse:", failure.reverse_trace])
    return "\n".join(lines)


def verification_failure_to_dict(failure: VerificationFailure) -> dict[str, object]:
    return {
        "program_name": failure.program_name,
        "trial_index": failure.trial_index,
        "heading": failure.heading,
        "initial_state": failure.initial_state,
        "expected": failure.expected,
        "actual": failure.actual,
        "checked_codegen": failure.checked_codegen,
        "original_trace": failure.original_trace,
        "forward_trace": failure.forward_trace,
        "reverse_trace": failure.reverse_trace,
        "codegen_observation": failure.codegen_observation,
    }


def _compile_driver(program: Program) -> _CompiledDriver:
    state_name = f"{program.name.capitalize()}State"
    variable_decls = program.user_variable_decls
    variable_names = tuple(decl.name for decl in variable_decls)
    variable_types = {decl.name: decl.scalar_type for decl in variable_decls}
    init_lines = "\n".join(
        _render_arg_parse_line(name, variable_types[name], index)
        for index, name in enumerate(variable_names, start=1)
    )
    argc_expected = len(variable_names) + 1
    forward_printf = _render_state_printf("forward", variable_names, variable_types)
    reverse_printf = _render_state_printf("reverse", variable_names, variable_types)

    harness = f"""
#include <stdio.h>
#include <stdlib.h>
#include "generated.c"

int main(int argc, char** argv) {{
    {state_name} st = {{0}};
    RCCHistory hist;
    rcc_history_init(&hist);
    {program.name}_init_state(&st);
    if (argc != {argc_expected}) {{
        return 90;
    }}

{init_lines}

    {program.name}_forward(&st, &hist);
{forward_printf}

    {program.name}_reverse(&st, &hist);
{reverse_printf}

    rcc_history_free(&hist);
    return 0;
}}
"""

    tmp = tempfile.TemporaryDirectory()
    tmp_path = Path(tmp.name)
    (tmp_path / "generated.c").write_text(emit_c_bundle(program), encoding="ascii")
    (tmp_path / "rcc_runtime.h").write_text(runtime_header_path().read_text(encoding="ascii"), encoding="ascii")
    (tmp_path / "driver.c").write_text(harness, encoding="ascii")
    binary_path = tmp_path / "driver"

    compile_result = subprocess.run(
        ["cc", "-std=c11", "-Wall", "-Wextra", "-pedantic", "driver.c", "-o", "driver"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    if compile_result.returncode != 0:
        tmp.cleanup()
        raise VerificationError(compile_result.stderr.strip() or "verification C compilation failed")
    return _CompiledDriver(binary_path=binary_path, tempdir=tmp)


def _run_driver(
    binary_path: Path,
    variable_decls: tuple[tuple[str, ScalarType], ...],
    initial_state: dict[str, int | float],
) -> dict[str, dict[str, int | float]]:
    variable_names = tuple(name for name, _ in variable_decls)
    variable_types = {name: scalar_type for name, scalar_type in variable_decls}
    args = [str(binary_path)] + [str(initial_state[name]) for name in variable_names]
    run_result = subprocess.run(
        args,
        cwd=binary_path.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    if run_result.returncode != 0:
        raise VerificationError(run_result.stderr.strip() or "verification driver failed")
    lines = [line.strip() for line in run_result.stdout.splitlines() if line.strip()]
    if len(lines) != 2:
        raise VerificationError(f"verification driver produced unexpected output: {run_result.stdout!r}")
    return {
        "forward_state": _parse_state_line(lines[0], variable_names, variable_types)[0],
        "forward_logs": _parse_state_line(lines[0], variable_names, variable_types)[1],
        "reverse_state": _parse_state_line(lines[1], variable_names, variable_types)[0],
        "reverse_logs": _parse_state_line(lines[1], variable_names, variable_types)[1],
    }


def generate_initial_state(
    program: Program,
    rng: random.Random,
    init_min: int,
    init_max: int,
) -> dict[str, int | float]:
    initial_state: dict[str, int | float] = {}
    for decl in program.user_variable_decls:
        if decl.scalar_type is ScalarType.FLOAT:
            initial_state[decl.name] = round(rng.uniform(init_min, init_max), 3)
        else:
            initial_state[decl.name] = rng.randint(init_min, init_max)
    return initial_state


def _states_match(
    actual: dict[str, int | float],
    expected: dict[str, int | float],
    *,
    float_tol: float = 1e-5,
) -> bool:
    if actual.keys() != expected.keys():
        return False
    for name, expected_value in expected.items():
        actual_value = actual[name]
        if isinstance(actual_value, float) or isinstance(expected_value, float):
            if abs(float(actual_value) - float(expected_value)) > float_tol:
                return False
        elif actual_value != expected_value:
            return False
    return True


def _parse_state_line(
    line: str,
    variable_names: tuple[str, ...],
    variable_types: dict[str, ScalarType],
) -> tuple[dict[str, int | float], dict[str, int]]:
    state_part, log_part = line.split(" | ", 1)
    pieces = state_part.split()
    state: dict[str, int | float] = {}
    for item, name in zip(pieces[1:], variable_names, strict=True):
        name, raw_value = item.split("=", 1)
        if variable_types[name] in {ScalarType.FLOAT, ScalarType.DOUBLE}:
            state[name] = float(raw_value)
        else:
            state[name] = int(raw_value)
    logs: dict[str, int] = {}
    for item in log_part.split():
        name, raw_value = item.split("=", 1)
        logs[name] = int(raw_value)
    return state, logs


def _project_state(state: dict[str, int | float], names: tuple[str, ...]) -> dict[str, int | float]:
    return {name: state[name] for name in names}


def _render_state_printf(
    label: str,
    variables: tuple[str, ...],
    variable_types: dict[str, ScalarType],
) -> str:
    if not variables:
        return (
            f'    printf("{label} | value=%zu branch=%zu loop=%zu\\n", '
            "hist.value_log.size, hist.branch_log.size, hist.loop_log.size);"
        )
    format_tail = " ".join(
        f"{name}={_render_printf_spec(variable_types[name])}" for name in variables
    )
    arguments = ", ".join(_render_printf_arg(name, variable_types[name]) for name in variables)
    return (
        f'    printf("{label} {format_tail} | value=%zu branch=%zu loop=%zu\\n", '
        f"{arguments}, hist.value_log.size, hist.branch_log.size, hist.loop_log.size);"
    )


def _render_arg_parse_line(name: str, scalar_type: ScalarType, index: int) -> str:
    if scalar_type is ScalarType.INT:
        return f"    st.{name} = (int)strtol(argv[{index}], NULL, 10);"
    if scalar_type is ScalarType.CHAR:
        return f"    st.{name} = (char)strtol(argv[{index}], NULL, 10);"
    if scalar_type is ScalarType.SHORT:
        return f"    st.{name} = (short)strtol(argv[{index}], NULL, 10);"
    if scalar_type is ScalarType.LONG:
        return f"    st.{name} = (long)strtol(argv[{index}], NULL, 10);"
    if scalar_type is ScalarType.UNSIGNED_INT:
        return f"    st.{name} = (unsigned int)strtoul(argv[{index}], NULL, 10);"
    if scalar_type is ScalarType.UNSIGNED_CHAR:
        return f"    st.{name} = (unsigned char)strtoul(argv[{index}], NULL, 10);"
    if scalar_type is ScalarType.UNSIGNED_SHORT:
        return f"    st.{name} = (unsigned short)strtoul(argv[{index}], NULL, 10);"
    if scalar_type is ScalarType.UNSIGNED_LONG:
        return f"    st.{name} = (unsigned long)strtoul(argv[{index}], NULL, 10);"
    if scalar_type is ScalarType.FLOAT:
        return f"    st.{name} = strtof(argv[{index}], NULL);"
    if scalar_type is ScalarType.DOUBLE:
        return f"    st.{name} = strtod(argv[{index}], NULL);"
    raise AssertionError(f"unexpected scalar type: {scalar_type}")


def _render_printf_spec(scalar_type: ScalarType) -> str:
    if scalar_type in {ScalarType.INT, ScalarType.CHAR, ScalarType.SHORT}:
        return "%d"
    if scalar_type is ScalarType.LONG:
        return "%ld"
    if scalar_type is ScalarType.UNSIGNED_INT:
        return "%u"
    if scalar_type in {ScalarType.UNSIGNED_CHAR, ScalarType.UNSIGNED_SHORT}:
        return "%u"
    if scalar_type is ScalarType.UNSIGNED_LONG:
        return "%lu"
    if scalar_type in {ScalarType.FLOAT, ScalarType.DOUBLE}:
        return "%.9g"
    raise AssertionError(f"unexpected scalar type: {scalar_type}")


def _render_printf_arg(name: str, scalar_type: ScalarType) -> str:
    if scalar_type in {ScalarType.UNSIGNED_CHAR, ScalarType.UNSIGNED_SHORT}:
        return f"(unsigned int)st.{name}"
    return f"st.{name}"


def _raise_verification_failure(
    program: Program,
    forward: Program,
    reverse: Program,
    *,
    heading: str,
    trial_index: int,
    initial_state: dict[str, int | float],
    expected: dict[str, object] | None,
    actual: dict[str, object] | None,
    forward_state: dict[str, int | float] | None = None,
    forward_history: History | None = None,
    checked_codegen: bool = False,
    codegen_observation: dict[str, dict[str, int | float]] | None = None,
) -> None:
    failure = VerificationFailure(
        program_name=program.name,
        trial_index=trial_index,
        heading=heading,
        initial_state=dict(initial_state),
        expected=expected,
        actual=actual,
        checked_codegen=checked_codegen,
        original_trace=_safe_trace(program, initial_state=initial_state),
        forward_trace=_safe_trace(forward, initial_state=initial_state),
        reverse_trace=(
            _safe_trace(reverse, initial_state=forward_state, history=forward_history)
            if forward_state is not None and forward_history is not None
            else None
        ),
        codegen_observation=codegen_observation,
    )
    raise VerificationError(format_verification_failure(failure), failure=failure)


def _safe_trace(
    program: Program,
    *,
    initial_state: dict[str, int | float] | None = None,
    history: History | None = None,
) -> str:
    try:
        return format_trace(trace_program(program, initial_state=initial_state, history=history))
    except Exception as exc:
        return f"<trace unavailable: {exc}>"
