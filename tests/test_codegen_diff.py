from __future__ import annotations

import random
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from rcc import build_forward_program, build_reverse_program, emit_c_bundle, execute_program, parse_program, runtime_header_path


@dataclass
class _CompiledDriver:
    binary_path: Path
    tempdir: tempfile.TemporaryDirectory[str]


def test_codegen_matches_python_for_random_if_and_while_states():
    _assert_codegen_matches_python(
        """
        void step(void) {
            int x;
            int y;
            while (x < 3) {
                if (y > 0) {
                    y = y - 1;
                } else {
                    y = 0;
                }
                x = x + 1;
            }
        }
        """,
        seed=101,
        trials=20,
    )


def test_codegen_matches_python_for_random_shadowing_states():
    _assert_codegen_matches_python(
        """
        void step(void) {
            int x;
            x = x + 1;
            {
                int x;
                x = 2;
                while (x < 4) {
                    x = x + 1;
                }
            }
            if (x > 3) {
                x = 0;
            } else {
                x = x + 2;
            }
        }
        """,
        seed=211,
        trials=20,
    )


def test_codegen_matches_python_for_random_normalized_for_and_truthy_states():
    _assert_codegen_matches_python(
        """
        void step(void) {
            int x;
            int y;
            for (int i = 0; i < 2; i++) {
                x += i;
            }
            while (y) {
                if (y > 0) {
                    y--;
                } else {
                    y++;
                }
            }
            if (x) {
                x *= 2;
            }
        }
        """,
        seed=307,
        trials=20,
    )


def test_codegen_matches_python_for_random_compound_condition_states():
    _assert_codegen_matches_python(
        """
        void step(void) {
            int x;
            int y;
            int z;
            if (x && !(y == 0 || z < x)) {
                y += x;
            } else {
                z = 0;
            }
            while ((x < 2 && y) || !z) {
                x++;
                if (x > 3 || !y) {
                    y = 0;
                    z = 1;
                } else {
                    y--;
                }
            }
        }
        """,
        seed=401,
        trials=20,
    )


def test_codegen_matches_python_for_random_do_while_states():
    _assert_codegen_matches_python(
        """
        void step(void) {
            int x;
            int y;
            do {
                y += x;
                x++;
            } while (x < 3 && y < 8);
            if (y) {
                y--;
            }
        }
        """,
        seed=503,
        trials=20,
    )


def test_codegen_matches_python_for_random_multi_expression_for_states():
    _assert_codegen_matches_python(
        """
        void step(void) {
            int i;
            int j;
            int x;
            int y;
            for (i = 0, j = 1; i < 3 && j < 7; i++, j += 2) {
                x += i;
                y += j;
            }
            if (x < y) {
                x += y;
            } else {
                y = 0;
            }
        }
        """,
        seed=607,
        trials=20,
    )


def test_codegen_matches_python_for_random_boolean_rhs_states():
    _assert_codegen_matches_python(
        """
        void step(void) {
            int x;
            int y;
            int z;
            x = y < z;
            y = !(x == 0) || z;
            z += x && (y < 3);
            if (y) {
                x += z < 5;
            } else {
                y = x || z;
            }
        }
        """,
        seed=701,
        trials=20,
    )


def test_codegen_matches_python_for_random_ternary_expression_states():
    _assert_codegen_matches_python(
        """
        void step(void) {
            int x;
            int y;
            int z;
            x = y ? z : 3;
            y = x < z ? x + 1 : z - 1;
            z += x ? y : 0;
            if (x ? y : z) {
                x = y ? z : x;
            } else {
                y = 0;
            }
        }
        """,
        seed=809,
        trials=20,
    )


def test_codegen_matches_python_for_random_prefix_effect_expression_states():
    _assert_codegen_matches_python(
        """
        void step(void) {
            int x;
            int y;
            int z;
            y = ++x + z;
            if (++x && y) {
                z = x + y;
            } else {
                z = 0;
            }
        }
        """,
        seed=911,
        trials=20,
    )


def test_codegen_matches_python_for_random_prefix_effect_loop_condition_states():
    _assert_codegen_matches_python(
        """
        void step(void) {
            int i;
            int x;
            int y;
            while (++x < 3) {
                y += x;
            }
            do {
                y += 1;
            } while (++x < 5);
            for (i = 0; ++x < 8; i++) {
                y += i;
            }
        }
        """,
        seed=977,
        trials=20,
    )


def test_codegen_matches_python_for_random_assignment_expression_states():
    _assert_codegen_matches_python(
        """
        void step(void) {
            int x;
            int y;
            int z;
            y = (x = z + 1) + 2;
            if (x = y) {
                z += x;
            } else {
                z = 0;
            }
        }
        """,
        seed=1031,
        trials=20,
    )


def test_codegen_matches_python_for_random_postfix_expression_states():
    _assert_codegen_matches_python(
        """
        void step(void) {
            int x;
            int y;
            int z = x++ + 1;
            y = x++ + z;
            z += y--;
        }
        """,
        seed=1103,
        trials=20,
    )


def _assert_codegen_matches_python(source: str, *, seed: int, trials: int) -> None:
    rng = random.Random(seed)
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)
    compiled = _compile_driver(core)

    for _ in range(trials):
        initial_state = {name: rng.randint(-3, 5) for name in core.variables}

        expected_forward = execute_program(forward, initial_state=initial_state)
        expected_reverse = execute_program(
            reverse,
            initial_state=expected_forward.state,
            history=expected_forward.history,
        )
        actual = _run_driver(compiled.binary_path, core.variables, initial_state)

        assert actual["forward_state"] == _project_state(expected_forward.state, core.variables)
        assert actual["forward_logs"] == {
            "value": len(expected_forward.history.value_log),
            "branch": len(expected_forward.history.branch_log),
            "loop": len(expected_forward.history.loop_log),
        }
        assert actual["reverse_state"] == _project_state(expected_reverse.state, core.variables)
        assert actual["reverse_logs"] == {"value": 0, "branch": 0, "loop": 0}


def _compile_driver(program) -> _CompiledDriver:
    state_name = f"{program.name.capitalize()}State"
    variable_names = program.variables
    init_lines = "\n".join(
        f"    st.{name} = atoi(argv[{index}]);"
        for index, name in enumerate(variable_names, start=1)
    )
    state_format = " ".join(f"{name}=%d" for name in variable_names)
    state_args = ", ".join(f"st.{name}" for name in variable_names)
    argc_expected = len(variable_names) + 1

    harness = f"""
#include <stdio.h>
#include <stdlib.h>
#include "generated.c"

int main(int argc, char** argv) {{
    {state_name} st = {{0}};
    RCCHistory hist;
    rcc_history_init(&hist);
    if (argc != {argc_expected}) {{
        return 90;
    }}

{init_lines}

    {program.name}_forward(&st, &hist);
    printf("forward {state_format} | value=%zu branch=%zu loop=%zu\\n", {state_args}, hist.value_log.size, hist.branch_log.size, hist.loop_log.size);

    {program.name}_reverse(&st, &hist);
    printf("reverse {state_format} | value=%zu branch=%zu loop=%zu\\n", {state_args}, hist.value_log.size, hist.branch_log.size, hist.loop_log.size);

    rcc_history_free(&hist);
    return 0;
}}
"""

    tmp = tempfile.TemporaryDirectory()
    tmp_path = Path(tmp.name)
    c_source = emit_c_bundle(program)
    (tmp_path / "generated.c").write_text(c_source, encoding="ascii")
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
    assert compile_result.returncode == 0, compile_result.stderr

    # Keep the tempdir alive by attaching it to the returned path.
    return _CompiledDriver(binary_path=binary_path, tempdir=tmp)


def _run_driver(binary_path: Path, variable_names: tuple[str, ...], initial_state: dict[str, int]) -> dict[str, dict[str, int]]:
    args = [str(binary_path)] + [str(initial_state[name]) for name in variable_names]
    run_result = subprocess.run(
        args,
        cwd=binary_path.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_result.returncode == 0, run_result.stderr
    lines = [line.strip() for line in run_result.stdout.splitlines() if line.strip()]
    assert len(lines) == 2
    return {
        "forward_state": _parse_state_line(lines[0], variable_names)[0],
        "forward_logs": _parse_state_line(lines[0], variable_names)[1],
        "reverse_state": _parse_state_line(lines[1], variable_names)[0],
        "reverse_logs": _parse_state_line(lines[1], variable_names)[1],
    }


def _parse_state_line(line: str, variable_names: tuple[str, ...]) -> tuple[dict[str, int], dict[str, int]]:
    state_part, log_part = line.split(" | ", 1)
    pieces = state_part.split()
    state = {}
    for item in pieces[1:]:
        name, raw_value = item.split("=", 1)
        state[name] = int(raw_value)
    logs = {}
    for item in log_part.split():
        name, raw_value = item.split("=", 1)
        logs[name] = int(raw_value)
    return state, logs


def _project_state(state: dict[str, int], names: tuple[str, ...]) -> dict[str, int]:
    return {name: state[name] for name in names}
