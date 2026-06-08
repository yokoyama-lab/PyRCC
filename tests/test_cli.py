from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


def test_cli_writes_generated_c_and_runtime(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    output_path = tmp_path / "out" / "generated.c"
    header_path = tmp_path / "out" / "generated.h"
    runtime_dir = tmp_path / "runtime"

    input_path.write_text(
        """
        void step(void) {
            int x;
            x = 1;
            if (x == 1) {
                x = x + 1;
            }
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "-o",
            str(output_path),
            "--header-out",
            str(header_path),
            "--runtime-dir",
            str(runtime_dir),
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert output_path.exists()
    assert header_path.exists()
    assert (runtime_dir / "rcc_runtime.h").exists()
    generated = output_path.read_text(encoding="ascii")
    header = header_path.read_text(encoding="ascii")
    assert '#include "generated.h"' in generated
    assert "typedef struct StepState {" not in generated
    assert "void step_forward(" in generated
    assert "void step_reverse(" in generated
    assert '#include "rcc_runtime.h"' in header
    assert "typedef struct StepState {" in header
    assert "void step_forward(StepState *st, RCCHistory *hist);" in header


def test_cli_defaults_to_stdout(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            x = 0;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.cli", str(input_path)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert '#include "rcc_runtime.h"' in result.stdout
    assert "typedef struct StepState {" in result.stdout


def test_cli_compile_run_executes_forward_and_reverse(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            int y;
            x = 1;
            y = 2;
            while (x < 3) {
                y = y + x;
                x = x + 1;
            }
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.cli", str(input_path), "--compile-run"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "after_forward x=3 y=5" in result.stdout
    assert "history_forward value=2 branch=0 loop=1" in result.stdout
    assert "after_reverse x=0 y=0" in result.stdout
    assert "history_reverse value=0 branch=0 loop=0" in result.stdout


def test_cli_compile_run_uses_global_initializer_defaults(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        int g = 3;

        void step(void) {
            int x;
            x = g;
            g = g + 1;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.cli", str(input_path), "--compile-run"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "after_forward g=4 x=3" in result.stdout
    assert "history_forward value=1 branch=0 loop=0" in result.stdout
    assert "after_reverse g=3 x=0" in result.stdout
    assert "history_reverse value=0 branch=0 loop=0" in result.stdout


def test_cli_can_dump_ir_views(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            x = 1;
            if (x == 1) {
                x = x + 2;
            }
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--dump-ir",
            "--dump-forward-ir",
            "--dump-reverse-ir",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== core_ir ==" in result.stdout
    assert "== forward_ir ==" in result.stdout
    assert "== reverse_ir ==" in result.stdout
    assert "save_value x" in result.stdout
    assert "if_from_log {" in result.stdout


def test_cli_can_emit_human_report(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x = 1;
            if (x) {
                int x = 2;
                x++;
            }
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.cli", str(input_path), "--report"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== report ==" in result.stdout
    assert "variable_lowering" in result.stdout
    assert "assignment_classification" in result.stdout
    assert "control_history" in result.stdout
    assert "x -> x__1 [block_local] alpha_renamed=yes" in result.stdout
    assert '#include "rcc_runtime.h"' not in result.stdout


def test_cli_can_emit_json_report(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            x *= 2;
            while (x) {
                x--;
            }
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.cli", str(input_path), "--report-json"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["summary"]["logged_assignment_count"] == 1
    assert payload["summary"]["loop_site_count"] == 1
    assert payload["assignments"][0]["classification"] == "logged_assignment"
    assert payload["control_sites"][0]["history"] == "loop_log"


def test_cli_can_verify_paper_core_program(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        int g = 1;

        void step(void) {
            int x;
            int y;
            x = g;
            while (x < 4) {
                if (y < 2) {
                    y = y + 1;
                }
                x = x + 1;
            }
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--paper-core",
            "--verify",
            "--trials",
            "3",
            "--seed",
            "7",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "python_round_trip: ok" in result.stdout


def test_cli_rejects_extension_syntax_in_paper_core_mode(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            for (x = 0; x < 3; x = x + 1) {
                x = x + 1;
            }
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.cli", str(input_path), "--paper-core", "--dump-ir"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "paper-core mode does not support For" in result.stderr


def test_cli_can_run_python_verification(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            int y;
            if (x < y) {
                x += y;
            } else {
                y = 0;
            }
            while (x < 3) {
                x++;
            }
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify",
            "--trials",
            "6",
            "--seed",
            "17",
            "--init-min",
            "-2",
            "--init-max",
            "4",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "trials: 6" in result.stdout
    assert "seed: 17" in result.stdout
    assert "state_projection: user_variables" in result.stdout
    assert "python_round_trip: ok" in result.stdout
    assert "codegen_differential: skipped" in result.stdout
    assert '#include "rcc_runtime.h"' not in result.stdout


def test_cli_can_run_codegen_verification(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            int y;
            do {
                y += x;
                x++;
            } while (x < 3 && y < 8);
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-codegen",
            "--trials",
            "4",
            "--seed",
            "9",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "codegen_differential: ok" in result.stdout


def test_cli_verifies_forward_and_reverse_from_c_input(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        int g = 2;

        void step(int x) {
            int y;
            y = x + g;
            if (y > 0) {
                g = g + y;
            } else {
                g = 0;
            }
            while (x < 3) {
                y += x;
                x++;
            }
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-codegen",
            "--trials",
            "5",
            "--seed",
            "11",
            "--init-min",
            "-1",
            "--init-max",
            "3",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "python_round_trip: ok" in result.stdout
    assert "codegen_differential: ok" in result.stdout
    assert "program: step" in result.stdout


def test_cli_can_run_codegen_verification_with_float_input(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        float g = 1.5;

        float step(float x) {
            float y;
            y = x + g;
            if (y > 3.0) {
                y = y / 2.0;
            }
            return y;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-codegen",
            "--trials",
            "4",
            "--seed",
            "7",
            "--init-min",
            "0",
            "--init-max",
            "3",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "python_round_trip: ok" in result.stdout
    assert "codegen_differential: ok" in result.stdout
    assert "program: step" in result.stdout


def test_cli_can_run_codegen_verification_with_unsigned_input(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        unsigned int g = 1;

        unsigned int step(unsigned int x) {
            unsigned int y;
            y = x + g;
            if (y < 3U) {
                y += 2u;
            }
            while (x < 2U) {
                y += x;
                x++;
            }
            return y;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-codegen",
            "--trials",
            "4",
            "--seed",
            "19",
            "--init-min",
            "0",
            "--init-max",
            "3",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "python_round_trip: ok" in result.stdout
    assert "codegen_differential: ok" in result.stdout
    assert "program: step" in result.stdout


def test_cli_can_run_codegen_verification_with_unsigned_long_input(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        unsigned long g = 1UL;

        unsigned long step(unsigned long x) {
            unsigned char c;
            unsigned short s;
            c = 1;
            s = 2;
            if (x < 3UL) {
                x += s;
            }
            while (c < 3) {
                x += c;
                c++;
            }
            return x + g;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-codegen",
            "--trials",
            "4",
            "--seed",
            "23",
            "--init-min",
            "0",
            "--init-max",
            "3",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "python_round_trip: ok" in result.stdout
    assert "codegen_differential: ok" in result.stdout
    assert "program: step" in result.stdout


def test_cli_can_run_codegen_verification_with_local_vla(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        int step(int n) {
            int a[n];
            int i;
            int total;
            i = 0;
            total = 0;
            while (i < n) {
                a[i] = i + 1;
                total += a[i];
                i++;
            }
            return total;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-codegen",
            "--trials",
            "4",
            "--seed",
            "29",
            "--init-min",
            "1",
            "--init-max",
            "4",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "python_round_trip: ok" in result.stdout
    assert "codegen_differential: ok" in result.stdout
    assert "program: step" in result.stdout


def test_cli_can_run_codegen_verification_with_vla_inside_called_helper(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        int helper(int n) {
            int a[n];
            int i;
            int total;
            i = 0;
            total = 0;
            while (i < n) {
                a[i] = i + 1;
                total += a[i];
                i++;
            }
            return total;
        }

        int step(int n) {
            return helper(n);
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-codegen",
            "--trials",
            "4",
            "--seed",
            "31",
            "--init-min",
            "1",
            "--init-max",
            "4",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "python_round_trip: ok" in result.stdout
    assert "codegen_differential: ok" in result.stdout
    assert "program: step" in result.stdout


def test_cli_can_run_codegen_verification_with_vla_in_for_init_decl(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        int step(int n) {
            int i;
            int total;
            total = 0;
            for (int a[n]; total < n; total++) {
                a[total] = total + 1;
                i = a[total];
            }
            return i;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-codegen",
            "--trials",
            "4",
            "--seed",
            "37",
            "--init-min",
            "1",
            "--init-max",
            "4",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "python_round_trip: ok" in result.stdout
    assert "codegen_differential: ok" in result.stdout
    assert "program: step" in result.stdout


def test_cli_can_run_codegen_verification_with_vla_initializer(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        int step(int n) {
            int a[n] = {1, 2};
            int x;
            x = a[1];
            return x;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-codegen",
            "--trials",
            "4",
            "--seed",
            "37",
            "--init-min",
            "2",
            "--init-max",
            "4",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "python_round_trip: ok" in result.stdout
    assert "codegen_differential: ok" in result.stdout
    assert "program: step" in result.stdout


def test_cli_can_run_codegen_verification_with_minimal_double_pointer_alias(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            int y;
            int *p;
            int **pp;
            p = &x;
            pp = &p;
            **pp = 1;
            y = **pp;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-codegen",
            "--trials",
            "3",
            "--seed",
            "47",
            "--init-min",
            "0",
            "--init-max",
            "0",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "python_round_trip: ok" in result.stdout
    assert "codegen_differential: ok" in result.stdout
    assert "program: step" in result.stdout


def test_cli_can_run_codegen_verification_with_minimal_backward_goto_loop_shape(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            int y;
            x = 0;
            y = 0;
            loop:
            y = y + 1;
            if (y == 3) { goto done; }
            goto loop;
            done:
            x = y;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-codegen",
            "--trials",
            "3",
            "--seed",
            "53",
            "--init-min",
            "0",
            "--init-max",
            "0",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "python_round_trip: ok" in result.stdout
    assert "codegen_differential: ok" in result.stdout
    assert "program: step" in result.stdout


def test_cli_can_run_codegen_verification_with_pointer_array_input(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int a[2] = {1, 2};
            int *p;
            int x;
            p = &a[1];
            x = *p;
            *p = x + 3;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-codegen",
            "--trials",
            "4",
            "--seed",
            "23",
            "--init-min",
            "0",
            "--init-max",
            "0",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "python_round_trip: ok" in result.stdout
    assert "codegen_differential: ok" in result.stdout
    assert "program: step" in result.stdout


def test_cli_can_run_codegen_verification_with_direct_self_recursion(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        int count_down(int x) {
            if (x == 0) {
                return 0;
            }
            return count_down(x - 1) + 1;
        }

        void step(void) {
            int y;
            y = count_down(3);
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-codegen",
            "--trials",
            "3",
            "--seed",
            "29",
            "--init-min",
            "0",
            "--init-max",
            "0",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "python_round_trip: ok" in result.stdout
    assert "codegen_differential: ok" in result.stdout
    assert "program: step" in result.stdout


def test_cli_can_run_codegen_verification_with_multi_arg_direct_self_recursion(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        int count_down_from(int x, int base) {
            if (x == 0) {
                return base;
            }
            return count_down_from(x - 1, base) + 1;
        }

        void step(void) {
            int y;
            y = count_down_from(3, 2);
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-codegen",
            "--trials",
            "3",
            "--seed",
            "31",
            "--init-min",
            "0",
            "--init-max",
            "0",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "python_round_trip: ok" in result.stdout
    assert "codegen_differential: ok" in result.stdout
    assert "program: step" in result.stdout


def test_cli_can_run_codegen_verification_with_nested_recursive_helper_call(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        int count_down(int x) {
            if (x == 0) {
                return 0;
            }
            return count_down(x - 1) + 1;
        }

        int bump(int x) {
            return x + 2;
        }

        void step(void) {
            int y;
            y = bump(count_down(3));
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-codegen",
            "--trials",
            "3",
            "--seed",
            "37",
            "--init-min",
            "0",
            "--init-max",
            "0",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "python_round_trip: ok" in result.stdout
    assert "codegen_differential: ok" in result.stdout
    assert "program: step" in result.stdout


def test_cli_can_run_codegen_verification_with_tail_mutual_recursive_helper_call(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        int f(int x) {
            if (x == 0) {
                return 0;
            }
            return g(x - 1);
        }

        int g(int x) {
            if (x == 0) {
                return 1;
            }
            return f(x - 1);
        }

        void step(void) {
            int y;
            y = f(3);
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-codegen",
            "--trials",
            "4",
            "--seed",
            "41",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "python_round_trip: ok" in result.stdout
    assert "codegen_differential: ok" in result.stdout
    assert "program: step" in result.stdout


def test_cli_can_run_codegen_verification_with_recursive_pre_statements(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        int count_down_pre_steps(int x, int step) {
            int next_x;
            int addend;
            if (x == 0) {
                return 0;
            }
            next_x = x - 1;
            step = step + 1;
            addend = step + 1;
            return count_down_pre_steps(next_x, step) + addend;
        }

        void step(void) {
            int y;
            y = count_down_pre_steps(2, 1);
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-codegen",
            "--trials",
            "3",
            "--seed",
            "41",
            "--init-min",
            "0",
            "--init-max",
            "0",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "python_round_trip: ok" in result.stdout
    assert "codegen_differential: ok" in result.stdout
    assert "program: step" in result.stdout


def test_cli_can_run_codegen_verification_with_recursive_helper_plus_other_helper(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        int bump(int x) {
            return x + 1;
        }

        int count_mix(int x) {
            if (x == 0) {
                return 0;
            }
            return count_mix(x - 1) + bump(x);
        }

        void step(void) {
            int y;
            y = count_mix(3);
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-codegen",
            "--trials",
            "3",
            "--seed",
            "43",
            "--init-min",
            "0",
            "--init-max",
            "0",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== verify ==" in result.stdout
    assert "python_round_trip: ok" in result.stdout
    assert "codegen_differential: ok" in result.stdout
    assert "program: step" in result.stdout


def test_cli_can_write_verification_report_json(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    report_path = tmp_path / "verify.json"
    input_path.write_text(
        """
        void step(void) {
            int x;
            int y;
            if (x < y) {
                x += y;
            } else {
                y = 0;
            }
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify",
            "--trials",
            "4",
            "--seed",
            "3",
            "--verify-report-out",
            str(report_path),
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["status"] == "ok"
    assert payload["summary"]["program_name"] == "step"
    assert payload["summary"]["trials"] == 4


def test_cli_can_emit_execution_trace(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            int y;
            if (x < 1) {
                y = 4;
            } else {
                y = 0;
            }
            while (x < 2) {
                x++;
            }
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--trace",
            "--init",
            "x=0,y=0",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "== trace_original ==" in result.stdout
    assert "== trace_forward ==" in result.stdout
    assert "== trace_reverse ==" in result.stdout
    assert "push_branch 1" in result.stdout
    assert "while_from_log pop __rcc_loop_count -> 2" in result.stdout
    assert "final_logs value=0 branch=0 loop=0" in result.stdout


def test_cli_can_emit_trace_json(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            x = 1;
            while (x < 3) {
                x++;
            }
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--trace-json",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["program_name"] == "step"
    assert payload["initial_state"] == {"x": 0}
    assert payload["original"]["final_state"] == {"x": 3}
    assert payload["forward"]["program_name"] == "step_forward"
    assert payload["reverse"]["final_logs"] == {"value": 0, "branch": 0, "loop": 0}


def test_cli_rejects_report_json_with_other_stdout_modes(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            x = 1;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.cli", str(input_path), "--report-json", "--dump-ir"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "--report-json cannot be combined with --dump-ir" in result.stderr


def test_cli_rejects_trace_json_with_trace(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            x = 1;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.cli", str(input_path), "--trace-json", "--trace"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "--trace-json cannot be combined with --trace" in result.stderr


def test_cli_rejects_verify_report_out_without_verify(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    report_path = tmp_path / "verify.json"
    input_path.write_text(
        """
        void step(void) {
            int x;
            x = 1;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--verify-report-out",
            str(report_path),
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "--verify-report-out requires --verify or --verify-codegen" in result.stderr


def test_cli_rejects_report_json_with_trace(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            x = 1;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.cli", str(input_path), "--report-json", "--trace"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "--report-json cannot be combined with --trace" in result.stderr


def test_cli_rejects_report_json_with_verify_modes(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            x = 1;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.cli", str(input_path), "--report-json", "--verify"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "--report-json cannot be combined with --verify" in result.stderr


def test_cli_compile_run_accepts_init_state(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            int y;
            if (x < y) {
                x = x + y;
            } else {
                y = 0;
            }
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(input_path),
            "--compile-run",
            "--init",
            "x=2,y=5",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "after_forward x=7 y=5" in result.stdout
    assert "history_forward value=0 branch=1 loop=0" in result.stdout
    assert "after_reverse x=2 y=5" in result.stdout


def test_cli_reports_parse_errors_cleanly(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            y = x + 1;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.cli", str(input_path)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "rcc: error:" in result.stderr
    assert "use of undeclared variable: y" in result.stderr


def test_cli_writes_failure_counterexample_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from rcc import cli
    from rcc import VerificationError
    from rcc.verify import VerificationFailure

    input_path = tmp_path / "input.c"
    report_path = tmp_path / "verify.json"
    input_path.write_text(
        """
        void step(void) {
            int x;
            x = 1;
        }
        """,
        encoding="utf-8",
    )

    failure = VerificationFailure(
        program_name="step",
        trial_index=2,
        heading="python reverse state mismatch",
        initial_state={"x": 0},
        expected={"x": 0},
        actual={"x": 1},
        checked_codegen=False,
        original_trace="program step",
        forward_trace="program step_forward",
        reverse_trace="program step_reverse",
    )

    def raise_failure(*args, **kwargs):
        raise VerificationError("forced verification failure", failure=failure)

    monkeypatch.setattr(cli, "verify_program", raise_failure)

    with pytest.raises(SystemExit) as excinfo:
        cli.main([str(input_path), "--verify", "--verify-report-out", str(report_path)])

    assert excinfo.value.code == 2
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["failure"]["heading"] == "python reverse state mismatch"
    assert payload["failure"]["trial_index"] == 2


def test_cli_float_comparison_codegen(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    output_path = tmp_path / "generated.c"

    input_path.write_text(
        """
        float x;
        int r;

        void step(void) {
            if (x < 2.0) {
                r = 1;
            } else {
                r = 0;
            }
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.cli", str(input_path), "-o", str(output_path)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert output_path.exists()
    generated = output_path.read_text(encoding="ascii")
    assert "step_forward" in generated
    assert "step_reverse" in generated
    assert "<" in generated
