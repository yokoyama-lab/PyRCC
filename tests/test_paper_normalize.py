from __future__ import annotations

import os
import subprocess
from pathlib import Path

from rcc.frontend import parse_program
from rcc.paper_normalize import format_normalized_c


def test_format_normalized_c_renders_paper_core_program():
    program = parse_program(
        """
        int g = 3;

        void step(void) {
            int x;
            int y;
            x = g;
            if (x < 5) {
                y = x + 1;
            } else {
                y = x - 1;
            }
            while (x < y) {
                x = x + 1;
            }
        }
        """,
        paper_core=True,
    )

    rendered = format_normalized_c(program)

    assert (
        rendered
        == """int g = 3;

void step(void)
{
    int x;
    int y;

    x = g;
    if ((x < 5)) {
        y = (x + 1);
    } else {
        y = (x - 1);
    }
    while ((x < y)) {
        x = (x + 1);
    }
}
"""
    )


def test_paper_normalize_cli_rejects_compound_assignment_input(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            x += 1;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.paper_normalize", str(input_path)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "paper normalizer only supports '=' assignments" in result.stderr


def test_paper_normalize_cli_prints_normalized_c(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        int g = 3;

        void step(void) {
            int x;
            x = g;
            while (x < 5) {
                x = x + 1;
            }
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.paper_normalize", str(input_path)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (
        result.stdout
        == """int g = 3;

void step(void)
{
    int x;

    x = g;
    while ((x < 5)) {
        x = (x + 1);
    }
}
"""
    )


def test_paper_normalize_cli_normalizes_truthy_conditions(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            int y;
            if (x) {
                y = 1;
            }
            while (y) {
                y = y - 1;
            }
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.paper_normalize", str(input_path)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (
        result.stdout
        == """void step(void)
{
    int x;
    int y;

    if ((x != 0)) {
        y = 1;
    }
    while ((y != 0)) {
        y = (y - 1);
    }
}
"""
    )


def test_paper_normalize_cli_normalizes_simple_for_and_do_while(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            for (x = 0; x < 3; x = x + 1) {
                x = x + 1;
            }
            do {
                x = x + 1;
            } while (x < 7);
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.paper_normalize", str(input_path)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (
        result.stdout
        == """void step(void)
{
    int x;

    x = 0;
    while ((x < 3)) {
        x = (x + 1);
        x = (x + 1);
    }
    {
        x = (x + 1);
    }
    while ((x < 7)) {
        x = (x + 1);
    }
}
"""
    )


def test_paper_normalize_cli_normalizes_for_declaration_initializer(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            for (int i = 0; i < 3; i = i + 1) {
                x = x + i;
            }
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.paper_normalize", str(input_path)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (
        result.stdout
        == """void step(void)
{
    int x;
    int i;

    i = 0;
    while ((i < 3)) {
        x = (x + i);
        i = (i + 1);
    }
}
"""
    )


def test_paper_normalize_cli_preserves_alpha_renamed_block_local_output(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            x = 1;
            {
                int x;
                x = 2;
                x = x + 1;
            }
            x = x + 4;
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.paper_normalize", str(input_path)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (
        result.stdout
        == """void step(void)
{
    int x;
    int x__1;

    x = 1;
    {
        x__1 = 2;
        x__1 = (x__1 + 1);
    }
    x = (x + 4);
}
"""
    )


def test_paper_normalize_cli_rejects_loop_control_normalization(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "input.c"
    input_path.write_text(
        """
        void step(void) {
            int x;
            for (x = 0; x < 3; x = x + 1) {
                break;
            }
        }
        """,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "-m", "rcc.paper_normalize", str(input_path)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "paper normalizer does not support break statements" in result.stderr
