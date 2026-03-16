from __future__ import annotations

import os
import subprocess
from pathlib import Path


def test_checked_in_sample_output_matches_compile_run(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    sample_path = repo_root / "examples" / "sample.c"
    generated_path = repo_root / "examples" / "sample.generated.c"
    output_path = repo_root / "examples" / "sample.out"
    fresh_generated_path = tmp_path / "sample.generated.c"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        [
            "./.venv/bin/python",
            "-m",
            "rcc.cli",
            str(sample_path),
            "-o",
            str(fresh_generated_path),
            "--compile-run",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == output_path.read_text(encoding="ascii")
    assert fresh_generated_path.read_text(encoding="ascii") == generated_path.read_text(encoding="ascii")


def test_transform_element_artifacts_match_script_check():
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    result = subprocess.run(
        ["./.venv/bin/python", "scripts/check_transform_examples.py", "--mode", "check"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "verified 19 transform examples" in result.stdout
