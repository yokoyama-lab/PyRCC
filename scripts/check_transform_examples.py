from __future__ import annotations

import argparse
import difflib
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples" / "transform-elements"
MANIFEST_PATH = EXAMPLES_DIR / "manifest.json"


@dataclass(frozen=True)
class ExampleSpec:
    name: str
    description: str
    init: dict[str, int]
    paper_core: bool = False

    @property
    def source_path(self) -> Path:
        return EXAMPLES_DIR / f"{self.name}.c"

    @property
    def generated_path(self) -> Path:
        return EXAMPLES_DIR / f"{self.name}.generated.c"

    @property
    def report_path(self) -> Path:
        return EXAMPLES_DIR / f"{self.name}.report.json"

    @property
    def output_path(self) -> Path:
        return EXAMPLES_DIR / f"{self.name}.out"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refresh or verify checked-in RCC transform examples.")
    parser.add_argument(
        "--mode",
        choices=("check", "refresh"),
        default="check",
        help="check against checked-in artifacts or refresh them from the current compiler",
    )
    args = parser.parse_args(argv)

    specs = load_specs()
    if args.mode == "refresh":
        for spec in specs:
            refresh_example(spec)
        print(f"refreshed {len(specs)} transform examples")
        return 0

    failures: list[str] = []
    for spec in specs:
        failures.extend(check_example(spec))
    if failures:
        for failure in failures:
            print(failure, file=sys.stderr)
        return 1
    print(f"verified {len(specs)} transform examples")
    return 0


def load_specs() -> list[ExampleSpec]:
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    specs: list[ExampleSpec] = []
    for item in payload["examples"]:
        specs.append(
            ExampleSpec(
                name=item["name"],
                description=item["description"],
                init={name: int(value) for name, value in item.get("init", {}).items()},
                paper_core=bool(item.get("paper_core", False)),
            )
        )
    return specs


def refresh_example(spec: ExampleSpec) -> None:
    actual = _collect_artifacts(spec)
    spec.generated_path.write_text(actual["generated"], encoding="ascii")
    spec.report_path.write_text(f"{json.dumps(actual['report'], indent=2)}\n", encoding="utf-8")
    spec.output_path.write_text(actual["output"], encoding="ascii")


def check_example(spec: ExampleSpec) -> list[str]:
    actual = _collect_artifacts(spec)
    failures: list[str] = []

    expected_generated = spec.generated_path.read_text(encoding="ascii")
    if actual["generated"] != expected_generated:
        failures.append(_format_text_failure(spec.generated_path, expected_generated, actual["generated"]))

    expected_report = json.loads(spec.report_path.read_text(encoding="utf-8"))
    if actual["report"] != expected_report:
        failures.append(_format_json_failure(spec.report_path, expected_report, actual["report"]))

    expected_output = spec.output_path.read_text(encoding="ascii")
    if actual["output"] != expected_output:
        failures.append(_format_text_failure(spec.output_path, expected_output, actual["output"]))

    return failures


def _collect_artifacts(spec: ExampleSpec) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_generated = Path(tmp) / f"{spec.name}.generated.c"
        _run_cli(_with_mode_flag(spec, [str(spec.source_path), "-o", str(tmp_generated)]))
        generated = tmp_generated.read_text(encoding="ascii")

    report_result = _run_cli(_with_mode_flag(spec, [str(spec.source_path), "--report-json"]))
    report = json.loads(report_result.stdout)

    compile_args = _with_mode_flag(spec, [str(spec.source_path), "--compile-run"])
    compile_args.extend(_render_init_args(spec.init))
    output = _run_cli(compile_args).stdout
    return {
        "generated": generated,
        "report": report,
        "output": output,
    }


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-m", "rcc.cli", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"rcc.cli failed for arguments {args}: {result.stderr.strip()}")
    return result


def _render_init_args(init: dict[str, int]) -> list[str]:
    if not init:
        return []
    ordered = ",".join(f"{name}={value}" for name, value in sorted(init.items()))
    return ["--init", ordered]


def _with_mode_flag(spec: ExampleSpec, args: list[str]) -> list[str]:
    if not spec.paper_core:
        return args
    return [*args, "--paper-core"]


def _format_text_failure(path: Path, expected: str, actual: str) -> str:
    diff = "".join(
        difflib.unified_diff(
            expected.splitlines(keepends=True),
            actual.splitlines(keepends=True),
            fromfile=f"expected:{path.name}",
            tofile=f"actual:{path.name}",
        )
    )
    return f"{path}: artifact mismatch\n{diff}"


def _format_json_failure(path: Path, expected: object, actual: object) -> str:
    expected_text = json.dumps(expected, indent=2, sort_keys=True).splitlines(keepends=True)
    actual_text = json.dumps(actual, indent=2, sort_keys=True).splitlines(keepends=True)
    diff = "".join(
        difflib.unified_diff(
            expected_text,
            actual_text,
            fromfile=f"expected:{path.name}",
            tofile=f"actual:{path.name}",
        )
    )
    return f"{path}: artifact mismatch\n{diff}"


if __name__ == "__main__":
    raise SystemExit(main())
