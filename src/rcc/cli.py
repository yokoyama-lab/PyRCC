from __future__ import annotations

import argparse
import json
import subprocess
import shutil
import sys
import tempfile
from pathlib import Path

from .codegen_c import emit_c_bundle, emit_c_header, emit_c_source, runtime_header_path
from .dead_history import analyze_dead_history, format_elimination_result
from .entropy_analysis import analyze_entropy, format_entropy_report
from .errors import RCCError, VerificationError
from .frontend import parse_program
from .history_sites import enumerate_history_sites
from .interpreter import format_trace, trace_program, trace_to_dict
from .pretty_ir import format_program
from .report import build_report, format_report, report_to_dict
from .transform import build_forward_program, build_reverse_program
from .verify import (
    format_verification_summary,
    verification_failure_to_dict,
    verification_summary_to_dict,
    verify_program,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate canonical RCC forward/reverse C code.")
    parser.add_argument("input", type=Path, help="input C file")
    parser.add_argument("-o", "--output", type=Path, help="output C file, defaults to stdout")
    parser.add_argument("--header-out", type=Path, help="output C header file")
    parser.add_argument(
        "--runtime-dir",
        type=Path,
        help="directory where rcc_runtime.h will be copied",
    )
    parser.add_argument(
        "--compile-run",
        action="store_true",
        help="compile generated C and run forward/reverse once from a zero-initialized state",
    )
    parser.add_argument(
        "--init",
        action="append",
        default=[],
        metavar="NAME=VALUE[,NAME=VALUE...]",
        help="initial state for --compile-run, for example --init x=3,y=1",
    )
    parser.add_argument("--verify", action="store_true", help="run randomized forward/reverse verification in Python")
    parser.add_argument(
        "--verify-codegen",
        action="store_true",
        help="also compare generated C against Python semantics during verification",
    )
    parser.add_argument("--trials", type=int, default=20, help="number of randomized verification trials")
    parser.add_argument("--seed", type=int, default=0, help="seed for randomized verification")
    parser.add_argument("--init-min", type=int, default=-3, help="minimum initial value for randomized verification")
    parser.add_argument("--init-max", type=int, default=5, help="maximum initial value for randomized verification")
    parser.add_argument(
        "--verify-report-out",
        type=Path,
        help="write verification JSON (summary on success, counterexample on failure)",
    )
    parser.add_argument("--report", action="store_true", help="print a human-readable analysis report")
    parser.add_argument("--report-json", action="store_true", help="print a machine-readable analysis report as JSON")
    parser.add_argument("--dump-ir", action="store_true", help="print normalized core IR")
    parser.add_argument("--dump-forward-ir", action="store_true", help="print forward IR")
    parser.add_argument("--dump-reverse-ir", action="store_true", help="print reverse IR")
    parser.add_argument("--trace", action="store_true", help="trace original, forward, and reverse execution in Python")
    parser.add_argument("--trace-json", action="store_true", help="print the execution trace bundle as JSON")
    parser.add_argument(
        "--paper-core",
        action="store_true",
        help="restrict parsing to the paper-aligned RCC core subset",
    )
    parser.add_argument(
        "--history-mode",
        choices=["dynamic", "static", "auto"],
        default="dynamic",
        help=(
            "history representation: dynamic (malloc-based stacks, default), "
            "static (fixed-size arrays + bit-packed branch log, loop-free programs only), "
            "auto (static when loop-free, dynamic otherwise)"
        ),
    )
    parser.add_argument(
        "--analyze-history",
        action="store_true",
        help="analyze dead history sites and print elimination report",
    )
    parser.add_argument(
        "--entropy-report",
        action="store_true",
        help="measure empirical entropy of each history site",
    )
    parser.add_argument(
        "--optimize-history",
        action="store_true",
        help="apply dead history elimination to generated code",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        _validate_stdout_modes(args)
        _validate_verify_modes(args)
        source = args.input.read_text(encoding="utf-8")
        program = parse_program(source, paper_core=args.paper_core)
        forward_program = build_forward_program(program)
        reverse_program = build_reverse_program(program)
        generated = emit_c_bundle(program, history_mode=args.history_mode)
        generated_header = emit_c_header(program, history_mode=args.history_mode)
        split_generated = None
        if args.header_out is not None:
            split_generated = emit_c_source(program, header_name=args.header_out.name, history_mode=args.history_mode)
        init_state = _parse_init_specs(args.init, set(program.variables))

        dumped_any = False
        if args.report:
            _write_section("report", format_report(build_report(program)))
            dumped_any = True
        if args.report_json:
            sys.stdout.write(json.dumps(report_to_dict(build_report(program)), indent=2))
            sys.stdout.write("\n")
            dumped_any = True
        if args.dump_ir:
            _write_section("core_ir", format_program(program))
            dumped_any = True
        if args.dump_forward_ir:
            _write_section("forward_ir", format_program(forward_program))
            dumped_any = True
        if args.dump_reverse_ir:
            _write_section("reverse_ir", format_program(reverse_program))
            dumped_any = True
        if args.analyze_history:
            sites = enumerate_history_sites(program)
            elim = analyze_dead_history(program, sites)
            _write_section("dead_history", format_elimination_result(elim, sites))
            dumped_any = True
        if args.entropy_report:
            report = analyze_entropy(
                program,
                trials=args.trials,
                seed=args.seed,
                init_min=args.init_min,
                init_max=args.init_max,
            )
            _write_section("entropy", format_entropy_report(report))
            dumped_any = True
        if args.optimize_history:
            sites = enumerate_history_sites(program)
            elim = analyze_dead_history(program, sites)
            forward_program = build_forward_program(
                program, eliminated_sites=elim.eliminated_sites)
            reverse_program = build_reverse_program(
                program, eliminated_sites=elim.eliminated_sites,
                restore_values=elim.restore_values)
            generated = emit_c_bundle(program, history_mode=args.history_mode)
            _write_section("dead_history", format_elimination_result(elim, sites))
            if args.dump_forward_ir:
                _write_section("optimized_forward_ir",
                               format_program(forward_program))
            if args.dump_reverse_ir:
                _write_section("optimized_reverse_ir",
                               format_program(reverse_program))
            dumped_any = True
        if args.verify or args.verify_codegen:
            summary = verify_program(
                program,
                trials=args.trials,
                seed=args.seed,
                init_min=args.init_min,
                init_max=args.init_max,
                check_codegen=args.verify_codegen,
            )
            _write_section("verify", format_verification_summary(summary))
            if args.verify_report_out is not None:
                _write_verify_report(
                    args.verify_report_out,
                    {"status": "ok", "summary": verification_summary_to_dict(summary)},
                )
            dumped_any = True
        if args.trace or args.trace_json:
            merged_init_state = dict(program.initial_state)
            merged_init_state.update(init_state)
            original_trace = trace_program(program, initial_state=merged_init_state)
            forward_trace = trace_program(forward_program, initial_state=merged_init_state)
            reverse_trace = trace_program(
                reverse_program,
                initial_state=forward_trace.state,
                history=forward_trace.history,
            )
            if args.trace:
                _write_section("trace_original", format_trace(original_trace))
                _write_section("trace_forward", format_trace(forward_trace))
                _write_section("trace_reverse", format_trace(reverse_trace))
            if args.trace_json:
                sys.stdout.write(
                    json.dumps(
                        {
                            "program_name": program.name,
                            "initial_state": merged_init_state,
                            "original": trace_to_dict(original_trace),
                            "forward": trace_to_dict(forward_trace),
                            "reverse": trace_to_dict(reverse_trace),
                        },
                        indent=2,
                    )
                )
                sys.stdout.write("\n")
            dumped_any = True

        if args.output is None:
            if not dumped_any or args.compile_run:
                stdout_source = split_generated if split_generated is not None else generated
                sys.stdout.write(stdout_source)
                if not stdout_source.endswith("\n"):
                    sys.stdout.write("\n")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            output_source = split_generated if split_generated is not None else generated
            args.output.write_text(f"{output_source}\n", encoding="ascii")

        if args.header_out is not None:
            args.header_out.parent.mkdir(parents=True, exist_ok=True)
            args.header_out.write_text(f"{generated_header}\n", encoding="ascii")

        if args.runtime_dir is not None:
            args.runtime_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(runtime_header_path(), args.runtime_dir / "rcc_runtime.h")

        if args.compile_run:
            merged_init_state = dict(program.initial_state)
            merged_init_state.update(init_state)
            _compile_and_run(
                program.name,
                program.variables,
                generated,
                merged_init_state,
                history_mode=args.history_mode,
            )
        return 0
    except VerificationError as exc:
        if args.verify_report_out is not None and exc.failure is not None:
            _write_verify_report(
                args.verify_report_out,
                {"status": "failed", "failure": verification_failure_to_dict(exc.failure)},
            )
        parser.exit(2, f"rcc: error: {exc}\n")
    except (OSError, RCCError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"rcc: error: {exc}\n")


def _write_section(name: str, content: str) -> None:
    sys.stdout.write(f"== {name} ==\n")
    sys.stdout.write(content)
    if not content.endswith("\n"):
        sys.stdout.write("\n")
    sys.stdout.write("\n")


def _validate_stdout_modes(args: argparse.Namespace) -> None:
    if args.report_json:
        conflicting = [
            flag
            for flag, enabled in [
                ("--report", args.report),
                ("--dump-ir", args.dump_ir),
                ("--dump-forward-ir", args.dump_forward_ir),
                ("--dump-reverse-ir", args.dump_reverse_ir),
                ("--compile-run", args.compile_run),
                ("--verify", args.verify),
                ("--verify-codegen", args.verify_codegen),
                ("--trace", args.trace),
                ("--trace-json", args.trace_json),
            ]
            if enabled
        ]
        if conflicting:
            joined = ", ".join(conflicting)
            raise ValueError(f"--report-json cannot be combined with {joined}")
    if args.trace_json:
        conflicting = [
            flag
            for flag, enabled in [
                ("--report", args.report),
                ("--report-json", args.report_json),
                ("--dump-ir", args.dump_ir),
                ("--dump-forward-ir", args.dump_forward_ir),
                ("--dump-reverse-ir", args.dump_reverse_ir),
                ("--compile-run", args.compile_run),
                ("--verify", args.verify),
                ("--verify-codegen", args.verify_codegen),
                ("--trace", args.trace),
            ]
            if enabled
        ]
        if conflicting:
            joined = ", ".join(conflicting)
            raise ValueError(f"--trace-json cannot be combined with {joined}")


def _validate_verify_modes(args: argparse.Namespace) -> None:
    if args.verify_report_out is None:
        return
    if args.verify or args.verify_codegen:
        return
    raise ValueError("--verify-report-out requires --verify or --verify-codegen")


def _write_verify_report(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{json.dumps(payload, indent=2)}\n", encoding="utf-8")


def _compile_and_run(
    program_name: str,
    program_variables: tuple[str, ...],
    generated: str,
    init_state: dict[str, int],
    *,
    history_mode: str = "dynamic",
) -> None:
    state_name = f"{program_name.capitalize()}State"
    init_lines = "\n".join(f"    st.{name} = {value};" for name, value in init_state.items())
    state_forward = _render_state_printf("after_forward", program_variables)
    state_reverse = _render_state_printf("after_reverse", program_variables)

    use_static = history_mode == "static" or (
        history_mode == "auto" and '#include "rcc_runtime.h"' not in generated
    )

    if use_static:
        hist_type = f"{program_name.capitalize()}Hist"
        harness = f"""
#include <stdio.h>
#include "generated.c"

int main(void) {{
    {state_name} st = {{0}};
    {hist_type} hist;
    {program_name}_init_state(&st);
    {program_name}_init_hist(&hist);

{init_lines}
    {program_name}_forward(&st, &hist);
{state_forward}
    printf("history_forward value_idx=%d branch_idx=%d\\n", hist.value_idx, hist.branch_idx);

    {program_name}_reverse(&st, &hist);
{state_reverse}
    printf("history_reverse value_idx=%d branch_idx=%d\\n", hist.value_idx, hist.branch_idx);

    return 0;
}}
"""
    else:
        harness = f"""
#include <stdio.h>
#include "generated.c"

int main(void) {{
    {state_name} st = {{0}};
    RCCHistory hist;
    rcc_history_init(&hist);
    {program_name}_init_state(&st);

{init_lines}
    {program_name}_forward(&st, &hist);
{state_forward}
    printf(
        "history_forward value=%zu branch=%zu loop=%zu\\n",
        hist.value_log.size,
        hist.branch_log.size,
        hist.loop_log.size
    );

    {program_name}_reverse(&st, &hist);
{state_reverse}
    printf(
        "history_reverse value=%zu branch=%zu loop=%zu\\n",
        hist.value_log.size,
        hist.branch_log.size,
        hist.loop_log.size
    );

    rcc_history_free(&hist);
    return 0;
}}
"""

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "generated.c").write_text(f"{generated}\n", encoding="ascii")
        if not use_static:
            (tmp_path / "rcc_runtime.h").write_text(runtime_header_path().read_text(encoding="ascii"), encoding="ascii")
        (tmp_path / "harness.c").write_text(harness, encoding="ascii")

        compile_result = subprocess.run(
            ["cc", "-std=c11", "-Wall", "-Wextra", "-pedantic", "harness.c", "-o", "rcc_demo"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        if compile_result.returncode != 0:
            raise RuntimeError(compile_result.stderr.strip() or "C compilation failed")

        run_result = subprocess.run(
            [str(tmp_path / "rcc_demo")],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        if run_result.returncode != 0:
            raise RuntimeError(run_result.stderr.strip() or "compiled demo failed")
        sys.stdout.write(run_result.stdout)


def _parse_init_specs(specs: list[str], allowed_names: set[str]) -> dict[str, int]:
    assignments: dict[str, int] = {}
    for spec in specs:
        for piece in spec.split(","):
            item = piece.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"invalid --init item: {item!r}")
            name, raw_value = item.split("=", 1)
            name = name.strip()
            raw_value = raw_value.strip()
            if name not in allowed_names:
                raise ValueError(f"unknown init variable: {name}")
            try:
                value = int(raw_value, 0)
            except ValueError as exc:
                raise ValueError(f"invalid integer for {name}: {raw_value!r}") from exc
            assignments[name] = value
    return assignments


def _render_state_printf(label: str, variables: tuple[str, ...]) -> str:
    if not variables:
        return f'    printf("{label}\\n");'
    format_tail = " ".join(f"{name}=%d" for name in variables)
    arguments = ", ".join(f"st.{name}" for name in variables)
    return f'    printf("{label} {format_tail}\\n", {arguments});'


if __name__ == "__main__":
    raise SystemExit(main())
