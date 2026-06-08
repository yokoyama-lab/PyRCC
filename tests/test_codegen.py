from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from rcc import emit_c_bundle, emit_c_header, emit_c_source, parse_program, runtime_header_path
from rcc.history_analysis import analyze_history_shape


def test_emit_c_bundle_contains_canonical_api():
    program = parse_program(
        """
        void step(void) {
            int x;
            x = 1;
            if (x == 1) {
                x = x + 2;
            }
        }
        """
    )

    c_source = emit_c_bundle(program)

    assert '#include "rcc_runtime.h"' in c_source
    assert "typedef struct StepState {" in c_source
    assert "void step_init_state(StepState *st)\n{" in c_source
    assert "void step_forward(StepState *st, RCCHistory *hist)\n{" in c_source
    assert "void step_reverse(StepState *st, RCCHistory *hist)\n{" in c_source


def test_emit_c_bundle_uses_kr2_function_layout():
    program = parse_program(
        """
        void step(void) {
            int x;
            x = 1;
            if (x == 1) {
                x = x + 2;
            } else {
                x = x - 1;
            }
        }
        """
    )

    c_source = emit_c_bundle(program)

    assert "void step_forward(StepState *st, RCCHistory *hist)\n{" in c_source
    assert "if ((st->x == 1)) {" in c_source
    assert "} else {" in c_source


def test_emit_c_header_contains_public_api():
    program = parse_program(
        """
        int g = 3;

        void step(void) {
            int x;
            x = g;
        }
        """
    )

    header = emit_c_header(program)

    assert "#ifndef RCC_GENERATED_STEP_H" in header
    assert '#include "rcc_runtime.h"' in header
    assert "typedef struct StepState {" in header
    assert "void step_init_state(StepState *st);" in header
    assert "void step_forward(StepState *st, RCCHistory *hist);" in header
    assert "void step_reverse(StepState *st, RCCHistory *hist);" in header


def test_emit_c_header_preserves_unsigned_int_state_fields():
    program = parse_program(
        """
        unsigned int g = 3;

        void step(void) {
            unsigned int x;
            x = g + 1;
        }
        """
    )

    header = emit_c_header(program)

    assert "unsigned int g;" in header
    assert "unsigned int x;" in header


def test_emit_c_header_preserves_unsigned_int_arrays_and_struct_fields():
    program = parse_program(
        """
        struct Pair { unsigned int x; int y; };

        void step(void) {
            unsigned int a[2];
            struct Pair s;
            unsigned int z;
            z = a[0];
            s.x = z;
        }
        """
    )

    header = emit_c_header(program)

    assert "unsigned int a__0;" in header
    assert "unsigned int a__1;" in header
    assert "unsigned int s__x;" in header
    assert "int s__y;" in header
    assert "unsigned int z;" in header


def test_emit_c_header_preserves_unsigned_char_short_long_state_fields():
    program = parse_program(
        """
        struct Pair { unsigned char c; unsigned short s; unsigned long l; };

        unsigned long step(unsigned long x) {
            unsigned char c;
            unsigned short s;
            struct Pair pair;
            c = 1;
            s = 2;
            pair.c = c;
            pair.s = s;
            pair.l = x + s;
            return pair.l;
        }
        """
    )

    header = emit_c_header(program)

    assert "unsigned long x;" in header
    assert "unsigned char c;" in header
    assert "unsigned short s;" in header
    assert "unsigned char pair__c;" in header
    assert "unsigned short pair__s;" in header
    assert "unsigned long pair__l;" in header


def test_emit_c_source_supports_local_vla():
    program = parse_program(
        """
        void step(int n) {
            int a[n];
            int x;
            x = 0;
            a[0] = 1;
            x = a[0];
        }
        """
    )

    c_source = emit_c_source(program)

    assert "st->__rcc_vla_a_size = st->n;" in c_source
    assert "int a[st->__rcc_vla_a_size];" in c_source
    assert "a[st->__rcc_expr_tmp] = st->__rcc_expr_tmp__1;" in c_source
    assert "st->x = a[0];" in c_source


def test_emit_c_source_supports_vla_initializer_runtime_guard():
    program = parse_program(
        """
        void step(int n) {
            int a[n] = {1, 2};
            int x;
            x = a[1];
        }
        """
    )

    c_source = emit_c_source(program)

    assert "#include <stdlib.h>" in c_source
    assert "if (!(st->__rcc_vla_a_size >= 2)) {" in c_source
    assert "abort();" in c_source
    assert "while ((st->__rcc_vla_init_index < st->__rcc_vla_a_size)) {" in c_source
    assert "a[0] = 1;" in c_source
    assert "a[1] = 2;" in c_source


def test_emit_c_source_supports_vla_inside_called_helper():
    program = parse_program(
        """
        int helper(int n) {
            int a[n];
            a[0] = n;
            return a[0];
        }

        int step(int n) {
            return helper(n);
        }
        """
    )

    c_source = emit_c_source(program)

    assert "st->__rcc_vla_a_size = st->n__1;" in c_source
    assert "int a[st->__rcc_vla_a_size];" in c_source
    assert "a[st->__rcc_expr_tmp] = st->__rcc_expr_tmp__1;" in c_source
    assert "st->__rcc_call_result = a[0];" in c_source


def test_emit_c_source_supports_vla_in_for_init_decl():
    program = parse_program(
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
        """
    )

    c_source = emit_c_source(program)

    assert "st->__rcc_vla_a_size = st->n;" in c_source
    assert "int a[st->__rcc_vla_a_size];" in c_source
    assert "while ((st->total < st->n)) {" in c_source
    assert "a[st->__rcc_expr_tmp] = st->__rcc_expr_tmp__1;" in c_source
    assert "st->i = a[st->total];" in c_source


def test_emit_c_source_supports_minimal_double_pointer_alias():
    program = parse_program(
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
        """
    )

    c_source = emit_c_source(program)

    assert "st->x = 1;" in c_source
    assert "st->y = st->x;" in c_source


def test_emit_c_source_supports_tail_mutual_recursive_helper_calls():
    program = parse_program(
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
        """
    )

    c_source = emit_c_source(program)

    assert "st->__rcc_call_func = 0;" in c_source
    assert "while ((st->__rcc_call_recur != 0)) {" in c_source
    assert "if ((st->__rcc_call_func == 0)) {" in c_source
    assert "st->__rcc_call_func = 1;" in c_source
    assert "st->y = st->__rcc_call_result;" in c_source


def test_emit_c_source_supports_minimal_backward_goto_loop_shape():
    program = parse_program(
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
        """
    )

    c_source = emit_c_source(program)

    assert "while (" in c_source
    assert "st->y += 1;" in c_source
    assert "st->x = st->y;" in c_source


def test_emit_c_header_preserves_float_state_fields():
    program = parse_program(
        """
        float g = 1.5;

        float step(float x) {
            float y;
            y = x + g;
            return y;
        }
        """
    )

    header = emit_c_header(program)

    assert "float g;" in header
    assert "float x;" in header
    assert "float y;" in header


def test_emit_c_header_preserves_float_arrays_and_struct_fields():
    program = parse_program(
        """
        struct Pair { float x; int y; };

        void step(void) {
            float a[2];
            struct Pair s;
            float z;
            z = a[0];
            s.x = z;
        }
        """
    )

    header = emit_c_header(program)

    assert "float a__0;" in header
    assert "float a__1;" in header
    assert "float s__x;" in header
    assert "int s__y;" in header
    assert "float z;" in header


def test_emit_c_bundle_supports_print_int_builtin():
    program = parse_program(
        """
        void step(void) {
            int x;
            x = 3;
            print_int(x);
        }
        """
    )

    c_source = emit_c_bundle(program)

    assert "#include <stdio.h>" in c_source
    assert 'printf("%d\\n", st->x);' in c_source


def test_emit_c_bundle_supports_putchar_statement():
    program = parse_program(
        """
        void step(void) {
            int x;
            x = 65;
            putchar(x);
        }
        """
    )

    c_source = emit_c_bundle(program)

    assert "#include <stdio.h>" in c_source
    assert "putchar(st->x);" in c_source


def test_emit_c_bundle_supports_puts_statement():
    program = parse_program(
        """
        void step(void) {
            puts("ok");
        }
        """
    )

    c_source = emit_c_bundle(program)

    assert "#include <stdio.h>" in c_source
    assert 'puts("ok");' in c_source


def test_emit_c_source_includes_generated_header():
    program = parse_program(
        """
        int g = 3;

        void step(void) {
            int x;
            x = g;
        }
        """
    )

    source = emit_c_source(program, header_name="generated.h")

    assert '#include "generated.h"' in source
    assert "typedef struct StepState {" not in source
    assert '#include "rcc_runtime.h"' not in source
    assert "void step_init_state(StepState *st)\n{" in source
    assert "void step_forward(StepState *st, RCCHistory *hist)\n{" in source
    assert "void step_reverse(StepState *st, RCCHistory *hist)\n{" in source


def test_generated_c_init_state_applies_defaults():
    program = parse_program(
        """
        int g = 3;

        void step(void) {
            int x;
            x = g;
        }
        """
    )

    c_source = emit_c_bundle(program)
    harness = """
    #include "generated.c"

    int main(void) {
        StepState st = {0};
        step_init_state(&st);
        if (st.g != 3 || st.x != 0) {
            return 40;
        }
        return 0;
    }
    """

    _compile_and_run(c_source, harness)


def test_generated_header_can_be_used_for_separate_compilation():
    program = parse_program(
        """
        int g = 3;

        void step(void) {
            int x;
            x = g;
            g = g + 1;
        }
        """
    )

    c_source = emit_c_source(program, header_name="generated.h")
    header_source = emit_c_header(program)
    harness = """
    #include "generated.h"

    int main(void) {
        StepState st = {0};
        RCCHistory hist;
        rcc_history_init(&hist);
        step_init_state(&st);
        step_forward(&st, &hist);
        if (st.g != 4 || st.x != 3) {
            return 50;
        }
        step_reverse(&st, &hist);
        if (st.g != 3 || st.x != 0) {
            return 51;
        }
        rcc_history_free(&hist);
        return 0;
    }
    """

    _compile_and_run_separate(c_source, header_source, harness)


def test_generated_c_compiles_and_round_trips_if_and_while():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            x = 0;
            y = 3;
            while (x < 2) {
                if (y > 0) {
                    y = y - 1;
                } else {
                    x = 7;
                }
                x = x + 1;
            }
        }
        """
    )

    c_source = emit_c_bundle(program)
    state_name = "StepState"
    harness = f"""
    #include <stdio.h>
    #include "generated.c"

    int main(void) {{
        {state_name} st = {{0}};
        RCCHistory hist;
        rcc_history_init(&hist);

        step_forward(&st, &hist);
        if (st.x != 2 || st.y != 1) {{
            return 10;
        }}
        if (hist.value_log.size != 2 || hist.branch_log.size != 2 || hist.loop_log.size != 1) {{
            return 11;
        }}

        step_reverse(&st, &hist);
        if (st.x != 0 || st.y != 0) {{
            return 12;
        }}
        if (hist.value_log.size != 0 || hist.branch_log.size != 0 || hist.loop_log.size != 0) {{
            return 13;
        }}

        rcc_history_free(&hist);
        return 0;
    }}
    """

    _compile_and_run(c_source, harness)


def test_generated_c_handles_nested_loops():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            x = 0;
            y = 0;
            while (x < 2) {
                y = 0;
                while (y < 2) {
                    y = y + 1;
                }
                x = x + 1;
            }
        }
        """
    )

    c_source = emit_c_bundle(program)
    harness = """
    #include "generated.c"

    int main(void) {
        StepState st = {0};
        RCCHistory hist;
        rcc_history_init(&hist);

        step_forward(&st, &hist);
        if (st.x != 2 || st.y != 2) {
            return 20;
        }
        if (hist.loop_log.size != 3) {
            return 21;
        }

        step_reverse(&st, &hist);
        if (st.x != 0 || st.y != 0) {
            return 22;
        }
        if (hist.loop_log.size != 0 || hist.value_log.size != 0) {
            return 23;
        }

        rcc_history_free(&hist);
        return 0;
    }
    """

    _compile_and_run(c_source, harness)


def test_generated_c_handles_shadowed_block_locals():
    program = parse_program(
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
        """
    )

    c_source = emit_c_bundle(program)
    harness = """
    #include "generated.c"

    int main(void) {
        StepState st = {0};
        RCCHistory hist;
        rcc_history_init(&hist);

        step_forward(&st, &hist);
        if (st.x != 5 || st.x__1 != 3) {
            return 30;
        }

        step_reverse(&st, &hist);
        if (st.x != 0 || st.x__1 != 0) {
            return 31;
        }
        if (hist.value_log.size != 0 || hist.branch_log.size != 0 || hist.loop_log.size != 0) {
            return 32;
        }

        rcc_history_free(&hist);
        return 0;
    }
    """

    _compile_and_run(c_source, harness)


def _compile_and_run(c_source: str, harness_source: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        generated_path = tmp_path / "generated.c"
        harness_path = tmp_path / "harness.c"
        binary_path = tmp_path / "prog"
        generated_path.write_text(c_source, encoding="ascii")
        harness_path.write_text(harness_source, encoding="ascii")
        (tmp_path / "rcc_runtime.h").write_text(runtime_header_path().read_text(encoding="ascii"), encoding="ascii")

        compile_result = subprocess.run(
            ["cc", "-std=c11", "-Wall", "-Wextra", "-pedantic", "harness.c", "-o", "prog"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert compile_result.returncode == 0, compile_result.stderr

        run_result = subprocess.run(
            [str(binary_path)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert run_result.returncode == 0, run_result.stderr


def _compile_and_run_separate(c_source: str, header_source: str, harness_source: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "generated.c").write_text(c_source, encoding="ascii")
        (tmp_path / "generated.h").write_text(header_source, encoding="ascii")
        (tmp_path / "harness.c").write_text(harness_source, encoding="ascii")
        (tmp_path / "rcc_runtime.h").write_text(runtime_header_path().read_text(encoding="ascii"), encoding="ascii")

        compile_result = subprocess.run(
            ["cc", "-std=c11", "-Wall", "-Wextra", "-pedantic", "generated.c", "harness.c", "-o", "prog"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert compile_result.returncode == 0, compile_result.stderr

        run_result = subprocess.run(
            [str(tmp_path / "prog")],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert run_result.returncode == 0, run_result.stderr


# ---------------------------------------------------------------------------
# Static history mode tests
# ---------------------------------------------------------------------------


def test_static_bundle_contains_hist_struct():
    program = parse_program(
        """
        void step(void) {
            int x;
            x = 1;
            if (x == 1) {
                x = x + 2;
            } else {
                x = x - 1;
            }
        }
        """
    )
    c_source = emit_c_bundle(program, history_mode="static")

    assert "#include <stdint.h>" in c_source
    assert "typedef struct StepHist {" in c_source
    assert "double   value_buf[" in c_source
    assert "uint32_t branch_buf[" in c_source
    assert "void step_init_hist(StepHist *hist)" in c_source
    assert "void step_forward(StepState *st, StepHist *hist)" in c_source
    assert "void step_reverse(StepState *st, StepHist *hist)" in c_source
    # must NOT reference dynamic runtime
    assert "RCCHistory" not in c_source
    assert "rcc_push_value" not in c_source
    assert "rcc_pop_branch" not in c_source


def test_static_bundle_uses_bit_packing():
    program = parse_program(
        """
        void step(void) {
            int x;
            x = 0;
            if (x == 0) {
                x = 1;
            } else {
                x = 2;
            }
        }
        """
    )
    c_source = emit_c_bundle(program, history_mode="static")

    # forward: PushBranch(True) → set bit
    assert "branch_buf[hist->branch_idx >> 5] |=" in c_source
    # reverse: IfFromLog → read bit
    assert "branch_buf[hist->branch_idx >> 5] >>" in c_source
    # value save/restore use direct array indexing
    assert "value_buf[hist->value_idx++]" in c_source
    assert "value_buf[--hist->value_idx]" in c_source


def test_static_mode_raises_for_loop_programs():
    import pytest

    program = parse_program(
        """
        void step(void) {
            int x;
            while (x > 0) {
                x -= 1;
            }
        }
        """
    )
    with pytest.raises(ValueError, match="contains loops"):
        emit_c_bundle(program, history_mode="static")


def test_auto_mode_selects_static_for_loop_free():
    program = parse_program(
        """
        void step(void) {
            int x;
            x = 1;
        }
        """
    )
    c_source = emit_c_bundle(program, history_mode="auto")
    assert "StepHist" in c_source
    assert "RCCHistory" not in c_source


def test_auto_mode_selects_dynamic_for_loop_program():
    program = parse_program(
        """
        void step(void) {
            int x;
            while (x > 0) {
                x -= 1;
            }
        }
        """
    )
    c_source = emit_c_bundle(program, history_mode="auto")
    assert "RCCHistory" in c_source
    assert "StepHist" not in c_source


def test_static_bundle_compiles_and_round_trips():
    """Generated static C compiles, runs forward, and reverse restores state."""
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            x = 3;
            if (x > 1) {
                y = x + 1;
            } else {
                y = 0;
            }
        }
        """
    )
    shape = analyze_history_shape(program)
    assert shape.is_static

    c_bundle = emit_c_bundle(program, history_mode="static")

    harness = """
#include <stdio.h>
#include "generated.c"

int main(void) {
    StepState st = {0};
    StepHist hist;
    step_init_state(&st);
    step_init_hist(&hist);

    step_forward(&st, &hist);
    int x_fwd = st.x;
    int y_fwd = st.y;

    step_reverse(&st, &hist);

    /* After reverse: state must be restored to initial (all zeros) */
    if (st.x != 0 || st.y != 0) {
        printf("FAIL: x=%d y=%d\\n", st.x, st.y);
        return 1;
    }
    /* Forward result sanity */
    if (x_fwd != 3 || y_fwd != 4) {
        printf("FAIL fwd: x=%d y=%d\\n", x_fwd, y_fwd);
        return 1;
    }
    /* History indices must be back to zero after round-trip */
    if (hist.value_idx != 0 || hist.branch_idx != 0) {
        printf("FAIL hist: value_idx=%d branch_idx=%d\\n", hist.value_idx, hist.branch_idx);
        return 1;
    }
    printf("OK\\n");
    return 0;
}
"""

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "generated.c").write_text(f"{c_bundle}\n", encoding="ascii")
        (tmp_path / "harness.c").write_text(harness, encoding="ascii")

        compile_result = subprocess.run(
            ["cc", "-std=c11", "-Wall", "-Wextra", "-pedantic", "harness.c", "-o", "prog"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert compile_result.returncode == 0, compile_result.stderr

        run_result2 = subprocess.run(
            [str(tmp_path / "prog")],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert run_result2.returncode == 0, run_result2.stderr
        assert run_result2.stdout.strip() == "OK"


def test_static_bundle_bit_boundary_32_branches():
    """Programs with exactly 32 branch points fit in 1 uint32_t word."""
    ifs = "\n".join(
        f"            int v{i};\n            if (v{i} == 0) {{ v{i} = 1; }} else {{ v{i} = 2; }}"
        for i in range(32)
    )
    source = f"""
    void step(void) {{
{ifs}
    }}
    """
    program = parse_program(source)
    shape = analyze_history_shape(program)
    assert shape.branch_count == 32
    assert shape.branch_words == 1
    assert shape.is_static

    c_bundle = emit_c_bundle(program, history_mode="static")
    assert "branch_buf[1]" in c_bundle  # 1 word


def test_static_bundle_bit_boundary_33_branches():
    """Programs with 33 branch points require 2 uint32_t words."""
    ifs = "\n".join(
        f"            int v{i};\n            if (v{i} == 0) {{ v{i} = 1; }} else {{ v{i} = 2; }}"
        for i in range(33)
    )
    source = f"""
    void step(void) {{
{ifs}
    }}
    """
    program = parse_program(source)
    shape = analyze_history_shape(program)
    assert shape.branch_count == 33
    assert shape.branch_words == 2

    c_bundle = emit_c_bundle(program, history_mode="static")
    assert "branch_buf[2]" in c_bundle  # 2 words
