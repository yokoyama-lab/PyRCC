import pytest

from rcc import History, build_forward_program, build_reverse_program, execute_program, parse_program
from rcc.errors import ValidationError


def _project_state(state, names):
    return {name: state[name] for name in names}


def test_forward_program_matches_original_state():
    source = """
    void step(void) {
        int x;
        int y;
        x = 2;
        y = 5;
        if (x < y) {
            x = x + y;
        } else {
            y = 0;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)

    original = execute_program(core)
    instrumented = execute_program(forward)

    assert _project_state(instrumented.state, core.variables) == original.state
    assert instrumented.history.value_log == [0, 0]
    assert instrumented.history.branch_log == [True]


def test_void_helper_call_statement_round_trip():
    source = """
    int g;

    void helper(void) {
        g = g + 1;
    }

    void step(void) {
        int x;
        helper();
        x = g;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"g": 4, "x": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"g": 5, "x": 5}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_int_helper_call_expression_round_trip():
    source = """
    int helper(int x) {
        return x + 1;
    }

    void step(void) {
        int y;
        y = helper(2);
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 3}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_vla_initializer_runtime_guard_and_round_trip():
    source = """
    int step(int n) {
        int a[n] = {1, 2};
        int y;
        y = a[1];
        return y;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    with pytest.raises(ValidationError, match="variable-length array initializer requires runtime size >= initializer length"):
        execute_program(forward, initial_state={"n": 1, "y": 0})

    initial_state = {"n": 3, "y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"n": 3, "y": 2}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_tail_mutual_recursive_helper_call_expression_round_trip():
    source = """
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
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 1}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_multi_argument_helper_call_expression_round_trip():
    source = """
    int add_then_bump(int x, int y) {
        int z;
        z = x + y;
        return z + 1;
    }

    void step(void) {
        int y;
        y = add_then_bump(2, 3);
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 6}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_nested_helper_call_expression_round_trip():
    source = """
    int inc(int x) {
        return x + 1;
    }

    int add2(int x) {
        return inc(x) + 1;
    }

    void step(void) {
        int y;
        y = add2(3);
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 5}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_helper_with_early_return_expression_round_trip():
    source = """
    int clamp1(int x) {
        if (x < 0) {
            return 0;
        }
        return x;
    }

    void step(void) {
        int y;
        y = clamp1(-3);
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 0}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_void_helper_with_argument_and_return_round_trip():
    source = """
    int g;

    void helper(int x) {
        if (x) {
            return;
        }
        g = 3;
    }

    void step(void) {
        int y;
        helper(1);
        y = g;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"g": 4, "y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"g": 4, "y": 4}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_entry_with_parameter_round_trip():
    source = """
    int step(int x) {
        int y;
        y = x;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 0, "y": 0}
    initial_state["x"] = 7
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    expected_forward = {name: 0 for name in core.variables}
    expected_forward["x"] = 7
    expected_forward["y"] = 7

    assert _project_state(forward_result.state, core.variables) == expected_forward
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_entry_with_return_statement_round_trip():
    source = """
    int step(int x) {
        int y;
        y = 1;
        if (x) {
            return y + x;
        }
        y = 2;
        return y;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 0, "y": 0}
    initial_state["x"] = 1
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    expected_forward = {name: 0 for name in core.variables}
    expected_forward["x"] = 1
    expected_forward["y"] = 1

    assert _project_state(forward_result.state, core.variables) == expected_forward
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_unsigned_int_scalar_variables_round_trip():
    source = """
    unsigned int g = 3;

    void step(void) {
        unsigned int x;
        int y;
        x = g + 1;
        y = x + 2;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 0, "y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"g": 3, "x": 4, "y": 6}
    assert _project_state(reverse_result.state, core.variables) == {"g": 3, "x": 0, "y": 0}
    assert reverse_result.history == History()


def test_unsigned_int_literal_suffix_round_trip():
    source = """
    void step(void) {
        unsigned int x;
        x = 3U;
        x += 4u;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 7}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_unsigned_int_helper_and_entry_signatures_round_trip():
    source = """
    unsigned int inc(unsigned int x) {
        return x + 1;
    }

    unsigned int step(unsigned int x) {
        unsigned int y;
        y = inc(x);
        return y;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 5, "y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 5, "y": 6}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_unsigned_int_arrays_pointers_and_struct_fields_round_trip():
    source = """
    struct Pair { unsigned int x; int y; };

    void step(void) {
        unsigned int a[2] = {1, 2};
        unsigned int *p;
        struct Pair s;
        unsigned int z;
        p = &a[1];
        s.x = *p;
        z = s.x;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {name: 0 for name in core.variables}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    expected_forward = {name: 0 for name in core.variables}
    expected_forward["a__0"] = 1
    expected_forward["a__1"] = 2
    expected_forward["s__x"] = 2
    expected_forward["z"] = 2

    assert _project_state(forward_result.state, core.variables) == expected_forward
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_float_scalar_and_signatures_round_trip():
    source = """
    float g = 1.5;

    float inc(float x) {
        return x + 1.0;
    }

    float step(float x) {
        float y;
        y = inc(x);
        if (y) {
            y = y + g;
        }
        return y;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"g": 1.5, "x": 2.0, "y": 0.0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"g": 1.5, "x": 2.0, "y": 4.5}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_float_arrays_pointers_and_struct_fields_round_trip():
    source = """
    struct Pair { float x; int y; };

    void step(void) {
        float a[2] = {1.5, 2.5};
        float *p;
        struct Pair s;
        float z;
        p = &a[1];
        s.x = *p;
        z = s.x;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {name: 0 for name in core.variables}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    expected_forward = {name: 0 for name in core.variables}
    expected_forward["a__0"] = 1.5
    expected_forward["a__1"] = 2.5
    expected_forward["s__x"] = 2.5
    expected_forward["z"] = 2.5

    assert _project_state(forward_result.state, core.variables) == expected_forward
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_float_compound_assignment_round_trip():
    source = """
    void step(void) {
        float x;
        x = 1.5;
        x += 2.0;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 0.0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 3.5}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_tail_recursive_helper_call_expression_round_trip():
    source = """
    int countdown(int x) {
        if (x) {
            return countdown(x - 1);
        }
        return 0;
    }

    void step(void) {
        int y;
        y = countdown(3);
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 0}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_print_int_builtin_statement_round_trip():
    source = """
    void step(void) {
        int x;
        x = 3;
        print_int(x);
        x = x + 1;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 4}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_putchar_statement_round_trip():
    source = """
    void step(void) {
        int x;
        x = 65;
        putchar(x);
        x = x + 1;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 66}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_puts_statement_round_trip():
    source = """
    void step(void) {
        int x;
        x = 1;
        puts("ok");
        x = x + 1;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 2}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_deeply_nested_structured_loop_control_round_trip():
    source = """
    void step(void) {
        int i;
        int j;
        int k;
        int x;
        for (i = 0; i < 2; i++) {
            j = 0;
            while (j < 3) {
                k = 0;
                while (k < 3) {
                    k++;
                    if (k == 1) {
                        continue;
                    }
                    if (k == 3) {
                        break;
                    }
                    x += i + j + k;
                }
                j++;
            }
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"i": 0, "j": 0, "k": 0, "x": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"i": 2, "j": 3, "k": 3, "x": 21}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_simple_forward_goto_round_trip():
    source = """
    void step(void) {
        int x;
        int y;
        x = 0;
        goto done;
        x = 1;
        done:
        y = 2;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 9, "y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 0, "y": 2}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_cross_block_goto_multiple_targets_round_trip():
    source = """
    void step(void) {
        int x;
        int y;
        int z;
        int w;
        if (x == 0) {
            goto L2;
        }
        x += 1;
        if (y == 0) {
            goto L1;
        }
        z = 2;
        L1:
        w = 3;
        L2:
        x += 1;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    # Case 1: x==0 → goto L2, skip x+=1, if(y), z=2, w=3
    initial1 = {"x": 0, "y": 0, "z": 0, "w": 0}
    fwd1 = execute_program(forward, initial_state=initial1)
    rev1 = execute_program(reverse, initial_state=fwd1.state, history=fwd1.history)
    assert _project_state(fwd1.state, core.variables) == {"x": 1, "y": 0, "z": 0, "w": 0}
    assert _project_state(rev1.state, core.variables) == initial1
    assert rev1.history == History()

    # Case 2: x!=0, y==0 → goto L1, skip z=2
    initial2 = {"x": 5, "y": 0, "z": 0, "w": 0}
    fwd2 = execute_program(forward, initial_state=initial2)
    rev2 = execute_program(reverse, initial_state=fwd2.state, history=fwd2.history)
    assert _project_state(fwd2.state, core.variables) == {"x": 7, "y": 0, "z": 0, "w": 3}
    assert _project_state(rev2.state, core.variables) == initial2
    assert rev2.history == History()

    # Case 3: x!=0, y!=0 → no gotos, all statements execute
    initial3 = {"x": 5, "y": 7, "z": 0, "w": 0}
    fwd3 = execute_program(forward, initial_state=initial3)
    rev3 = execute_program(reverse, initial_state=fwd3.state, history=fwd3.history)
    assert _project_state(fwd3.state, core.variables) == {"x": 7, "y": 7, "z": 2, "w": 3}
    assert _project_state(rev3.state, core.variables) == initial3
    assert rev3.history == History()


def test_cross_block_goto_nested_if_round_trip():
    source = """
    void step(void) {
        int x;
        int y;
        if (x == 0) {
            if (y == 0) {
                goto done;
            }
        }
        x = 1;
        done:
        x += 1;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    # Case 1: x==0, y==0 → goto done, skip x=1
    init1 = {"x": 0, "y": 0}
    fwd1 = execute_program(forward, initial_state=init1)
    rev1 = execute_program(reverse, initial_state=fwd1.state, history=fwd1.history)
    assert _project_state(fwd1.state, core.variables) == {"x": 1, "y": 0}
    assert _project_state(rev1.state, core.variables) == init1
    assert rev1.history == History()

    # Case 2: x==0, y!=0 → no goto, x=1 then x+=1
    init2 = {"x": 0, "y": 5}
    fwd2 = execute_program(forward, initial_state=init2)
    rev2 = execute_program(reverse, initial_state=fwd2.state, history=fwd2.history)
    assert _project_state(fwd2.state, core.variables) == {"x": 2, "y": 5}
    assert _project_state(rev2.state, core.variables) == init2
    assert rev2.history == History()

    # Case 3: x!=0 → outer if not entered, x=1 then x+=1
    init3 = {"x": 3, "y": 0}
    fwd3 = execute_program(forward, initial_state=init3)
    rev3 = execute_program(reverse, initial_state=fwd3.state, history=fwd3.history)
    assert _project_state(fwd3.state, core.variables) == {"x": 2, "y": 0}
    assert _project_state(rev3.state, core.variables) == init3
    assert rev3.history == History()


def test_pointer_constant_offset_alias_round_trip():
    source = """
    void step(void) {
        int a[3] = {1, 2, 3};
        int *p;
        int x;
        p = &a[0];
        p = p + 1;
        x = *p;
        p = p - 1;
        a[2] = *p;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"a__0": 0, "a__1": 0, "a__2": 0, "x": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {
        "a__0": 1,
        "a__1": 2,
        "a__2": 1,
        "x": 2,
    }
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_pointer_constant_offset_dereference_round_trip():
    source = """
    void step(void) {
        int a[3] = {1, 2, 3};
        int *p;
        int x;
        p = &a[0];
        x = *(p + 1);
        *(p + 2) = x;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"a__0": 0, "a__1": 0, "a__2": 0, "x": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {
        "a__0": 1,
        "a__1": 2,
        "a__2": 2,
        "x": 2,
    }
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_pointer_constant_offset_copy_alias_round_trip():
    source = """
    void step(void) {
        int a[3] = {1, 2, 3};
        int *p;
        int *q;
        int x;
        p = &a[0];
        q = p + 1;
        x = *q;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"a__0": 0, "a__1": 0, "a__2": 0, "x": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {
        "a__0": 1,
        "a__1": 2,
        "a__2": 3,
        "x": 2,
    }
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_pointer_copy_alias_round_trip():
    source = """
    void step(void) {
        int x;
        int y;
        int *p;
        int *q;
        p = &x;
        q = p;
        *q = 1;
        y = *p;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 0, "y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 1, "y": 1}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_array_struct_and_pointer_initializers_round_trip():
    source = """
    struct Pair { int x; int y; };

    void step(void) {
        int seed;
        int a[2] = {1, 2};
        struct Pair p = {a[0], a[1]};
        int *q = &p.y;
        int z;
        seed = 4;
        z = *q + seed;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {name: 0 for name in core.variables}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    expected_forward = {name: 0 for name in core.variables}
    expected_forward["seed"] = 4
    expected_forward["z"] = 6
    expected_forward[next(name for name in core.variables if name.startswith("a__0"))] = 1
    expected_forward[next(name for name in core.variables if name.startswith("a__1"))] = 2
    expected_forward[next(name for name in core.variables if name.startswith("p__x"))] = 1
    expected_forward[next(name for name in core.variables if name.startswith("p__y"))] = 2

    assert _project_state(forward_result.state, core.variables) == expected_forward
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_for_decl_initializers_with_pointer_array_and_struct_round_trip():
    source = """
    struct Pair { int x; int y; };

    void step(void) {
        int x;
        int y;
        y = 0;
        for (int a[2] = {1, 2}; y < 1; y++) {
            struct Pair p = {a[0], a[1]};
            int *q = &p.y;
            x = *q;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {name: 0 for name in core.variables}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    expected_forward = {name: 0 for name in core.variables}
    expected_forward["x"] = 2
    expected_forward["y"] = 1
    expected_forward[next(name for name in core.variables if name.startswith("a__0"))] = 1
    expected_forward[next(name for name in core.variables if name.startswith("a__1"))] = 2
    expected_forward[next(name for name in core.variables if name.startswith("p__x"))] = 1
    expected_forward[next(name for name in core.variables if name.startswith("p__y"))] = 2

    assert _project_state(forward_result.state, core.variables) == expected_forward
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_file_scope_pointer_initializer_round_trip():
    source = """
    int g = 3;
    int *p = &g;

    void step(void) {
        int x;
        x = *p;
        *p = x + 1;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"g": 3, "x": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"g": 4, "x": 3}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_deref_struct_field_accesses_round_trip():
    source = """
    struct Pair { int x; int y; };

    void step(void) {
        struct Pair p;
        struct Pair *q;
        int z;
        q = &p;
        (*q).x = 1;
        z = (*q).x;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {name: 0 for name in core.variables}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    expected_forward = {name: 0 for name in core.variables}
    expected_forward["z"] = 1
    expected_forward[next(name for name in core.variables if name.startswith("p__x"))] = 1

    assert _project_state(forward_result.state, core.variables) == expected_forward
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_constant_index_array_accesses_round_trip():
    source = """
    void step(void) {
        int a[2];
        int x;
        a[0] = 1;
        a[1] = a[0] + 2;
        x = a[1];
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {name: 0 for name in core.variables}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    expected_forward = {name: 0 for name in core.variables}
    array_names = [name for name in core.variables if name.startswith("a__")]
    expected_forward[array_names[0]] = 1
    expected_forward[array_names[1]] = 3
    expected_forward["x"] = 3

    assert _project_state(forward_result.state, core.variables) == expected_forward
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_dynamic_index_array_compound_assignment_round_trip():
    source = """
    void step(void) {
        int a[3] = {1, 2, 3};
        int i;
        int x;
        i = 1;
        a[i] += 4;
        x = a[i];
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {name: 0 for name in core.variables}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    expected_forward = {name: 0 for name in core.variables}
    expected_forward["i"] = 1
    expected_forward["x"] = 6
    expected_forward[next(name for name in core.variables if name.startswith("a__0"))] = 1
    expected_forward[next(name for name in core.variables if name.startswith("a__1"))] = 6
    expected_forward[next(name for name in core.variables if name.startswith("a__2"))] = 3

    assert _project_state(forward_result.state, core.variables) == expected_forward
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_effectful_dynamic_index_array_compound_assignment_round_trip():
    source = """
    void step(void) {
        int a[3] = {1, 2, 3};
        int i;
        int x;
        i = 1;
        a[i++] += 4;
        x = a[1];
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {name: 0 for name in core.variables}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    expected_forward = {name: 0 for name in core.variables}
    expected_forward["i"] = 2
    expected_forward["x"] = 6
    expected_forward[next(name for name in core.variables if name.startswith("a__0"))] = 1
    expected_forward[next(name for name in core.variables if name.startswith("a__1"))] = 6
    expected_forward[next(name for name in core.variables if name.startswith("a__2"))] = 3

    assert _project_state(forward_result.state, core.variables) == expected_forward
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_dynamic_index_array_accesses_round_trip():
    source = """
    void step(void) {
        int a[3];
        int i;
        int x;
        i = 1;
        a[i] = 4;
        x = a[i];
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {name: 0 for name in core.variables}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    expected_forward = {name: 0 for name in core.variables}
    expected_forward["i"] = 1
    expected_forward["x"] = 4
    array_slot = next(name for name in core.variables if name.startswith("a__1"))
    expected_forward[array_slot] = 4

    assert _project_state(forward_result.state, core.variables) == expected_forward
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_effectful_dynamic_index_array_accesses_round_trip():
    source = """
    void step(void) {
        int a[3] = {1, 2, 3};
        int i;
        int x;
        i = 1;
        x = a[i++];
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {name: 0 for name in core.variables}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    expected_forward = {name: 0 for name in core.variables}
    expected_forward["i"] = 2
    expected_forward["x"] = 2
    expected_forward[next(name for name in core.variables if name.startswith("a__0"))] = 1
    expected_forward[next(name for name in core.variables if name.startswith("a__1"))] = 2
    expected_forward[next(name for name in core.variables if name.startswith("a__2"))] = 3

    assert _project_state(forward_result.state, core.variables) == expected_forward
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_2d_array_constant_index_round_trip():
    source = """
    void step(void) {
        int a[2][3];
        int x;
        a[0][0] = 1;
        a[0][1] = 2;
        a[1][2] = 9;
        x = a[1][2];
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)
    initial_state = {name: 0 for name in core.variables}
    initial_state["x"] = 3
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(reverse, initial_state=forward_result.state, history=forward_result.history)
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_2d_array_dynamic_index_round_trip():
    source = """
    void step(void) {
        int a[2][3] = {{10,20,30},{40,50,60}};
        int i; int j; int x;
        i = 1; j = 2;
        a[i][j] = 99;
        x = a[i][j];
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)
    for i_init in range(2):
        for j_init in range(3):
            initial_state = {name: 0 for name in core.variables}
            initial_state["i"] = i_init
            initial_state["j"] = j_init
            initial_state["x"] = 7
            forward_result = execute_program(forward, initial_state=initial_state)
            reverse_result = execute_program(reverse, initial_state=forward_result.state, history=forward_result.history)
            assert _project_state(reverse_result.state, core.variables) == initial_state
            assert reverse_result.history == History()


def test_3d_array_round_trip():
    source = """
    void step(void) {
        int a[2][2][2];
        int x;
        a[0][0][0] = 1;
        a[0][0][1] = 2;
        a[0][1][0] = 3;
        a[0][1][1] = 4;
        a[1][0][0] = 5;
        a[1][0][1] = 6;
        a[1][1][0] = 7;
        a[1][1][1] = 8;
        x = a[1][0][1];
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)
    initial_state = {name: 0 for name in core.variables}
    forward_result = execute_program(forward, initial_state=initial_state)
    assert _project_state(forward_result.state, core.variables)["x"] == 6
    reverse_result = execute_program(reverse, initial_state=forward_result.state, history=forward_result.history)
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_array_of_struct_round_trip():
    source = """
    struct Pair { int x; int y; };

    void step(void) {
        struct Pair a[3];
        int r;
        a[0].x = 10;
        a[0].y = 20;
        a[1].x = 30;
        a[1].y = 40;
        a[2].x = 50;
        a[2].y = 60;
        r = a[1].x + a[2].y;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)
    for trial in range(10):
        initial_state = {name: trial * 3 - 7 for name in core.variables}
        forward_result = execute_program(forward, initial_state=initial_state)
        reverse_result = execute_program(reverse, initial_state=forward_result.state, history=forward_result.history)
        assert _project_state(reverse_result.state, core.variables) == initial_state
        assert reverse_result.history == History()


def test_nested_struct_round_trip():
    source = """
    struct Inner { int x; int y; };
    struct Outer { struct Inner s; int z; };

    void step(void) {
        struct Outer o;
        int r;
        o.s.x = 10;
        o.s.y = 20;
        o.z = 30;
        r = o.s.x + o.s.y + o.z;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)
    for trial in range(10):
        initial_state = {name: trial * 2 - 5 for name in core.variables}
        forward_result = execute_program(forward, initial_state=initial_state)
        reverse_result = execute_program(reverse, initial_state=forward_result.state, history=forward_result.history)
        assert _project_state(reverse_result.state, core.variables) == initial_state
        assert reverse_result.history == History()


def test_deeply_nested_struct_round_trip():
    source = """
    struct A { int val; };
    struct B { struct A a; int extra; };
    struct C { struct B b; int top; };

    void step(void) {
        struct C c;
        int r;
        c.b.a.val = 42;
        c.b.extra = 7;
        c.top = 100;
        r = c.b.a.val + c.b.extra + c.top;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)
    initial_state = {name: 0 for name in core.variables}
    forward_result = execute_program(forward, initial_state=initial_state)
    assert _project_state(forward_result.state, core.variables)["r"] == 149
    reverse_result = execute_program(reverse, initial_state=forward_result.state, history=forward_result.history)
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_struct_field_accesses_round_trip():
    source = """
    struct Pair { int x; int y; };

    void step(void) {
        struct Pair p;
        int z;
        p.x = 1;
        p.y = p.x + 2;
        z = p.y;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {name: 0 for name in core.variables}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    expected_forward = {name: 0 for name in core.variables}
    field_x = next(name for name in core.variables if name.startswith("p__x"))
    field_y = next(name for name in core.variables if name.startswith("p__y"))
    expected_forward[field_x] = 1
    expected_forward[field_y] = 3
    expected_forward["z"] = 3

    assert _project_state(forward_result.state, core.variables) == expected_forward
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_simple_pointer_aliases_round_trip():
    source = """
    void step(void) {
        int x;
        int y;
        int *p;
        p = &x;
        *p = 1;
        y = *p;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 0, "y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 1, "y": 1}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_pointer_aliases_to_array_and_struct_members_round_trip():
    source = """
    struct Pair { int x; int y; };

    void step(void) {
        int a[2];
        struct Pair p;
        int *q;
        q = &a[1];
        *q = 4;
        q = &p.x;
        *q = a[1];
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {name: 0 for name in core.variables}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    expected_forward = {name: 0 for name in core.variables}
    array_slot = next(name for name in core.variables if name.startswith("a__1"))
    field_x = next(name for name in core.variables if name.startswith("p__x"))
    expected_forward[array_slot] = 4
    expected_forward[field_x] = 4

    assert _project_state(forward_result.state, core.variables) == expected_forward
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_struct_pointer_field_accesses_round_trip():
    source = """
    struct Pair { int x; int y; };

    void step(void) {
        struct Pair p;
        struct Pair *q;
        int z;
        q = &p;
        q->x = 1;
        z = q->x;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {name: 0 for name in core.variables}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    expected_forward = {name: 0 for name in core.variables}
    field_x = next(name for name in core.variables if name.startswith("p__x"))
    expected_forward[field_x] = 1
    expected_forward["z"] = 1

    assert _project_state(forward_result.state, core.variables) == expected_forward
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_execute_program_uses_global_initializer_defaults():
    core = parse_program(
        """
        int g = 5;

        void step(void) {
            int x;
            x = g;
            g = g + 1;
        }
        """
    )

    result = execute_program(core)

    assert result.state == {"g": 6, "x": 5}


def test_execute_program_uses_variable_dependent_global_initializers():
    core = parse_program(
        """
        int g = 1;
        int h = g + 1;

        void step(void) {
            int x;
            x = h;
            g = g + x;
        }
        """
    )

    result = execute_program(core)

    assert result.state == {"g": 3, "h": 2, "x": 2}


def test_xor_reversible_updates_round_trip():
    source = """
    void step(void) {
        int x;
        int y;
        x ^= y;
        y = y ^ x;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 6, "y": 3}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 5, "y": 6}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_div_mod_compound_assignments_round_trip():
    source = """
    void step(void) {
        int x;
        int y;
        x = 17;
        y = 5;
        x /= y;
        y %= 3;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 0, "y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 3, "y": 2}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_bitwise_shift_compound_assignments_round_trip():
    source = """
    void step(void) {
        int x;
        int y;
        int z;
        x = 13;
        y = 2;
        z = 12;
        x &= 10;
        y |= 4;
        z <<= 1;
        z >>= 2;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 0, "y": 0, "z": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 8, "y": 6, "z": 6}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_reverse_restores_state_and_history():
    source = """
    void step(void) {
        int x;
        int y;
        x = 3;
        y = 4;
        if (x < y) {
            y = x + 10;
            x = x + y;
        } else {
            x = 0;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 7, "y": 1}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_paper_core_nested_while_round_trip():
    source = """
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
    """
    core = parse_program(source, paper_core=True)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"g": 1, "x": 0, "y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"g": 1, "x": 4, "y": 2}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_empty_else_branch_round_trip():
    source = """
    void step(void) {
        int x;
        x = 1;
        if (x == 2) {
            x = 0;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    forward_result = execute_program(forward)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert forward_result.history.branch_log == [False]
    assert _project_state(reverse_result.state, core.variables) == {"x": 0}
    assert reverse_result.history == History()


def test_nested_if_preserves_lifo_branch_history():
    source = """
    void step(void) {
        int x;
        int y;
        x = 1;
        y = 2;
        if (x < y) {
            if (y < 3) {
                x = 0;
            } else {
                y = 0;
            }
        } else {
            x = 9;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    forward_result = execute_program(forward)
    assert forward_result.history.branch_log == [True, True]

    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )
    assert _project_state(reverse_result.state, core.variables) == {"x": 0, "y": 0}
    assert reverse_result.history == History()


def test_reverse_requires_branch_history():
    source = """
    void step(void) {
        int x;
        x = 1;
        if (x == 1) {
            x = 0;
        }
    }
    """
    core = parse_program(source)
    reverse = build_reverse_program(core)

    with pytest.raises(ValidationError):
        execute_program(reverse, initial_state={"x": 0}, history=History())


def test_round_trip_with_shadowed_block_local():
    source = """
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
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    forward_result = execute_program(forward)
    assert _project_state(forward_result.state, core.variables) == {"x": 5, "x__1": 3}

    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )
    assert _project_state(reverse_result.state, core.variables) == {"x": 0, "x__1": 0}
    assert reverse_result.history == History()


def test_direct_self_recursive_helper_call_expression_round_trip():
    source = """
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
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 3}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_direct_self_recursive_helper_call_expression_with_multiple_int_args_round_trip():
    source = """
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
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 5}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_direct_self_recursive_helper_call_expression_with_local_addend_round_trip():
    source = """
    int count_down_with_step(int x, int step) {
        int addend;
        addend = step;
        if (x == 0) {
            return 0;
        }
        return count_down_with_step(x - 1, step) + addend;
    }

    void step(void) {
        int y;
        y = count_down_with_step(3, 2);
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 6}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_direct_self_recursive_helper_call_expression_with_if_else_returns_round_trip():
    source = """
    int count_down_if_else(int x, int step) {
        if (x == 0) {
            return 0;
        } else {
            return count_down_if_else(x - 1, step) + step;
        }
    }

    void step(void) {
        int y;
        y = count_down_if_else(3, 2);
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 6}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_direct_self_recursive_helper_call_expression_with_local_update_before_return_round_trip():
    source = """
    int count_down_updated_step(int x, int step) {
        if (x == 0) {
            return 0;
        }
        step = step + 1;
        return count_down_updated_step(x - 1, step) + step;
    }

    void step(void) {
        int y;
        y = count_down_updated_step(2, 1);
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 5}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_direct_self_recursive_helper_call_expression_with_compound_addend_round_trip():
    source = """
    int count_down_compound_addend(int x, int step) {
        if (x == 0) {
            return 0;
        }
        return count_down_compound_addend(x - 1, step) + (step + 1);
    }

    void step(void) {
        int y;
        y = count_down_compound_addend(2, 1);
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 4}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_direct_self_recursive_helper_call_expression_with_conditional_addend_round_trip():
    source = """
    int count_down_conditional_addend(int x, int step) {
        if (x == 0) {
            return 0;
        }
        return count_down_conditional_addend(x - 1, step) + (x > 1 ? step : 1);
    }

    void step(void) {
        int y;
        y = count_down_conditional_addend(3, 2);
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 5}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_direct_self_recursive_helper_call_expression_with_conditional_argument_round_trip():
    source = """
    int count_down_conditional_arg(int x, int step) {
        if (x == 0) {
            return 0;
        }
        return count_down_conditional_arg(x - 1, x > 1 ? step : step + 1) + step;
    }

    void step(void) {
        int y;
        y = count_down_conditional_arg(3, 2);
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 7}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_direct_self_recursive_helper_call_expression_with_recursive_call_on_right_round_trip():
    source = """
    int count_down_right_add(int x) {
        if (x == 0) {
            return 0;
        }
        return 1 + count_down_right_add(x - 1);
    }

    void step(void) {
        int y;
        y = count_down_right_add(3);
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 3}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_direct_self_recursive_helper_call_expression_with_block_local_values_round_trip():
    source = """
    int count_down_block_local(int x, int step) {
        int next_step;
        if (x == 0) {
            return 0;
        }
        {
            int addend;
            next_step = step + 1;
            addend = next_step;
            return count_down_block_local(x - 1, next_step) + addend;
        }
    }

    void step(void) {
        int y;
        y = count_down_block_local(2, 1);
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 5}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_direct_self_recursive_helper_call_expression_with_multiple_pre_statements_round_trip():
    source = """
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
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 7}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_helper_calling_direct_self_recursive_helper_expression_round_trip():
    source = """
    int count_down(int x) {
        if (x == 0) {
            return 0;
        }
        return count_down(x - 1) + 1;
    }

    int wrap(int x) {
        return count_down(x) + 2;
    }

    void step(void) {
        int y;
        y = wrap(3);
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 5}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_nested_helper_call_with_direct_self_recursive_helper_result_round_trip():
    source = """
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
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 5}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_direct_self_recursive_helper_mixed_with_other_helper_call_round_trip():
    source = """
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
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"y": 9}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_float_comparison_if_round_trip():
    source = """
    float x;
    int r;

    void step(void) {
        if (x < 2.0) {
            r = 1;
        } else {
            r = 0;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 1.0, "r": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 1.0, "r": 1}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_float_comparison_while_round_trip():
    source = """
    float x;
    int cnt;

    void step(void) {
        while (x < 3.0) {
            x += 1.0;
            cnt += 1;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 0.0, "cnt": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 3.0, "cnt": 3}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_float_compound_assignment_round_trip():
    source = """
    float x;

    void step(void) {
        x += 2.0;
        x -= 0.5;
        x *= 3.0;
        x /= 2.0;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 1.0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    # 1.0 +2.0=3.0, -0.5=2.5, *3.0=7.5, /2.0=3.75
    assert _project_state(forward_result.state, core.variables) == {"x": 3.75}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_dynamic_pointer_alias_read_round_trip():
    source = """
    void step(void) {
        int a[3];
        int *p;
        int i;
        int x;
        a[0] = 10;
        a[1] = 20;
        a[2] = 30;
        i = 1;
        p = &a[i];
        x = *p;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {name: 0 for name in core.variables}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    expected = {name: 0 for name in core.variables}
    expected["a__0"] = 10
    expected["a__1"] = 20
    expected["a__2"] = 30
    expected["i"] = 1
    expected["x"] = 20
    assert _project_state(forward_result.state, core.variables) == expected
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_dynamic_pointer_alias_write_round_trip():
    source = """
    void step(void) {
        int a[3];
        int *p;
        int i;
        a[0] = 10;
        a[1] = 20;
        a[2] = 30;
        i = 2;
        p = &a[i];
        *p = 99;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {name: 0 for name in core.variables}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    expected = {name: 0 for name in core.variables}
    expected["a__0"] = 10
    expected["a__1"] = 20
    expected["a__2"] = 99
    expected["i"] = 2
    assert _project_state(forward_result.state, core.variables) == expected
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_dynamic_pointer_alias_arithmetic_round_trip():
    source = """
    void step(void) {
        int a[4];
        int *p;
        int i;
        int x;
        int y;
        a[0] = 10;
        a[1] = 20;
        a[2] = 30;
        a[3] = 40;
        i = 1;
        p = &a[i];
        x = *p;
        p = p + 2;
        y = *p;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {name: 0 for name in core.variables}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    expected = {name: 0 for name in core.variables}
    expected["a__0"] = 10
    expected["a__1"] = 20
    expected["a__2"] = 30
    expected["a__3"] = 40
    expected["i"] = 1
    expected["x"] = 20
    expected["y"] = 40
    assert _project_state(forward_result.state, core.variables) == expected
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()
