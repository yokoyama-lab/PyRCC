import pytest

from rcc import History, build_forward_program, build_reverse_program, execute_program, parse_program
from rcc.errors import ValidationError


def _project_state(state, names):
    return {name: state[name] for name in names}


def test_forward_while_matches_original_and_records_count():
    source = """
    void step(void) {
        int x;
        int y;
        x = 0;
        y = 2;
        while (x < 3) {
            x = x + 1;
            y = y + x;
        }
    }
    """
    core = parse_program(source)
    original = execute_program(core)
    forward = build_forward_program(core)
    instrumented = execute_program(forward)

    assert instrumented.state["x"] == original.state["x"] == 3
    assert instrumented.state["y"] == original.state["y"] == 8
    assert instrumented.history.loop_log == [3]


def test_while_with_break_and_continue_round_trip():
    source = """
    void step(void) {
        int x;
        int y;
        while (x < 5) {
            if (x == 2) {
                break;
            }
            x++;
            if (x < 3) {
                continue;
            }
            y += x;
        }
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

    assert _project_state(forward_result.state, core.variables) == {"x": 2, "y": 0}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_reverse_restores_state_for_nested_if_and_while():
    source = """
    void step(void) {
        int x;
        int y;
        x = 0;
        y = 10;
        while (x < 3) {
            if (y > 8) {
                y = y - 2;
            } else {
                y = 0;
            }
            x = x + 1;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 4, "y": 99}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert forward_result.history.loop_log == [3]
    assert forward_result.history.branch_log == [True, False, False]
    assert _project_state(reverse_result.state, core.variables) == {"x": 4, "y": 99}
    assert reverse_result.history == History()


def test_zero_iteration_loop_still_logs_zero():
    source = """
    void step(void) {
        int x;
        x = 5;
        while (x < 3) {
            x = x + 1;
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

    assert forward_result.history.loop_log == [0]
    assert _project_state(reverse_result.state, core.variables) == {"x": 0}
    assert reverse_result.history == History()


def test_single_iteration_loop_logs_one():
    source = """
    void step(void) {
        int x;
        x = 0;
        while (x < 1) {
            x = x + 1;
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

    assert forward_result.history.loop_log == [1]
    assert _project_state(reverse_result.state, core.variables) == {"x": 0}
    assert reverse_result.history == History()


def test_prefix_effect_while_condition_round_trip():
    source = """
    void step(void) {
        int x;
        while (++x < 3) {
            x = x + 1;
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

    assert forward_result.state["x"] == 3
    assert forward_result.history.loop_log == [1]
    assert _project_state(reverse_result.state, core.variables) == {"x": 0}
    assert reverse_result.history == History()


def test_do_while_round_trip_logs_additional_iterations():
    source = """
    void step(void) {
        int x;
        x = 0;
        do {
            x = x + 1;
        } while (x < 3);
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

    assert forward_result.state["x"] == 3
    assert forward_result.history.loop_log == [2]
    assert _project_state(reverse_result.state, core.variables) == {"x": 0}
    assert reverse_result.history == History()


def test_prefix_effect_do_while_condition_round_trip():
    source = """
    void step(void) {
        int x;
        do {
            x = x + 1;
        } while (++x < 5);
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

    assert forward_result.state["x"] == 6
    assert forward_result.history.loop_log == [2]
    assert _project_state(reverse_result.state, core.variables) == {"x": 0}
    assert reverse_result.history == History()


def test_do_while_with_break_and_continue_round_trip():
    source = """
    void step(void) {
        int x;
        int y;
        do {
            x++;
            if (x == 2) {
                continue;
            }
            if (x == 4) {
                break;
            }
            y += x;
        } while (x < 5);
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

    assert _project_state(forward_result.state, core.variables) == {"x": 4, "y": 4}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_nested_loops_with_break_and_continue_round_trip():
    source = """
    void step(void) {
        int i;
        int j;
        int x;
        for (i = 0; i < 3; i++) {
            j = 0;
            while (j < 4) {
                j++;
                if (j == 2) {
                    continue;
                }
                if (i == 1) {
                    break;
                }
                x += j;
            }
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"i": 0, "j": 0, "x": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"i": 3, "j": 4, "x": 16}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_loop_control_with_nested_block_shadowing_round_trip():
    source = """
    void step(void) {
        int x;
        int y;
        while (x < 3) {
            {
                int y;
                y = x;
                if (y == 1) {
                    x++;
                    continue;
                }
            }
            x++;
            y += x;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 0, "y": 0, "y__1": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 3, "y": 4, "y__1": 2}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_for_and_do_while_with_condition_effects_and_loop_exit_round_trip():
    source = """
    void step(void) {
        int i;
        int x;
        int y;
        for (i = 0; ++x < 5; i++) {
            if (i == 1) {
                continue;
            }
            if (i == 2) {
                break;
            }
            y += x;
        }
        do {
            y += 1;
            if (y == 5) {
                continue;
            }
            if (y > 6) {
                break;
            }
        } while (++x < 7);
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"i": 0, "x": 0, "y": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"i": 2, "x": 7, "y": 5}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_loop_exit_with_helper_calls_round_trip():
    source = """
    int bump(int x) {
        return x + 1;
    }

    void step(void) {
        int x;
        int y;
        while (x < 4) {
            x = bump(x);
            if (x == 2) {
                continue;
            }
            if (x == 4) {
                break;
            }
            y = bump(y);
        }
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

    assert _project_state(forward_result.state, core.variables) == {"x": 4, "y": 2}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_prefix_effect_for_condition_round_trip():
    source = """
    void step(void) {
        int i;
        int x;
        for (i = 0; ++x < 4; i++) {
            x += i;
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

    assert forward_result.state["x"] == 4
    assert forward_result.state["i"] == 2
    assert forward_result.history.loop_log == [2]
    assert _project_state(reverse_result.state, core.variables) == {"i": 0, "x": 0}
    assert reverse_result.history == History()


def test_for_with_break_and_continue_round_trip():
    source = """
    void step(void) {
        int i;
        int x;
        for (i = 0; i < 5; i++) {
            if (i == 2) {
                break;
            }
            if (i == 0) {
                continue;
            }
            x += i;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"i": 0, "x": 0}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"i": 2, "x": 1}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_assignment_expression_while_condition_round_trip():
    source = """
    void step(void) {
        int x;
        int y;
        y = 2;
        while (x = y) {
            y--;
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

    assert forward_result.state["x"] == 0
    assert forward_result.state["y"] == 0
    assert forward_result.history.loop_log == [2]
    assert _project_state(reverse_result.state, core.variables) == {"x": 0, "y": 0}
    assert reverse_result.history == History()


def test_postfix_expression_if_condition_round_trip():
    source = """
    void step(void) {
        int x;
        int y;
        if (x++) {
            y = 1;
        } else {
            y = 2;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 0, "y": 9}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 1, "y": 2}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_postfix_expression_while_condition_round_trip():
    source = """
    void step(void) {
        int x;
        while (x--) {
            x = 0;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 3}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": -1}
    assert forward_result.history.loop_log == [1]
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_postfix_comparison_conditions_round_trip():
    source = """
    void step(void) {
        int x;
        int y;
        if (x++ < y) {
            y = y + 1;
        } else {
            y = 0;
        }
        while (x-- > y) {
            x = y;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 1, "y": 3}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 1, "y": 4}
    assert forward_result.history.branch_log == [True]
    assert forward_result.history.loop_log == [0]
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_postfix_assignment_and_ternary_conditions_round_trip():
    source = """
    void step(void) {
        int x;
        int y;
        int z;
        if (x = y++) {
            z = z + 1;
        } else {
            z = 0;
        }
        if (x++ ? y : z) {
            y = y + 1;
        } else {
            y = 0;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 9, "y": 0, "z": 4}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 1, "y": 0, "z": 0}
    assert forward_result.history.branch_log == [False, False]
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_short_circuit_right_operand_effect_conditions_round_trip():
    source = """
    void step(void) {
        int x;
        int y;
        if (y && ++x) {
            y = y + 1;
        } else {
            y = 0;
        }
        if (y || x++) {
            x = x + 1;
        } else {
            x = 0;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 0, "y": 1}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 2, "y": 2}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_effectful_ternary_branch_expressions_round_trip():
    source = """
    void step(void) {
        int c;
        int x;
        int y;
        y = c ? ++x : 0;
        if (c ? x++ : y) {
            y = y + 1;
        } else {
            y = 0;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"c": 1, "x": 2, "y": 9}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"c": 1, "x": 4, "y": 4}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_bitwise_and_shift_expressions_round_trip():
    source = """
    int g = (1 << 3) | 2;

    void step(void) {
        int x;
        int y;
        x = (y & 3) ^ (g >> 1);
        y = ~x | (g << 1);
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"g": 10, "x": 1, "y": 6}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"g": 10, "x": 7, "y": -4}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_division_and_remainder_expressions_round_trip():
    source = """
    int g = (-7 / 3) + (-7 % 3);

    void step(void) {
        int x;
        int y;
        x = y / 3;
        y = x % 3;
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"g": -3, "x": 5, "y": -7}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"g": -3, "x": -2, "y": -2}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_comma_operator_expressions_round_trip():
    source = """
    void step(void) {
        int x;
        int y;
        y = (x = 1, x + 2);
        if (x = 0, y) {
            x = 3;
        } else {
            x = 4;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    initial_state = {"x": 9, "y": 8}
    forward_result = execute_program(forward, initial_state=initial_state)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )

    assert _project_state(forward_result.state, core.variables) == {"x": 3, "y": 3}
    assert _project_state(reverse_result.state, core.variables) == initial_state
    assert reverse_result.history == History()


def test_nested_loops_record_counts_in_execution_order():
    source = """
    void step(void) {
        int x;
        int y;
        x = 0;
        y = 0;
        while (x < 2) {
            y = 0;
            while (y < 3) {
                y = y + 1;
            }
            x = x + 1;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    forward_result = execute_program(forward)
    assert forward_result.history.loop_log == [3, 3, 2]

    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )
    assert _project_state(reverse_result.state, core.variables) == {"x": 0, "y": 0}
    assert reverse_result.history == History()


def test_loop_counter_name_collision_uses_fresh_temp():
    source = """
    void step(void) {
        int __rcc_loop_count;
        __rcc_loop_count = 7;
        while (__rcc_loop_count < 9) {
            __rcc_loop_count = __rcc_loop_count + 1;
        }
    }
    """
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    assert "__rcc_loop_count_1" in forward.state_variables
    assert "__rcc_loop_count_1" in reverse.state_variables

    forward_result = execute_program(forward)
    reverse_result = execute_program(
        reverse,
        initial_state=forward_result.state,
        history=forward_result.history,
    )
    assert _project_state(reverse_result.state, core.variables) == {"__rcc_loop_count": 0}
    assert reverse_result.history == History()


def test_reverse_requires_loop_history():
    source = """
    void step(void) {
        int x;
        while (x < 1) {
            x = x + 1;
        }
    }
    """
    core = parse_program(source)
    reverse = build_reverse_program(core)

    with pytest.raises(ValidationError):
        execute_program(reverse, initial_state={"x": 1, "__rcc_loop_count": 0}, history=History())
