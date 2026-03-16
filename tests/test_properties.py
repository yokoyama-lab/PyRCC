from __future__ import annotations

import random

from rcc import History, build_forward_program, build_reverse_program, execute_program, parse_program


def test_randomized_if_round_trip_properties():
    _assert_round_trip_properties(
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
        seed=17,
        trials=50,
    )


def test_randomized_while_round_trip_properties():
    _assert_round_trip_properties(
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
        seed=29,
        trials=50,
    )


def test_randomized_shadowing_round_trip_properties():
    _assert_round_trip_properties(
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
        seed=43,
        trials=50,
    )


def test_randomized_compound_condition_round_trip_properties():
    _assert_round_trip_properties(
        """
        void step(void) {
            int x;
            int y;
            int z;
            if (x && !(y == 0 || z < x)) {
                y = y + 1;
            } else {
                z = 0;
            }
            while ((x < 2 && y) || !z) {
                x = x + 1;
                if (x > 3) {
                    y = 0;
                    z = 1;
                } else {
                    y--;
                }
            }
        }
        """,
        seed=59,
        trials=50,
    )


def test_randomized_do_while_round_trip_properties():
    _assert_round_trip_properties(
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
        seed=71,
        trials=50,
    )


def test_randomized_multi_expression_for_round_trip_properties():
    _assert_round_trip_properties(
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
        seed=83,
        trials=50,
    )


def test_randomized_boolean_rhs_round_trip_properties():
    _assert_round_trip_properties(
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
        seed=97,
        trials=50,
    )


def test_randomized_ternary_expression_round_trip_properties():
    _assert_round_trip_properties(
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
        seed=109,
        trials=50,
    )


def test_randomized_prefix_effect_expression_round_trip_properties():
    _assert_round_trip_properties(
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
        seed=127,
        trials=50,
    )


def test_randomized_prefix_effect_loop_condition_round_trip_properties():
    _assert_round_trip_properties(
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
        seed=139,
        trials=50,
    )


def test_randomized_assignment_expression_round_trip_properties():
    _assert_round_trip_properties(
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
        seed=151,
        trials=50,
    )


def test_randomized_postfix_expression_round_trip_properties():
    _assert_round_trip_properties(
        """
        void step(void) {
            int x;
            int y;
            int z = x++ + 1;
            y = x++ + z;
            z += y--;
        }
        """,
        seed=163,
        trials=50,
    )


def _assert_round_trip_properties(source: str, *, seed: int, trials: int) -> None:
    rng = random.Random(seed)
    core = parse_program(source)
    forward = build_forward_program(core)
    reverse = build_reverse_program(core)

    for _ in range(trials):
        initial_state = {name: rng.randint(-3, 5) for name in core.variables}

        original_result = execute_program(core, initial_state=initial_state)
        forward_result = execute_program(forward, initial_state=initial_state)

        assert _project_state(forward_result.state, core.variables) == original_result.state

        reverse_result = execute_program(
            reverse,
            initial_state=forward_result.state,
            history=forward_result.history,
        )
        assert _project_state(reverse_result.state, core.variables) == initial_state
        assert reverse_result.history == History()


def _project_state(state: dict[str, int], names: tuple[str, ...]) -> dict[str, int]:
    return {name: state[name] for name in names}
