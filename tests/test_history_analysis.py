from __future__ import annotations

from rcc import parse_program
from rcc.history_analysis import HistoryShape, analyze_history_shape


def test_empty_program_has_zero_shape():
    program = parse_program("void step(void) {}")
    shape = analyze_history_shape(program)
    assert shape == HistoryShape(value_count=0, branch_count=0, loop_count=0, has_loops=False)
    assert shape.is_static


def test_set_assignments_counted():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            x = 1;
            y = 2;
        }
        """
    )
    shape = analyze_history_shape(program)
    assert shape.value_count == 2
    assert shape.branch_count == 0
    assert shape.loop_count == 0
    assert shape.is_static


def test_update_assignments_not_counted():
    program = parse_program(
        """
        void step(void) {
            int x;
            x = 0;
            x += 1;
            x -= 1;
        }
        """
    )
    shape = analyze_history_shape(program)
    # only the SET assignment (x = 0) counts
    assert shape.value_count == 1
    assert shape.branch_count == 0


def test_if_statement_counts_one_branch_entry():
    program = parse_program(
        """
        void step(void) {
            int x;
            if (x == 0) {
                x = 1;
            } else {
                x = 2;
            }
        }
        """
    )
    shape = analyze_history_shape(program)
    assert shape.branch_count == 1
    # both branches have 1 SET; worst case = 1
    assert shape.value_count == 1
    assert shape.is_static


def test_if_takes_max_over_branches_for_value():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            int z;
            if (x == 0) {
                y = 1;
                z = 2;
            } else {
                x = 3;
            }
        }
        """
    )
    shape = analyze_history_shape(program)
    # then: 2 SET assignments; else: 1 SET assignment → max = 2
    assert shape.value_count == 2
    assert shape.branch_count == 1


def test_nested_ifs_accumulate_branch_count():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            if (x == 0) {
                if (y == 0) {
                    x = 1;
                } else {
                    y = 2;
                }
            } else {
                x = 3;
            }
        }
        """
    )
    shape = analyze_history_shape(program)
    # outer if: 1 branch entry + max(inner_if_shape, else_shape)
    # inner if: 1 branch entry + max(1 value, 1 value) = 1 branch entry
    # else: 1 value entry, 0 branches
    # max(inner, else) = inner → branch_count = 1 + 1 = 2
    assert shape.branch_count == 2
    assert shape.value_count == 1


def test_sequential_ifs_sum_branch_count():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            if (x == 0) {
                x = 1;
            } else {
                x = 2;
            }
            if (y == 0) {
                y = 3;
            } else {
                y = 4;
            }
        }
        """
    )
    shape = analyze_history_shape(program)
    # two sequential if statements → 2 branch entries
    assert shape.branch_count == 2
    # each if: max(1, 1) = 1 value; sequential sum = 2
    assert shape.value_count == 2


def test_while_loop_sets_has_loops():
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
    shape = analyze_history_shape(program)
    assert shape.has_loops is True
    assert shape.is_static is False
    assert shape.loop_count == 1


def test_if_containing_while_sets_has_loops():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            if (x == 0) {
                while (y > 0) {
                    y -= 1;
                }
            } else {
                x = 1;
            }
        }
        """
    )
    shape = analyze_history_shape(program)
    assert shape.has_loops is True
    assert shape.is_static is False


def test_branch_words_for_small_count():
    shape = HistoryShape(value_count=0, branch_count=3, loop_count=0, has_loops=False)
    assert shape.branch_words == 1


def test_branch_words_for_exactly_32():
    shape = HistoryShape(value_count=0, branch_count=32, loop_count=0, has_loops=False)
    assert shape.branch_words == 1


def test_branch_words_for_33():
    shape = HistoryShape(value_count=0, branch_count=33, loop_count=0, has_loops=False)
    assert shape.branch_words == 2


def test_branch_words_for_zero_is_one():
    shape = HistoryShape(value_count=0, branch_count=0, loop_count=0, has_loops=False)
    assert shape.branch_words == 1
