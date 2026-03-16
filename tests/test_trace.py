from __future__ import annotations

from rcc import (
    build_forward_program,
    build_reverse_program,
    format_trace,
    parse_program,
    trace_to_dict,
    trace_program,
)


def test_trace_program_records_original_execution_steps():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            y = 1;
            if (x < 1) {
                x += y;
            } else {
                x = 0;
            }
        }
        """
    )

    trace = trace_program(program, initial_state={"x": 0})
    rendered = format_trace(trace)

    assert trace.program_name == "step"
    assert trace.state["x"] == 1
    assert trace.history.value_log == []
    assert "program step" in rendered
    assert "y := 1 -> 1" in rendered
    assert "if (x < 1) -> then" in rendered
    assert "x += y -> 1" in rendered
    assert "final_logs value=0 branch=0 loop=0" in rendered


def test_trace_program_shows_forward_and_reverse_history_flow():
    program = parse_program(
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
        """
    )

    forward_program = build_forward_program(program)
    reverse_program = build_reverse_program(program)

    forward_trace = trace_program(forward_program, initial_state={"x": 0, "y": 0})
    reverse_trace = trace_program(
        reverse_program,
        initial_state=forward_trace.state,
        history=forward_trace.history,
    )

    assert "save_value y -> 0" in format_trace(forward_trace)
    assert "push_branch 1" in format_trace(forward_trace)
    assert "push_loop_count __rcc_loop_count -> 2" in format_trace(forward_trace)
    assert len(forward_trace.history.value_log) == 1
    assert len(forward_trace.history.branch_log) == 1
    assert len(forward_trace.history.loop_log) == 1

    rendered_reverse = format_trace(reverse_trace)
    assert "while_from_log pop __rcc_loop_count -> 2" in rendered_reverse
    assert "if_from_log -> then" in rendered_reverse
    assert "restore_value y -> 0" in rendered_reverse
    assert reverse_trace.state["x"] == 0
    assert reverse_trace.state["y"] == 0
    assert reverse_trace.history.value_log == []
    assert reverse_trace.history.branch_log == []
    assert reverse_trace.history.loop_log == []


def test_trace_to_dict_returns_machine_readable_trace():
    program = parse_program(
        """
        void step(void) {
            int x;
            x = 1;
            while (x < 3) {
                x++;
            }
        }
        """
    )

    trace = trace_program(program)
    payload = trace_to_dict(trace)

    assert payload["program_name"] == "step"
    assert payload["variables"] == ["x"]
    assert payload["final_state"] == {"x": 3}
    assert payload["final_logs"] == {"value": 0, "branch": 0, "loop": 0}
    assert payload["events"][0]["message"] == "x := 1 -> 1"
    assert payload["events"][1]["logs"] == {"value": 0, "branch": 0, "loop": 0}
