import pytest

from rcc import (
    History,
    VerificationError,
    format_verification_failure,
    format_verification_summary,
    parse_program,
    verification_failure_to_dict,
    verify_program,
)


def test_verify_program_reports_python_round_trip_summary():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            if (x < y) {
                x += y;
            } else {
                y = 0;
            }
            while (x < 3) {
                x++;
            }
        }
        """
    )

    summary = verify_program(program, trials=8, seed=13, init_min=-2, init_max=4)

    assert summary.program_name == "step"
    assert summary.trials == 8
    assert summary.seed == 13
    assert summary.init_min == -2
    assert summary.init_max == 4
    assert summary.checked_codegen is False
    assert summary.max_value_log >= 0
    assert summary.max_branch_log >= 0
    assert summary.max_loop_log >= 0

    rendered = format_verification_summary(summary)
    assert "state_projection: user_variables" in rendered
    assert "python_round_trip: ok" in rendered
    assert "codegen_differential: skipped" in rendered


def test_verify_program_can_check_codegen():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            do {
                y += x;
                x++;
            } while (x < 3 && y < 8);
        }
        """
    )

    summary = verify_program(program, trials=5, seed=21, check_codegen=True)

    assert summary.checked_codegen is True
    assert "codegen_differential: ok" in format_verification_summary(summary)


def test_verify_program_can_check_codegen_with_float_state():
    program = parse_program(
        """
        float g = 1.5;

        float step(float x) {
            float y;
            y = x + g;
            if (y > 3.0) {
                y = y / 2.0;
            }
            return y;
        }
        """
    )

    summary = verify_program(program, trials=4, seed=7, init_min=0, init_max=3, check_codegen=True)

    assert summary.checked_codegen is True
    assert "codegen_differential: ok" in format_verification_summary(summary)


def test_verify_codegen_with_dynamic_pointer_in_loop():
    program = parse_program(
        """
        void step(void) {
            int a[4];
            int *p;
            int i;
            i = 0;
            while (i < 4) {
                p = &a[i];
                *p = i;
                i = i + 1;
            }
        }
        """
    )

    summary = verify_program(program, trials=3, seed=0, init_min=0, init_max=3, check_codegen=True)

    assert summary.checked_codegen is True


def test_verify_codegen_with_goto_from_loop():
    program = parse_program(
        """
        void step(void) {
            int x; x = 5;
            while (x > 0) {
                if (x == 2) { goto done; }
                x = x - 1;
            }
            done: x = x + 100;
        }
        """
    )

    summary = verify_program(program, trials=5, seed=0, check_codegen=True)

    assert summary.checked_codegen is True


def test_verify_codegen_with_double_type():
    program = parse_program(
        """
        void step(void) {
            double x;
            double y;
            x = 1.5;
            y = x + 0.5;
            y += 1.0;
        }
        """
    )

    summary = verify_program(program, trials=3, seed=0, init_min=0, init_max=3, check_codegen=True)

    assert summary.checked_codegen is True


def test_verify_program_generates_fractional_float_initial_state(monkeypatch):
    program = parse_program(
        """
        float step(float x) {
            return x;
        }
        """
    )
    captured_states: list[dict[str, int | float]] = []

    def fake_execute_program(program, initial_state=None, history=None):
        assert initial_state is not None
        captured_states.append(dict(initial_state))
        result_history = history if history is not None else History()

        class Result:
            state = dict(initial_state)
            history = result_history

        return Result()

    monkeypatch.setattr("rcc.verify.execute_program", fake_execute_program)

    summary = verify_program(program, trials=1, seed=1, init_min=0, init_max=3)

    assert summary.trials == 1
    assert captured_states
    assert isinstance(captured_states[0]["x"], float)
    assert captured_states[0]["x"] != int(captured_states[0]["x"])


def test_verify_program_accepts_helper_call_round_trip():
    program = parse_program(
        """
        int add_or_sub(int x, int y) {
            if (x < y) {
                return x + y;
            }
            return x - y;
        }

        void step(int x) {
            int y;
            y = add_or_sub(x, 2);
            if (y > 0) {
                x += y;
            } else {
                x = 0;
            }
        }
        """
    )

    summary = verify_program(program, trials=6, seed=5, init_min=-1, init_max=3)

    assert summary.program_name == "step"
    assert summary.checked_codegen is False
    assert "python_round_trip: ok" in format_verification_summary(summary)


def test_verify_program_validates_trial_configuration():
    program = parse_program(
        """
        void step(void) {
            int x;
            x = 1;
        }
        """
    )

    with pytest.raises(ValueError):
        verify_program(program, trials=0)
    with pytest.raises(ValueError):
        verify_program(program, init_min=2, init_max=1)


def test_verify_program_raises_structured_failure_for_codegen_mismatch(monkeypatch):
    program = parse_program(
        """
        void step(void) {
            int x;
            if (x < 1) {
                x++;
            }
        }
        """
    )

    class DummyCompiledDriver:
        binary_path = None

        def cleanup(self) -> None:
            return None

    monkeypatch.setattr("rcc.verify._compile_driver", lambda program: DummyCompiledDriver())
    monkeypatch.setattr(
        "rcc.verify._run_driver",
        lambda binary_path, variable_names, initial_state: {
            "forward_state": {"x": 1},
            "forward_logs": {"value": 0, "branch": 1, "loop": 0},
            "reverse_state": {"x": 0},
            "reverse_logs": {"value": 1, "branch": 0, "loop": 0},
        },
    )

    with pytest.raises(VerificationError) as excinfo:
        verify_program(program, trials=1, seed=0, init_min=0, init_max=0, check_codegen=True)

    failure = excinfo.value.failure
    assert failure is not None
    assert failure.heading == "generated C reverse log mismatch"
    assert failure.trial_index == 1
    assert failure.initial_state == {"x": 0}
    assert failure.checked_codegen is True
    assert failure.codegen_observation is not None
    assert "program step" in failure.original_trace
    assert "program step_forward" in failure.forward_trace
    assert "program step_reverse" in failure.reverse_trace

    rendered = format_verification_failure(failure)
    payload = verification_failure_to_dict(failure)
    assert "generated C reverse log mismatch" in rendered
    assert payload["heading"] == "generated C reverse log mismatch"
    assert payload["codegen_observation"]["reverse_logs"]["value"] == 1
