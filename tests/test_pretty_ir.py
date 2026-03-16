from rcc import build_forward_program, build_reverse_program, format_program, parse_program


def test_format_program_renders_core_ir():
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

    rendered = format_program(program)

    assert "program step(x:local)" in rendered
    assert "x := 1" in rendered
    assert "if (x == 1) {" in rendered
    assert "x += 2" in rendered


def test_format_program_renders_forward_and_reverse_markers():
    program = parse_program(
        """
        void step(void) {
            int x;
            while (x < 2) {
                x = x + 1;
            }
        }
        """
    )

    forward = format_program(build_forward_program(program))
    reverse = format_program(build_reverse_program(program))

    assert "program step_forward(x:local, __rcc_loop_count:temp_loop_counter)" in forward
    assert "__rcc_loop_count := 0" in forward
    assert "push_loop_count __rcc_loop_count" in forward
    assert "while_from_log __rcc_loop_count" in reverse


def test_format_program_renders_compound_conditions():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            if (x && !(y == 0 || x < y)) {
                x = 1;
            }
        }
        """
    )

    rendered = format_program(program)

    assert "if ((x != 0) && (!((y == 0) || (x < y)))) {" in rendered


def test_format_program_renders_ternary_expressions():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            int z;
            x = y ? z : 3;
        }
        """
    )

    rendered = format_program(program)

    assert "x := (y ? z : 3)" in rendered


def test_format_program_renders_global_initializers():
    program = parse_program(
        """
        int g = 7;

        void step(void) {
            int x;
            x = g;
        }
        """
    )

    rendered = format_program(program)

    assert "program step(g:global=7, x:local)" in rendered
