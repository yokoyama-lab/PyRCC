from rcc import build_report, format_report, parse_program, report_to_dict


def test_build_report_classifies_assignments_and_control_sites():
    program = parse_program(
        """
        void step(void) {
            int x = 1;
            int y = 2;
            if (x) {
                int x = 3;
                x += 4;
            } else {
                y *= x;
            }
            while (y) {
                y--;
            }
        }
        """
    )

    report = build_report(program)

    assert report.program_name == "step"
    assert [variable.internal_name for variable in report.variables] == ["x", "y", "x__1"]
    assert report.variables[2].source_name == "x"
    assert report.variables[2].alpha_renamed is True
    assert report.variables[2].coord is not None

    assert [assignment.classification for assignment in report.assignments] == [
        "logged_assignment",
        "logged_assignment",
        "logged_assignment",
        "reversible_update",
        "logged_assignment",
        "reversible_update",
    ]
    assert report.assignments[3].history == "none"
    assert "multiplicative updates" in report.assignments[4].reason
    assert report.assignments[4].coord is not None

    assert [site.kind for site in report.control_sites] == ["if", "while"]
    assert report.control_sites[0].history == "branch_log"
    assert report.control_sites[1].history == "loop_log"
    assert report.control_sites[0].coord is not None
    assert report.control_sites[1].coord is not None


def test_format_report_includes_sections_and_alpha_renaming():
    program = parse_program(
        """
        void step(void) {
            int x = 1;
            if (x == 1) {
                int x = 2;
                x = x + 1;
            }
        }
        """
    )

    rendered = format_report(build_report(program))

    assert "program step" in rendered
    assert "summary" in rendered
    assert "variable_lowering" in rendered
    assert "x -> x__1 [block_local] alpha_renamed=yes" in rendered
    assert "assignment_classification" in rendered
    assert "classification: reversible_update" in rendered
    assert "control_history" in rendered
    assert "history: branch_log" in rendered


def test_report_formats_compound_conditions():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            while (x && !(y == 0 || x < y)) {
                y--;
            }
        }
        """
    )

    rendered = format_report(build_report(program))

    assert "while ((x != 0) && (!((y == 0) || (x < y))))" in rendered
    assert "history: loop_log" in rendered


def test_report_formats_ternary_assignments():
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

    rendered = format_report(build_report(program))

    assert "x := (y ? z : 3)" in rendered


def test_report_includes_global_initializer_values():
    program = parse_program(
        """
        int g = 7;

        void step(void) {
            int x;
            x = g;
        }
        """
    )

    rendered = format_report(build_report(program))

    assert "g -> g [global] alpha_renamed=no init=7" in rendered


def test_report_to_dict_exposes_summary_and_machine_readable_fields():
    program = parse_program(
        """
        void step(void) {
            int x;
            x *= 2;
            while (x) {
                x--;
            }
        }
        """
    )

    payload = report_to_dict(build_report(program))

    assert payload["program_name"] == "step"
    assert payload["summary"] == {
        "variable_count": 1,
        "assignment_count": 2,
        "reversible_assignment_count": 1,
        "logged_assignment_count": 1,
        "branch_site_count": 0,
        "loop_site_count": 1,
    }
    assert payload["assignments"][0]["classification"] == "logged_assignment"
    assert payload["assignments"][0]["history"] == "value_log"
    assert payload["control_sites"][0]["kind"] == "while"


def test_paper_core_report_uses_reversible_and_history_terms():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            x = 1;
            if (x < 2) {
                y = y + 1;
            }
            while (x < 3) {
                x = x + 1;
            }
        }
        """,
        paper_core=True,
    )

    rendered = format_report(build_report(program))

    assert "reversible_update" in rendered
    assert "history: branch_log" in rendered
    assert "history: loop_log" in rendered
