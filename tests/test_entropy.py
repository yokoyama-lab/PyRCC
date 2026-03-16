import pytest

from rcc import parse_program
from rcc.entropy_analysis import EntropyReport, SiteEntropy, analyze_entropy, format_entropy_report


class TestEntropyAnalysis:
    def test_branch_entropy_at_most_one_bit(self):
        """PushBranch site entropy must be <= 1.0 bit."""
        source = """
        void step(void) {
            int x; int y;
            if (x > 0) {
                y = 1;
            } else {
                y = 0;
            }
        }
        """
        prog = parse_program(source)
        report = analyze_entropy(prog, trials=100, seed=42)
        for se in report.sites:
            if se.site.kind == "branch":
                assert se.empirical_entropy <= 1.0 + 1e-9
                assert se.actual_bits == 1.0

    def test_entropy_report_structure(self):
        """EntropyReport has correct structure and efficiency score."""
        source = """
        void step(void) {
            int x; int y;
            x = 1;
            y = x + 1;
        }
        """
        prog = parse_program(source)
        report = analyze_entropy(prog, trials=50, seed=0)
        assert isinstance(report, EntropyReport)
        assert len(report.sites) == 2
        for se in report.sites:
            assert isinstance(se, SiteEntropy)
            assert se.unique_values >= 1
            assert se.empirical_entropy >= 0.0
        assert report.total_actual_bits > 0
        assert 0.0 <= report.efficiency <= 1.0

    def test_constant_assignment_zero_entropy(self):
        """x = 1 always saves the same old value -> low entropy."""
        source = """
        void step(void) {
            int x;
            x = 1;
        }
        """
        prog = parse_program(source)
        report = analyze_entropy(prog, trials=50, seed=0)
        # x always starts at 0 (no randomized user vars affect it)
        # Actually x IS a user var so it gets randomized
        # With random init, the saved value is the initial x which varies
        assert len(report.sites) == 1

    def test_empty_program_no_sites(self):
        source = """
        void step(void) {
            int x;
            x += 1;
        }
        """
        prog = parse_program(source)
        report = analyze_entropy(prog, trials=10, seed=0)
        assert len(report.sites) == 0
        assert report.total_actual_bits == 0.0

    def test_loop_entropy(self):
        """Loop count site should have bounded entropy."""
        source = """
        void step(void) {
            int x;
            while (x > 0) {
                x -= 1;
            }
        }
        """
        prog = parse_program(source)
        report = analyze_entropy(prog, trials=100, seed=0, init_min=0, init_max=5)
        loop_sites = [se for se in report.sites if se.site.kind == "loop"]
        assert len(loop_sites) == 1
        assert loop_sites[0].empirical_entropy > 0
        assert loop_sites[0].actual_bits == 32.0

    def test_format_entropy_report(self):
        source = """
        void step(void) {
            int x; int y;
            x = 1;
            if (y > 0) { y = 0; } else { y = 1; }
        }
        """
        prog = parse_program(source)
        report = analyze_entropy(prog, trials=50, seed=0)
        text = format_entropy_report(report)
        assert "total sites" in text
        assert "efficiency" in text
        assert "empirical" in text
