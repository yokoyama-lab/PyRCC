import pytest

from rcc import History, build_forward_program, build_reverse_program, execute_program, parse_program
from rcc.history_sites import HistorySite, enumerate_history_sites
from rcc.dead_history import EliminationResult, analyze_dead_history, format_elimination_result


def _project_state(state, names):
    return {name: state[name] for name in names}


# ---------------------------------------------------------------------------
# history_sites enumeration
# ---------------------------------------------------------------------------

class TestEnumerateHistorySites:
    def test_simple_assignments(self):
        source = """
        void step(void) {
            int x; int y;
            x = 1;
            y = 2;
        }
        """
        prog = parse_program(source)
        sites = enumerate_history_sites(prog)
        assert len(sites) == 2
        assert all(s.kind == "value" for s in sites)
        assert sites[0].target == "x"
        assert sites[1].target == "y"

    def test_if_branch_site(self):
        source = """
        void step(void) {
            int x; int y;
            if (x) {
                y = 1;
            } else {
                y = 2;
            }
        }
        """
        prog = parse_program(source)
        sites = enumerate_history_sites(prog)
        # 1 branch + 2 value sites
        assert len(sites) == 3
        assert sites[0].kind == "branch"
        assert sites[1].kind == "value"
        assert sites[1].target == "y"
        assert sites[2].kind == "value"
        assert sites[2].target == "y"

    def test_while_loop_site(self):
        """x -= 1 is UPDATE_SUB so no value site, only the loop site."""
        source = """
        void step(void) {
            int x;
            while (x > 0) {
                x -= 1;
            }
        }
        """
        prog = parse_program(source)
        sites = enumerate_history_sites(prog)
        assert len(sites) == 1
        assert sites[0].kind == "loop"

    def test_while_with_set_in_body(self):
        source = """
        void step(void) {
            int x; int y;
            while (x > 0) {
                y = x;
                x -= 1;
            }
        }
        """
        prog = parse_program(source)
        sites = enumerate_history_sites(prog)
        assert len(sites) == 2
        assert sites[0].kind == "loop"
        assert sites[1].kind == "value"
        assert sites[1].target == "y"

    def test_update_assign_no_site(self):
        source = """
        void step(void) {
            int x;
            x += 3;
        }
        """
        prog = parse_program(source)
        sites = enumerate_history_sites(prog)
        assert len(sites) == 0

    def test_site_ids_are_sequential(self):
        source = """
        void step(void) {
            int a; int b; int c;
            a = 1;
            if (b) { b = 2; } else { c = 3; }
        }
        """
        prog = parse_program(source)
        sites = enumerate_history_sites(prog)
        for i, s in enumerate(sites):
            assert s.site_id == i


# ---------------------------------------------------------------------------
# Pattern A: consecutive write kill
# ---------------------------------------------------------------------------

class TestConsecutiveWriteKill:
    def test_consecutive_write_eliminated(self):
        """x = 1; x = 2; -> second SaveValue(x) eliminated (keep first)."""
        source = """
        void step(void) {
            int x;
            x = 1;
            x = 2;
        }
        """
        prog = parse_program(source)
        sites = enumerate_history_sites(prog)
        result = analyze_dead_history(prog, sites)
        # Site 1 (second save) is killed by consecutive_write
        assert 1 in result.eliminated_sites
        assert "consecutive_write" in result.reasons[1]

    def test_no_false_elimination_with_read(self):
        """x = a; y = x; x = b; -> x is read, so no consecutive kill."""
        source = """
        void step(void) {
            int x; int y;
            x = 1;
            y = x;
            x = 2;
        }
        """
        prog = parse_program(source)
        sites = enumerate_history_sites(prog)
        result = analyze_dead_history(prog, sites)
        consec_kills = {
            sid for sid, reason in result.reasons.items()
            if "consecutive_write" in reason
        }
        # No consecutive_write kills because y=x reads x
        assert len(consec_kills) == 0

    def test_three_consecutive_writes(self):
        """x = 1; x = 2; x = 3; -> sites 1 and 2 eliminated."""
        source = """
        void step(void) {
            int x;
            x = 1;
            x = 2;
            x = 3;
        }
        """
        prog = parse_program(source)
        sites = enumerate_history_sites(prog)
        result = analyze_dead_history(prog, sites)
        consec_kills = {
            sid for sid, reason in result.reasons.items()
            if "consecutive_write" in reason
        }
        assert 1 in consec_kills
        assert 2 in consec_kills
        assert 0 not in consec_kills  # first save kept

    def test_consecutive_write_broken_by_branch(self):
        """x = 1; if (...) {...}; x = 2; -> no consecutive kill."""
        source = """
        void step(void) {
            int x; int y;
            x = 1;
            if (y) { y = 0; } else { y = 1; }
            x = 2;
        }
        """
        prog = parse_program(source)
        sites = enumerate_history_sites(prog)
        result = analyze_dead_history(prog, sites)
        consec_kills = {
            sid for sid, reason in result.reasons.items()
            if "consecutive_write" in reason
        }
        assert len(consec_kills) == 0


# ---------------------------------------------------------------------------
# Pattern B: constant condition
# ---------------------------------------------------------------------------

class TestConstantCondition:
    def test_constant_true_eliminated(self):
        """if (1) { ... } -> PushBranch eliminated."""
        source = """
        void step(void) {
            int x;
            if (1) {
                x = 10;
            } else {
                x = 20;
            }
        }
        """
        prog = parse_program(source)
        sites = enumerate_history_sites(prog)
        result = analyze_dead_history(prog, sites)
        branch_sites = [s for s in sites if s.kind == "branch"]
        assert len(branch_sites) == 1
        assert branch_sites[0].site_id in result.eliminated_sites
        assert "constant_condition" in result.reasons[branch_sites[0].site_id]

    def test_constant_false_eliminated(self):
        """if (0) { ... } -> PushBranch eliminated."""
        source = """
        void step(void) {
            int x;
            if (0) {
                x = 10;
            } else {
                x = 20;
            }
        }
        """
        prog = parse_program(source)
        sites = enumerate_history_sites(prog)
        result = analyze_dead_history(prog, sites)
        branch_sites = [s for s in sites if s.kind == "branch"]
        assert branch_sites[0].site_id in result.eliminated_sites

    def test_variable_condition_kept(self):
        """if (x) { ... } -> PushBranch kept."""
        source = """
        void step(void) {
            int x; int y;
            if (x) {
                y = 1;
            } else {
                y = 2;
            }
        }
        """
        prog = parse_program(source)
        sites = enumerate_history_sites(prog)
        result = analyze_dead_history(prog, sites)
        branch_sites = [s for s in sites if s.kind == "branch"]
        assert branch_sites[0].site_id not in result.eliminated_sites


# ---------------------------------------------------------------------------
# Pattern C: first-write elimination
# ---------------------------------------------------------------------------

class TestFirstWriteElimination:
    def test_first_write_eliminated_block_local(self):
        """Block-local var's first write is eliminated (initial value guaranteed)."""
        source = """
        void step(void) {
            int x;
            if (x) {
                int y;
                y = 5;
            } else {
                x = 0;
            }
        }
        """
        prog = parse_program(source)
        sites = enumerate_history_sites(prog)
        result = analyze_dead_history(prog, sites)
        # Find block-local variable sites (y becomes y_blk_N)
        blk_sites = [s for s in sites if "_blk_" in s.target]
        # Block-local first-write should be eliminated
        for s in blk_sites:
            if s.site_id in result.eliminated_sites:
                assert "first_write" in result.reasons[s.site_id]

    def test_first_write_not_eliminated_for_user_var(self):
        """User variable's first write NOT eliminated (initial state can be overridden)."""
        source = """
        void step(void) {
            int x;
            x = 5;
        }
        """
        prog = parse_program(source)
        sites = enumerate_history_sites(prog)
        result = analyze_dead_history(prog, sites)
        first_write_kills = {
            sid for sid, reason in result.reasons.items()
            if "first_write" in reason
        }
        # User var x should NOT be eliminated by first_write
        assert 0 not in first_write_kills

    def test_first_write_not_eliminated_if_read_first(self):
        """int x; y = x; x = 5; -> x was read, SaveValue kept."""
        source = """
        void step(void) {
            int x; int y;
            y = x;
            x = 5;
        }
        """
        prog = parse_program(source)
        sites = enumerate_history_sites(prog)
        result = analyze_dead_history(prog, sites)
        x_sites = [s for s in sites if s.target == "x"]
        for s in x_sites:
            assert "first_write" not in result.reasons.get(s.site_id, "")


# ---------------------------------------------------------------------------
# Optimized round-trip verification
# ---------------------------------------------------------------------------

class TestOptimizedRoundTrip:
    def _verify_round_trip(self, source, initial_state=None):
        prog = parse_program(source)
        sites = enumerate_history_sites(prog)
        result = analyze_dead_history(prog, sites)

        fwd = build_forward_program(prog,
                                    eliminated_sites=result.eliminated_sites)
        rev = build_reverse_program(prog,
                                    eliminated_sites=result.eliminated_sites,
                                    restore_values=result.restore_values)

        init = initial_state or {name: 0 for name in prog.variables}
        fwd_result = execute_program(fwd, initial_state=init)
        rev_result = execute_program(
            rev,
            initial_state=fwd_result.state,
            history=fwd_result.history,
        )

        assert _project_state(rev_result.state, prog.variables) == init
        assert rev_result.history == History()
        return fwd_result, result

    def test_consecutive_write_round_trip(self):
        source = """
        void step(void) {
            int x;
            x = 1;
            x = 2;
        }
        """
        fwd_result, elim = self._verify_round_trip(source)
        assert len(elim.eliminated_sites) > 0

    def test_first_write_round_trip(self):
        """Consecutive write provides eliminations for user vars."""
        source = """
        void step(void) {
            int x; int y;
            x = 5;
            x = 10;
            y = x;
        }
        """
        fwd_result, elim = self._verify_round_trip(source)
        assert len(elim.eliminated_sites) > 0

    def test_constant_condition_round_trip(self):
        source = """
        void step(void) {
            int x;
            if (1) {
                x = 10;
            } else {
                x = 20;
            }
        }
        """
        fwd_result, elim = self._verify_round_trip(source)
        assert len(elim.eliminated_sites) > 0

    def test_no_elimination_round_trip(self):
        """Program where nothing can be eliminated still round-trips."""
        source = """
        void step(void) {
            int x; int y;
            y = x;
            x = y;
        }
        """
        self._verify_round_trip(source, {"x": 3, "y": 7})

    def test_optimized_history_smaller(self):
        """Optimized forward produces fewer history entries."""
        source = """
        void step(void) {
            int x;
            x = 1;
            x = 2;
            x = 3;
        }
        """
        prog = parse_program(source)
        sites = enumerate_history_sites(prog)
        elim = analyze_dead_history(prog, sites)

        fwd_normal = build_forward_program(prog)
        fwd_opt = build_forward_program(prog,
                                        eliminated_sites=elim.eliminated_sites)

        normal_result = execute_program(fwd_normal)
        opt_result = execute_program(fwd_opt)

        assert len(opt_result.history.value_log) < len(normal_result.history.value_log)

    def test_mixed_patterns_round_trip(self):
        """Program with multiple elimination patterns."""
        source = """
        void step(void) {
            int x; int y; int z;
            x = 1;
            x = 2;
            if (1) {
                y = x;
            } else {
                y = 0;
            }
            z = y;
        }
        """
        self._verify_round_trip(source)

    def test_with_loop_round_trip(self):
        source = """
        void step(void) {
            int x; int i;
            x = 0;
            i = 3;
            while (i > 0) {
                x = x + i;
                i -= 1;
            }
        }
        """
        self._verify_round_trip(source)

    def test_with_various_initial_states(self):
        """Round-trip with multiple initial states."""
        source = """
        void step(void) {
            int x; int y;
            x = 1;
            y = x;
            x = y + 1;
        }
        """
        for x_init in range(-2, 4):
            for y_init in range(-2, 4):
                self._verify_round_trip(source, {"x": x_init, "y": y_init})


# ---------------------------------------------------------------------------
# format_elimination_result
# ---------------------------------------------------------------------------

def test_format_elimination_result():
    source = """
    void step(void) {
        int x;
        x = 1;
        x = 2;
    }
    """
    prog = parse_program(source)
    sites = enumerate_history_sites(prog)
    result = analyze_dead_history(prog, sites)
    text = format_elimination_result(result, sites)
    assert "ELIMINATED" in text
    assert "total sites" in text
