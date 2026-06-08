import pytest

from rcc import UnsupportedSyntaxError, ValidationError, parse_program
from rcc.ir import ArrayAssign, ArrayDecl, ArrayRead, Assign, AssignMode, BinOp, Block, Compare, If, IntConst, PrintInt, PutChar, PutsString, Require, ScalarType, TernaryOp, UnaryOp, Var, VariableRole, While


def test_parse_and_classify_simple_program():
    program = parse_program(
        """
        int g;

        void step(void) {
            int x = 1;
            int y;
            y = x + 2;
            x = x + y;
            y = y - 1;
            if (x > y) {
                g = y;
            } else {
                x = x + 3;
            }
        }
        """
    )

    assert program.name == "step"
    assert program.variables == ("g", "x", "y")
    assert [decl.role for decl in program.variable_decls] == [
        VariableRole.GLOBAL,
        VariableRole.LOCAL,
        VariableRole.LOCAL,
    ]
    assert isinstance(program.body, Block)

    first, second, third, fourth, branch = program.body.statements
    assert first == Assign(target="x", value=program.body.statements[0].value, mode=AssignMode.SET)
    assert second.mode is AssignMode.SET
    assert third.mode is AssignMode.UPDATE_ADD
    assert fourth.mode is AssignMode.UPDATE_SUB
    assert isinstance(branch, If)
    assert branch.then_block.statements[0].mode is AssignMode.SET
    assert branch.else_block.statements[0].mode is AssignMode.UPDATE_ADD


def test_parse_void_helper_call_statement():
    program = parse_program(
        """
        void helper(void) {
            int y;
            y = 2;
        }

        void step(void) {
            int x;
            helper();
            x = 1;
        }
        """
    )

    assert program.name == "step"
    assert "x" in program.variables
    assert any(stmt.target == "x" for stmt in program.body.statements if isinstance(stmt, Assign))


def test_parse_int_helper_call_expression():
    program = parse_program(
        """
        int helper(int x) {
            return x + 1;
        }

        void step(void) {
            int y;
            y = helper(2);
        }
        """
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_parse_multi_argument_helper_call_expression():
    program = parse_program(
        """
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
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_parse_nested_helper_call_expression():
    program = parse_program(
        """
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
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_parse_helper_with_early_return_expression():
    program = parse_program(
        """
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
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_parse_void_helper_with_argument_and_return():
    program = parse_program(
        """
        int g;

        void helper(int x) {
            if (x) {
                return;
            }
            g = 3;
        }

        void step(void) {
            helper(1);
        }
        """
    )

    assert program.name == "step"
    assert "g" in program.variables


def test_parse_entry_with_parameter():
    program = parse_program(
        """
        int step(int x) {
            int y;
            y = x + 1;
        }
        """
    )

    assert "x" in program.variables
    assert "y" in program.variables


def test_parse_entry_with_return_statement():
    program = parse_program(
        """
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
    )

    assert "x" in program.variables
    assert "y" in program.variables


def test_parse_unsigned_int_scalar_variables():
    program = parse_program(
        """
        unsigned int g = 3;

        void step(void) {
            unsigned int x;
            int y;
            x = g + 1;
            y = 2;
        }
        """
    )

    decl_types = {decl.name: decl.scalar_type for decl in program.variable_decls}
    assert decl_types["g"] is ScalarType.UNSIGNED_INT
    assert decl_types["x"] is ScalarType.UNSIGNED_INT
    assert decl_types["y"] is ScalarType.INT


def test_parse_unsigned_int_literal_suffix():
    program = parse_program(
        """
        void step(void) {
            unsigned int x;
            x = 3U;
            x += 4u;
        }
        """
    )

    first, second = program.body.statements
    assert first == Assign(target="x", value=IntConst(3), mode=AssignMode.SET)
    assert second == Assign(target="x", value=IntConst(4), mode=AssignMode.UPDATE_ADD)


def test_reject_unsigned_long_long_literal_suffix():
    with pytest.raises(UnsupportedSyntaxError, match="unsupported unsigned integer constant: 5ULL"):
        parse_program(
            """
            void step(void) {
                unsigned long x;
                x = 5ULL;
            }
            """
        )


def test_parse_unsigned_char_short_long_types():
    program = parse_program(
        """
        struct Pair { unsigned char c; unsigned short s; unsigned long l; };

        unsigned long bump(unsigned short x) {
            unsigned char y;
            y = 1;
            return x + y;
        }

        unsigned long step(unsigned long x) {
            unsigned short a[2] = {1, 2};
            unsigned short *p;
            struct Pair pair;
            unsigned char c;
            unsigned short s;
            unsigned long l;
            p = &a[1];
            s = *p;
            c = 3;
            pair.c = c;
            pair.s = s;
            l = bump(pair.s);
            pair.l = l + x;
            return pair.l;
        }
        """
    )

    decl_types = {decl.name: decl.scalar_type for decl in program.variable_decls}
    assert decl_types["x"] is ScalarType.UNSIGNED_LONG
    assert decl_types["a__0"] is ScalarType.UNSIGNED_SHORT
    assert decl_types["a__1"] is ScalarType.UNSIGNED_SHORT
    assert decl_types["pair__c"] is ScalarType.UNSIGNED_CHAR
    assert decl_types["pair__s"] is ScalarType.UNSIGNED_SHORT
    assert decl_types["pair__l"] is ScalarType.UNSIGNED_LONG
    assert decl_types["c"] is ScalarType.UNSIGNED_CHAR
    assert decl_types["s"] is ScalarType.UNSIGNED_SHORT
    assert decl_types["l"] is ScalarType.UNSIGNED_LONG


def test_parse_unsigned_long_literal_suffix():
    program = parse_program(
        """
        void step(void) {
            unsigned long x;
            x = 5UL;
            x += 6lu;
        }
        """
    )

    first, second = program.body.statements
    assert first == Assign(target="x", value=IntConst(5), mode=AssignMode.SET)
    assert second == Assign(target="x", value=IntConst(6), mode=AssignMode.UPDATE_ADD)


def test_reject_unsigned_long_long_type():
    with pytest.raises(UnsupportedSyntaxError, match="variable declarations are supported"):
        parse_program(
            """
            void step(void) {
                unsigned long long x;
                x = 1;
            }
            """
        )


def test_parse_local_vla_in_entry_block():
    program = parse_program(
        """
        void step(int n) {
            int a[n];
            int i;
            int x;
            x = 0;
            a[0] = 1;
            i = 0;
            x = a[i];
        }
        """
    )

    decl_types = {decl.name: decl.scalar_type for decl in program.variable_decls}
    assert decl_types["n"] is ScalarType.INT
    assert decl_types["i"] is ScalarType.INT
    assert decl_types["x"] is ScalarType.INT
    first = program.body.statements[0]
    second = program.body.statements[1]
    third = program.body.statements[2]
    assert first == Assign(target="__rcc_vla_a_size", value=Var("n"), mode=AssignMode.SET)
    assert second == ArrayDecl(name="a", size=Var("__rcc_vla_a_size"), scalar_type=ScalarType.INT)
    assert third == Assign(target="x", value=IntConst(0), mode=AssignMode.SET)
    assert any(isinstance(stmt, ArrayAssign) and stmt.array_name == "a" for stmt in program.body.statements)
    assert program.body.statements[-1] == Assign(target="x", value=ArrayRead(array_name="a", index=Var("i")), mode=AssignMode.SET)


def test_parse_vla_initializer_with_runtime_guard():
    program = parse_program(
        """
        void step(int n) {
            int a[n] = {1, 2};
            int x;
            x = a[1];
        }
        """
    )

    statements = program.body.statements
    assert statements[0] == Assign(target="__rcc_vla_a_size", value=Var("n"), mode=AssignMode.SET)
    assert statements[1] == ArrayDecl(name="a", size=Var("__rcc_vla_a_size"), scalar_type=ScalarType.INT)
    assert statements[2] == Require(
        condition=Compare(op=">=", left=Var("__rcc_vla_a_size"), right=IntConst(2)),
        message="variable-length array initializer requires runtime size >= initializer length",
    )
    assert any(isinstance(stmt, While) for stmt in statements)
    assert any(isinstance(stmt, ArrayAssign) and stmt.array_name == "a" and stmt.index == IntConst(1) for stmt in statements)


def test_parse_vla_inside_called_helper():
    program = parse_program(
        """
        int helper(int n) {
            int a[n];
            a[0] = n;
            return a[0];
        }

        int step(int n) {
            return helper(n);
        }
        """
    )

    def walk(block):
        for stmt in block.statements:
            yield stmt
            if isinstance(stmt, If):
                yield from walk(stmt.then_block)
                yield from walk(stmt.else_block)
            elif isinstance(stmt, While):
                yield from walk(stmt.body)
            elif isinstance(stmt, Block):
                yield from walk(stmt)

    statements = list(walk(program.body))
    array_decl = next(stmt for stmt in statements if isinstance(stmt, ArrayDecl))
    assert array_decl.scalar_type is ScalarType.INT
    assert any(
        isinstance(stmt, ArrayAssign) and stmt.array_name == array_decl.name
        for stmt in statements
    )
    assert any(
        isinstance(stmt, Assign)
        and isinstance(stmt.value, ArrayRead)
        and stmt.value.array_name == array_decl.name
        for stmt in statements
    )


def test_parse_vla_not_at_start_of_block():
    program = parse_program(
        """
        void step(int n) {
            int x;
            x = 1;
            int a[n];
            a[0] = x;
        }
        """
    )

    statements = program.body.statements
    assert statements[0] == Assign(target="x", value=IntConst(1), mode=AssignMode.SET)
    assert statements[1] == Assign(target="__rcc_vla_a_size", value=Var("n"), mode=AssignMode.SET)
    assert statements[2] == ArrayDecl(name="a", size=Var("__rcc_vla_a_size"), scalar_type=ScalarType.INT)
    assert any(isinstance(stmt, ArrayAssign) and stmt.array_name == "a" for stmt in statements)


def test_reject_global_vla():
    with pytest.raises(UnsupportedSyntaxError, match="variable-length arrays are only supported in local compound blocks"):
        parse_program(
            """
            int n;
            int a[n];

            void step(void) {
            }
            """
        )


def test_reject_multidimensional_vla():
    with pytest.raises(UnsupportedSyntaxError, match="variable-length arrays are only supported for 1-dimensional declarations"):
        parse_program(
            """
            void step(int n) {
                int a[n][2];
            }
            """
        )


def test_reject_address_of_vla_element():
    with pytest.raises(UnsupportedSyntaxError, match="taking the address of variable-length array elements is not supported"):
        parse_program(
            """
            void step(int n) {
                int a[n];
                int *p;
                p = &a[0];
            }
            """
        )


def test_parse_vla_in_for_init_decl():
    program = parse_program(
        """
        int step(int n) {
            int i;
            int total;
            total = 0;
            for (int a[n]; total < n; total++) {
                a[total] = total + 1;
                i = a[total];
            }
            return i;
        }
        """
    )

    def walk(block):
        for stmt in block.statements:
            yield stmt
            if isinstance(stmt, If):
                yield from walk(stmt.then_block)
                yield from walk(stmt.else_block)
            elif isinstance(stmt, While):
                yield from walk(stmt.body)
            elif isinstance(stmt, Block):
                yield from walk(stmt)

    statements = list(walk(program.body))
    array_decl = next(stmt for stmt in statements if isinstance(stmt, ArrayDecl))
    assert array_decl == ArrayDecl(name="a", size=Var("__rcc_vla_a_size"), scalar_type=ScalarType.INT)
    assert any(
        isinstance(stmt, ArrayAssign) and stmt.array_name == "a"
        for stmt in statements
    )
    assert any(
        isinstance(stmt, Assign)
        and isinstance(stmt.value, ArrayRead)
        and stmt.value.array_name == "a"
        for stmt in statements
    )


def test_parse_unsigned_int_helper_and_entry_signatures():
    program = parse_program(
        """
        unsigned int inc(unsigned int x) {
            return x + 1;
        }

        unsigned int step(unsigned int x) {
            unsigned int y;
            y = inc(x);
            return y;
        }
        """
    )

    decl_types = {decl.name: decl.scalar_type for decl in program.variable_decls}
    assert decl_types["x"] is ScalarType.UNSIGNED_INT
    assert decl_types["y"] is ScalarType.UNSIGNED_INT


def test_parse_unsigned_int_arrays_pointers_and_struct_fields():
    program = parse_program(
        """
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
    )

    decl_types = {decl.name: decl.scalar_type for decl in program.variable_decls}
    assert decl_types["a__0"] is ScalarType.UNSIGNED_INT
    assert decl_types["a__1"] is ScalarType.UNSIGNED_INT
    assert decl_types["s__x"] is ScalarType.UNSIGNED_INT
    assert decl_types["s__y"] is ScalarType.INT
    assert decl_types["z"] is ScalarType.UNSIGNED_INT


def test_parse_enum_constants():
    """Top-level enum declarations expose enumerator names as int constants."""
    program = parse_program(
        """
        enum Color { RED, GREEN, BLUE };
        void step(void) {
            int c;
            c = GREEN;
        }
        """
    )

    assert "c" in program.variables


def test_parse_typedef_scalar_alias():
    """typedef int myint resolves myint to int in variable declarations."""
    program = parse_program(
        """
        typedef int myint;
        void step(void) {
            myint x;
            x = 42;
        }
        """
    )

    assert "x" in program.variables
    decl_types = {d.name: d.scalar_type for d in program.variable_decls}
    assert decl_types["x"] is ScalarType.INT


def test_parse_double_char_short_long_types():
    """double, char, short, long are recognized as distinct ScalarType values."""
    program = parse_program(
        """
        void step(void) {
            double d;
            char c;
            short s;
            long l;
            d = 1.5;
            c = 65;
            s = 100;
            l = 100000;
        }
        """
    )

    decl_types = {d.name: d.scalar_type for d in program.variable_decls}
    assert decl_types["d"] is ScalarType.DOUBLE
    assert decl_types["c"] is ScalarType.CHAR
    assert decl_types["s"] is ScalarType.SHORT
    assert decl_types["l"] is ScalarType.LONG


def test_parse_float_scalar_and_signatures():
    program = parse_program(
        """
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
    )

    decl_types = {decl.name: decl.scalar_type for decl in program.variable_decls}
    assert decl_types["g"] is ScalarType.FLOAT
    assert decl_types["x"] is ScalarType.FLOAT
    assert decl_types["y"] is ScalarType.FLOAT


def test_parse_float_arrays_pointers_and_struct_fields():
    program = parse_program(
        """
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
    )

    decl_types = {decl.name: decl.scalar_type for decl in program.variable_decls}
    assert decl_types["a__0"] is ScalarType.FLOAT
    assert decl_types["a__1"] is ScalarType.FLOAT
    assert decl_types["s__x"] is ScalarType.FLOAT
    assert decl_types["s__y"] is ScalarType.INT
    assert decl_types["z"] is ScalarType.FLOAT


def test_parse_float_compound_assignment():
    program = parse_program(
        """
        void step(void) {
            float x;
            x = 1.5;
            x += 2.0;
        }
        """
    )

    decl_types = {decl.name: decl.scalar_type for decl in program.variable_decls}
    assert decl_types["x"] is ScalarType.FLOAT


def test_parse_numeric_type_cast():
    program = parse_program(
        """
        void step(void) {
            int x;
            unsigned int u;
            float f;
            x = 5;
            u = (unsigned int)x;
            f = (float)x;
            x = (int)u;
        }
        """
    )

    decl_types = {decl.name: decl.scalar_type for decl in program.variable_decls}
    assert decl_types["x"] is ScalarType.INT
    assert decl_types["u"] is ScalarType.UNSIGNED_INT
    assert decl_types["f"] is ScalarType.FLOAT


def test_parse_float_direct_recursive_helper():
    program = parse_program(
        """
        float sum(float x) {
            if (x < 0.5) return 0.0;
            return x + sum(x - 1.0);
        }

        void step(void) {
            float r;
            r = sum(3.0);
        }
        """
    )

    decl_types = {decl.name: decl.scalar_type for decl in program.variable_decls}
    assert decl_types["r"] is ScalarType.FLOAT


def test_parse_unsigned_int_direct_recursive_helper():
    program = parse_program(
        """
        unsigned int sum(unsigned int n) {
            if (n == 0) return 0;
            return n + sum(n - 1);
        }

        void step(void) {
            unsigned int r;
            r = sum(3);
        }
        """
    )

    decl_types = {decl.name: decl.scalar_type for decl in program.variable_decls}
    assert decl_types["r"] is ScalarType.UNSIGNED_INT


def test_parse_tail_recursive_helper_call_expression():
    program = parse_program(
        """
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
    )

    assert "y" in program.variables


def test_parse_print_int_builtin_statement():
    program = parse_program(
        """
        void step(void) {
            int x;
            x = 3;
            print_int(x);
        }
        """
    )

    second = program.body.statements[1]
    assert isinstance(second, PrintInt)


def test_parse_putchar_statement():
    program = parse_program(
        """
        void step(void) {
            int x;
            x = 65;
            putchar(x);
        }
        """
    )

    second = program.body.statements[1]
    assert isinstance(second, PutChar)


def test_parse_puts_statement():
    program = parse_program(
        """
        void step(void) {
            puts("ok");
        }
        """
    )

    first = program.body.statements[0]
    assert isinstance(first, PutsString)


def test_parse_simple_forward_goto():
    program = parse_program(
        """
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
    )

    assert "x" in program.variables
    assert "y" in program.variables


def test_parse_cross_block_goto_from_if():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            x = 0;
            y = 0;
            if (x == 0) { goto done; }
            y = 1;
            done:
            y = y + 2;
        }
        """
    )

    assert "x" in program.variables
    assert "y" in program.variables


def test_parse_cross_block_goto_from_loop():
    """goto from inside a while loop to an outer label acts as break + skip."""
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

    assert "x" in program.variables


def test_parse_minimal_backward_goto_loop_shape():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            x = 0;
            y = 0;
            loop:
            y = y + 1;
            if (y == 3) { goto done; }
            goto loop;
            done:
            x = y;
        }
        """
    )

    assert "x" in program.variables
    assert "y" in program.variables
    assert any(isinstance(stmt, While) for stmt in program.body.statements)


def test_reject_backward_goto_without_adjacent_exit_label():
    with pytest.raises(UnsupportedSyntaxError, match="backward goto loop exit label must immediately follow the tail goto"):
        parse_program(
            """
            void step(void) {
                int x;
                x = 0;
                loop:
                x = x + 1;
                if (x == 3) { goto done; }
                goto loop;
                x = 9;
                done:
                x = x + 1;
            }
            """
        )


def test_reject_backward_goto_crossing_declaration():
    with pytest.raises(UnsupportedSyntaxError, match="backward goto loops must not cross declarations"):
        parse_program(
            """
            void step(void) {
                int x;
                x = 0;
                loop:
                x = x + 1;
                int y;
                if (x == 3) { goto done; }
                goto loop;
                done:
                x = x + 1;
            }
            """
        )


def test_parse_array_struct_and_pointer_initializers():
    program = parse_program(
        """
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
    )

    assert "seed" in program.variables
    assert "z" in program.variables
    assert any(name.startswith("a__0") for name in program.variables)
    assert any(name.startswith("p__x") for name in program.variables)
    assert any(name.startswith("p__y") for name in program.variables)


def test_parse_for_decl_initializers_with_pointer_array_and_struct():
    program = parse_program(
        """
        struct Pair { int x; int y; };

        void step(void) {
            int x;
            int y;
            for (int a[2] = {1, 2}; y < 1; y++) {
                struct Pair p = {a[0], a[1]};
                int *q = &p.y;
                x = *q;
            }
        }
        """
    )

    assert "x" in program.variables
    assert "y" in program.variables
    assert any(name.startswith("a__0") for name in program.variables)
    assert any(name.startswith("p__x") for name in program.variables)


def test_parse_file_scope_pointer_initializer():
    program = parse_program(
        """
        int g = 3;
        int *p = &g;

        void step(void) {
            int x;
            x = *p;
            *p = x + 1;
        }
        """
    )

    assert "g" in program.variables
    assert "x" in program.variables


def test_parse_constant_index_array_accesses():
    program = parse_program(
        """
        void step(void) {
            int a[2];
            int x;
            a[0] = 1;
            a[1] = a[0] + 2;
            x = a[1];
        }
        """
    )

    assert "x" in program.variables
    assert any(name.startswith("a__") for name in program.variables)


def test_parse_dynamic_index_array_compound_assignment():
    program = parse_program(
        """
        void step(void) {
            int a[3] = {1, 2, 3};
            int i;
            int x;
            i = 1;
            a[i] += 4;
            x = a[i];
        }
        """
    )

    assert "i" in program.variables
    assert "x" in program.variables
    assert any(name.startswith("a__") for name in program.variables)


def test_parse_effectful_dynamic_index_array_compound_assignment():
    program = parse_program(
        """
        void step(void) {
            int a[3] = {1, 2, 3};
            int i;
            int x;
            i = 1;
            a[i++] += 4;
            x = a[1];
        }
        """
    )

    assert "i" in program.variables
    assert "x" in program.variables
    assert any(name.startswith("a__") for name in program.variables)


def test_parse_dynamic_index_array_accesses():
    program = parse_program(
        """
        void step(void) {
            int a[3];
            int i;
            int x;
            i = 1;
            a[i] = 4;
            x = a[i];
        }
        """
    )

    assert "i" in program.variables
    assert "x" in program.variables
    assert any(name.startswith("a__") for name in program.variables)


def test_parse_effectful_dynamic_index_array_accesses():
    program = parse_program(
        """
        void step(void) {
            int a[3] = {1, 2, 3};
            int i;
            int x;
            i = 1;
            x = a[i++];
        }
        """
    )

    assert "i" in program.variables
    assert "x" in program.variables
    assert any(name.startswith("a__") for name in program.variables)


def test_parse_2d_array_constant_index():
    program = parse_program(
        """
        void step(void) {
            int a[2][3];
            int x;
            a[0][0] = 1;
            a[1][2] = 9;
            x = a[1][2];
        }
        """
    )
    # 2x3 = 6 flattened scalars
    a_vars = [name for name in program.variables if name.startswith("a__")]
    assert len(a_vars) == 6
    assert "x" in program.variables


def test_parse_2d_array_with_initializer():
    program = parse_program(
        """
        void step(void) {
            int a[2][3] = {{1,2,3},{4,5,6}};
            int x;
            x = a[1][0];
        }
        """
    )
    a_vars = [name for name in program.variables if name.startswith("a__")]
    assert len(a_vars) == 6


def test_parse_2d_array_dynamic_index():
    program = parse_program(
        """
        void step(void) {
            int a[2][3];
            int i; int j; int x;
            i = 1; j = 2;
            a[i][j] = 42;
            x = a[i][j];
        }
        """
    )
    assert "i" in program.variables
    assert "x" in program.variables


def test_parse_3d_array_constant_index():
    program = parse_program(
        """
        void step(void) {
            int a[2][2][2];
            int x;
            a[1][0][1] = 7;
            x = a[1][0][1];
        }
        """
    )
    a_vars = [name for name in program.variables if name.startswith("a__")]
    assert len(a_vars) == 8


def test_parse_nested_struct():
    program = parse_program(
        """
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
    )
    assert any("o__s__x" in name for name in program.variables)
    assert any("o__s__y" in name for name in program.variables)
    assert any("o__z" in name for name in program.variables)
    assert "r" in program.variables


def test_parse_deeply_nested_struct():
    program = parse_program(
        """
        struct A { int val; };
        struct B { struct A a; int extra; };
        struct C { struct B b; int top; };

        void step(void) {
            struct C c;
            c.b.a.val = 42;
            c.b.extra = 7;
            c.top = 100;
        }
        """
    )
    assert any("c__b__a__val" in name for name in program.variables)
    assert any("c__b__extra" in name for name in program.variables)
    assert any("c__top" in name for name in program.variables)


def test_parse_array_of_struct():
    program = parse_program(
        """
        struct Pair { int x; int y; };

        void step(void) {
            struct Pair a[3];
            int r;
            a[0].x = 10;
            a[0].y = 20;
            a[1].x = 30;
            a[2].y = 60;
            r = a[1].x + a[2].y;
        }
        """
    )
    # 3 elements * 2 fields = 6 struct scalars + r
    assert any("a__0__x" in name for name in program.variables)
    assert any("a__2__y" in name for name in program.variables)
    assert "r" in program.variables


def test_parse_struct_field_accesses():
    program = parse_program(
        """
        struct Pair { int x; int y; };

        void step(void) {
            struct Pair p;
            int z;
            p.x = 1;
            p.y = p.x + 2;
            z = p.y;
        }
        """
    )

    assert "z" in program.variables
    assert any(name.startswith("p__x") for name in program.variables)
    assert any(name.startswith("p__y") for name in program.variables)


def test_parse_simple_pointer_aliases():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            int *p;
            p = &x;
            *p = 1;
            y = *p;
        }
        """
    )

    assert "x" in program.variables
    assert "y" in program.variables


def test_parse_pointer_aliases_to_array_and_struct_members():
    program = parse_program(
        """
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
    )

    assert any(name.startswith("a__1") for name in program.variables)
    assert any(name.startswith("p__x") for name in program.variables)


def test_parse_pointer_constant_offset_aliases():
    program = parse_program(
        """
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
    )

    assert "x" in program.variables
    assert any(name.startswith("a__0") for name in program.variables)
    assert any(name.startswith("a__2") for name in program.variables)


def test_parse_pointer_constant_offset_dereference():
    program = parse_program(
        """
        void step(void) {
            int a[3] = {1, 2, 3};
            int *p;
            int x;
            p = &a[0];
            x = *(p + 1);
            *(p + 2) = x;
        }
        """
    )

    assert "x" in program.variables
    assert any(name.startswith("a__1") for name in program.variables)
    assert any(name.startswith("a__2") for name in program.variables)


def test_parse_pointer_non_literal_constant_offset_dereference():
    program = parse_program(
        """
        void step(void) {
            int a[3] = {1, 2, 3};
            int *p;
            int idx;
            int x;
            idx = 2;
            p = &a[0];
            x = *(p + idx);
            *(p + idx) = x;
        }
        """
    )

    assert "x" in program.variables
    assert any(name.startswith("a__2") for name in program.variables)


def test_parse_pointer_constant_offset_copy_alias():
    program = parse_program(
        """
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
    )

    assert "x" in program.variables
    assert any(name.startswith("a__1") for name in program.variables)


def test_parse_dynamic_pointer_alias_to_array_index():
    program = parse_program(
        """
        void step(void) {
            int a[4];
            int *p;
            int i;
            int x;
            i = 2;
            p = &a[i];
            x = *p;
        }
        """
    )

    assert any(name.startswith("a__0") for name in program.variables)
    assert any(name.startswith("a__3") for name in program.variables)
    # The index tracking variable should be declared as a temp
    all_names = [decl.name for decl in program.variable_decls]
    assert any("__rcc_ptr_p_idx" in name for name in all_names)


def test_parse_pointer_non_literal_constant_offset_aliases():
    program = parse_program(
        """
        void step(void) {
            int a[4];
            int *p;
            int idx;
            idx = 1;
            p = &a[0];
            p = p + idx;
            a[2] = 7;
        }
        """
    )

    assert any(name.startswith("a__1") for name in program.variables)
    assert any(name.startswith("a__2") for name in program.variables)


def test_reject_dynamic_pointer_arithmetic_non_const_variable():
    with pytest.raises(
        UnsupportedSyntaxError,
        match="pointer arithmetic assignments require an integer constant offset",
    ):
        parse_program(
            """
            void step(void) {
                int a[4];
                int *p;
                int idx;
                p = &a[0];
                p = p + idx;
            }
            """
        )


def test_parse_dynamic_pointer_alias_in_loop():
    """Dynamic pointer p = &a[i] inside a while loop with varying i."""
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

    assert any(name.startswith("a__0") for name in program.variables)
    assert any(name.startswith("a__3") for name in program.variables)
    all_names = [decl.name for decl in program.variable_decls]
    assert any("__rcc_ptr_p_idx" in name for name in all_names)


def test_parse_pointer_copy_alias():
    program = parse_program(
        """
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
    )

    assert "x" in program.variables
    assert "y" in program.variables


def test_parse_minimal_double_pointer_alias():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            int *p;
            int **pp;
            p = &x;
            pp = &p;
            **pp = 1;
            y = **pp;
        }
        """
    )

    assert "x" in program.variables
    assert "y" in program.variables


def test_parse_pointer_subtraction():
    """p - q where both point into the same array yields an IntConst."""
    program = parse_program(
        """
        void step(void) {
            int a[4];
            int *p;
            int *q;
            int d;
            p = &a[1];
            q = &a[3];
            d = q - p;
        }
        """
    )

    assert "d" in program.variables


def test_parse_extern_declaration_skipped():
    """extern declarations are skipped; the actual definition is used."""
    program = parse_program(
        """
        extern int g;
        int g = 10;
        void step(void) {
            int x;
            x = g;
        }
        """
    )

    assert "g" in program.variables
    assert "x" in program.variables


def test_parse_scalar_compound_literal():
    """Scalar compound literal (int){5} is lowered to its inner value."""
    program = parse_program(
        """
        void step(void) {
            int x;
            x = (int){5};
        }
        """
    )

    assert "x" in program.variables


def test_parse_struct_pointer_field_accesses():
    program = parse_program(
        """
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
    )

    assert "z" in program.variables
    assert any(name.startswith("p__x") for name in program.variables)


def test_parse_deref_struct_field_accesses():
    program = parse_program(
        """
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
    )

    assert "z" in program.variables
    assert any(name.startswith("p__x") for name in program.variables)


def test_parse_global_constant_initializers_and_program_defaults():
    program = parse_program(
        """
        int g = 1 + 2 * 3;
        int h = 0 ? 4 : !0;

        void step(void) {
            int x;
            x = g + h;
        }
        """
    )

    assert program.variables == ("g", "h", "x")
    assert [decl.initial_value for decl in program.variable_decls] == [7, 1, None]
    assert program.initial_state == {"g": 7, "h": 1, "x": 0}


def test_parse_while_in_milestone_two():
    program = parse_program(
        """
        void step(void) {
            int x;
            while (x < 3) {
                x = x + 1;
            }
        }
        """
    )

    loop = program.body.statements[0]
    assert isinstance(loop, While)
    assert loop.body.statements[0].mode is AssignMode.UPDATE_ADD


def test_parse_for_as_normalized_while():
    program = parse_program(
        """
        void step(void) {
            int x;
            for (x = 0; x < 3; x = x + 1) {
                x = x + 1;
            }
        }
        """
    )

    init_stmt, loop = program.body.statements
    assert isinstance(init_stmt, Assign)
    assert init_stmt.mode is AssignMode.SET
    assert isinstance(loop, While)
    assert loop.body.statements[0].mode is AssignMode.UPDATE_ADD
    assert loop.body.statements[1].mode is AssignMode.UPDATE_ADD


def test_parse_for_with_decl_init_and_post_increment():
    program = parse_program(
        """
        void step(void) {
            int x;
            for (int i = 0; i < 2; i++) {
                x += i;
            }
        }
        """
    )

    init_stmt, loop = program.body.statements
    assert program.variables == ("x", "i")
    assert init_stmt.target == "i"
    assert init_stmt.mode is AssignMode.SET
    assert isinstance(loop, While)
    assert loop.body.statements[0].mode is AssignMode.UPDATE_ADD
    assert loop.body.statements[1].target == "i"
    assert loop.body.statements[1].mode is AssignMode.UPDATE_ADD


def test_parse_for_with_comma_separated_init_and_update_lists():
    program = parse_program(
        """
        void step(void) {
            int i;
            int j;
            int x;
            for (i = 0, j = 1; i < 3 && j < 6; i++, j += 2) {
                x += i;
            }
        }
        """
    )

    init_i, init_j, loop = program.body.statements
    assert init_i.target == "i"
    assert init_i.mode is AssignMode.SET
    assert init_j.target == "j"
    assert init_j.mode is AssignMode.SET
    assert isinstance(loop, While)
    assert loop.body.statements[0].target == "x"
    assert loop.body.statements[0].mode is AssignMode.UPDATE_ADD
    assert loop.body.statements[1].target == "i"
    assert loop.body.statements[1].mode is AssignMode.UPDATE_ADD
    assert loop.body.statements[2].target == "j"
    assert loop.body.statements[2].mode is AssignMode.UPDATE_ADD


def test_parse_for_with_prefix_effect_condition():
    program = parse_program(
        """
        void step(void) {
            int i;
            int x;
            for (i = 0; ++x < 4; i++) {
                x += i;
            }
        }
        """
    )

    init_i, bump_x, loop = program.body.statements
    assert init_i.target == "i"
    assert init_i.mode is AssignMode.SET
    assert bump_x.target == "x"
    assert bump_x.mode is AssignMode.UPDATE_ADD
    assert isinstance(loop, While)
    assert loop.body.statements[0].target == "x"
    assert loop.body.statements[0].mode is AssignMode.UPDATE_ADD
    assert loop.body.statements[1].target == "i"
    assert loop.body.statements[1].mode is AssignMode.UPDATE_ADD
    assert loop.body.statements[2].target == "x"
    assert loop.body.statements[2].mode is AssignMode.UPDATE_ADD


def test_parse_for_with_break_and_continue():
    program = parse_program(
        """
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
    )

    assert isinstance(program.body, Block)


def test_parse_do_while_as_block_plus_while():
    program = parse_program(
        """
        void step(void) {
            int x;
            do {
                x++;
            } while (x < 3);
        }
        """
    )

    first, loop = program.body.statements
    assert isinstance(first, Block)
    assert isinstance(loop, While)
    assert first.statements[0].mode is AssignMode.UPDATE_ADD
    assert loop.body.statements[0].mode is AssignMode.UPDATE_ADD


def test_parse_do_while_with_prefix_effect_condition():
    program = parse_program(
        """
        void step(void) {
            int x;
            do {
                x = x + 1;
            } while (++x < 5);
        }
        """
    )

    body, bump, loop = program.body.statements
    assert isinstance(body, Block)
    assert body.statements[0].mode is AssignMode.UPDATE_ADD
    assert bump.target == "x"
    assert bump.mode is AssignMode.UPDATE_ADD
    assert isinstance(loop, While)
    assert loop.body.statements[0].mode is AssignMode.UPDATE_ADD
    assert loop.body.statements[1].mode is AssignMode.UPDATE_ADD


def test_parse_do_while_with_break_and_continue():
    program = parse_program(
        """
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
    )

    assert isinstance(program.body, Block)


def test_parse_nested_loops_with_break_and_continue():
    program = parse_program(
        """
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
    )

    assert isinstance(program.body, Block)


def test_parse_loop_control_with_nested_block_shadowing():
    program = parse_program(
        """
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
            }
        }
        """
    )

    assert "x" in program.variables
    assert "y" in program.variables
    assert "y__1" in program.variables


def test_parse_while_with_break_and_continue():
    program = parse_program(
        """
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
    )

    assert isinstance(program.body, Block)
    assert any(decl.role is VariableRole.TEMP_EXPR for decl in program.variable_decls)


def test_classify_commuted_add_as_reversible_update():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            x = y + x;
        }
        """
    )

    stmt = program.body.statements[0]
    assert isinstance(stmt, Assign)
    assert stmt.mode is AssignMode.UPDATE_ADD


def test_parse_compound_assignments():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            int z;
            x += 3;
            y -= 2;
            x *= y;
            z = 9;
            z /= 2;
            z %= 4;
            x &= 7;
            y |= 8;
            z <<= 1;
            z >>= 2;
        }
        """
    )

    first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth = program.body.statements
    assert first.mode is AssignMode.UPDATE_ADD
    assert second.mode is AssignMode.UPDATE_SUB
    assert third.mode is AssignMode.SET
    assert fourth.mode is AssignMode.SET
    assert fifth.mode is AssignMode.SET
    assert sixth.mode is AssignMode.SET
    assert seventh.mode is AssignMode.SET
    assert eighth.mode is AssignMode.SET
    assert ninth.mode is AssignMode.SET
    assert tenth.mode is AssignMode.SET


def test_parse_xor_reversible_updates():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            x ^= y;
            y = y ^ x;
        }
        """
    )

    first, second = program.body.statements
    assert first.mode is AssignMode.UPDATE_XOR
    assert second.mode is AssignMode.UPDATE_XOR


def test_parse_comparison_and_logical_rhs_expressions():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            int z;
            x = y < z;
            y = !(x == 0) || z;
            z += x && (y < 3);
        }
        """
    )

    first, second, third = program.body.statements
    assert isinstance(first.value, Compare)
    assert first.mode is AssignMode.SET
    assert isinstance(second.value, BinOp)
    assert second.value.op == "||"
    assert isinstance(second.value.left, UnaryOp)
    assert second.mode is AssignMode.SET
    assert isinstance(third.value, BinOp)
    assert third.value.op == "&&"
    assert third.mode is AssignMode.UPDATE_ADD


def test_parse_ternary_rhs_and_condition_expression():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            int z;
            x = y ? z : 3;
            if (x ? y : z) {
                z = 1;
            }
        }
        """
    )

    first, branch = program.body.statements
    assert isinstance(first.value, TernaryOp)
    assert isinstance(first.value.condition, Var)
    assert isinstance(branch, If)
    assert isinstance(branch.condition, Compare)
    assert isinstance(branch.condition.left, TernaryOp)


def test_classify_self_dependent_update_as_set():
    program = parse_program(
        """
        void step(void) {
            int x;
            x = x + x;
        }
        """
    )

    stmt = program.body.statements[0]
    assert isinstance(stmt, Assign)
    assert stmt.mode is AssignMode.SET


def test_parse_unary_minus_into_expression_tree():
    program = parse_program(
        """
        void step(void) {
            int x;
            x = -3;
        }
        """
    )

    stmt = program.body.statements[0]
    assert isinstance(stmt, Assign)
    assert stmt.mode is AssignMode.SET


def test_parse_unary_plus_expressions_and_constant_initializer():
    program = parse_program(
        """
        int g = +3;

        void step(void) {
            int x;
            int y = +x;
            x = +(y + 1);
        }
        """
    )

    assert program.initial_state["g"] == 3
    first, second = program.body.statements
    assert first.target == "y"
    assert isinstance(first.value, Var)
    assert first.value.name == "x"
    assert second.target == "x"
    assert isinstance(second.value, BinOp)
    assert second.value.op == "+"


def test_parse_bitwise_not_expressions_and_constant_initializer():
    program = parse_program(
        """
        int g = ~0;

        void step(void) {
            int x;
            int y = ~x;
            x = ~(y + 1);
        }
        """
    )

    assert program.initial_state["g"] == -1
    first, second = program.body.statements
    assert first.target == "y"
    assert isinstance(first.value, UnaryOp)
    assert first.value.op == "~"
    assert second.target == "x"
    assert isinstance(second.value, UnaryOp)
    assert second.value.op == "~"
    assert isinstance(second.value.operand, BinOp)


def test_parse_standalone_increment_and_decrement():
    program = parse_program(
        """
        void step(void) {
            int x;
            x++;
            --x;
        }
        """
    )

    first, second = program.body.statements
    assert first.mode is AssignMode.UPDATE_ADD
    assert second.mode is AssignMode.UPDATE_SUB


def test_parse_effectful_declaration_initializer():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y = ++x + 1;
        }
        """
    )

    first, second = program.body.statements
    assert first.target == "x"
    assert first.mode is AssignMode.UPDATE_ADD
    assert second.target == "y"
    assert isinstance(second.value, BinOp)


def test_reject_undeclared_variable_use():
    with pytest.raises(ValidationError):
        parse_program(
            """
            void step(void) {
                int x;
                y = x + 1;
            }
            """
        )


def test_support_variable_dependent_global_initializer():
    program = parse_program(
        """
        int g = 1;
        int h = g + 1;

        void step(void) {
            g = h;
        }
        """
    )

    assert program.initial_state["g"] == 1
    assert program.initial_state["h"] == 2


def test_reject_forward_referenced_global_initializer():
    with pytest.raises(ValidationError):
        parse_program(
            """
            int h = g + 1;
            int g = 1;

            void step(void) {
                g = h;
            }
            """
        )


def test_support_nested_declaration_and_shadowing():
    program = parse_program(
        """
        void step(void) {
            int x = 1;
            if (x == 1) {
                int x = 2;
                x = x + 1;
            }
            x = x + 1;
        }
        """
    )

    assert program.variables == ("x", "x__1")
    assert [decl.role for decl in program.variable_decls] == [
        VariableRole.LOCAL,
        VariableRole.BLOCK_LOCAL,
    ]
    assert [decl.source_name for decl in program.variable_decls] == ["x", "x"]
    branch = program.body.statements[1]
    assert isinstance(branch, If)
    assert branch.then_block.statements[0] == Assign(
        target="x__1",
        value=branch.then_block.statements[0].value,
        mode=AssignMode.SET,
    )
    assert branch.then_block.statements[1].target == "x__1"
    assert program.body.statements[2].target == "x"


def test_reject_use_of_block_local_outside_scope():
    with pytest.raises(ValidationError):
        parse_program(
            """
            void step(void) {
                if (1 == 1) {
                    int y;
                    y = 1;
                }
                y = 2;
            }
            """
        )


def test_reject_non_comparison_if_condition():
    program = parse_program(
        """
        void step(void) {
            int x;
            if (x) {
                x = 1;
            }
        }
        """
    )

    branch = program.body.statements[0]
    assert isinstance(branch, If)


def test_truthy_while_condition_is_accepted():
    program = parse_program(
        """
        void step(void) {
            int x;
            while (x) {
                x--;
            }
        }
        """
    )

    loop = program.body.statements[0]
    assert isinstance(loop, While)
    assert loop.body.statements[0].mode is AssignMode.UPDATE_SUB


def test_parse_while_with_prefix_effect_condition():
    program = parse_program(
        """
        void step(void) {
            int x;
            while (++x < 3) {
                x = x + 1;
            }
        }
        """
    )

    first, loop = program.body.statements
    assert first.target == "x"
    assert first.mode is AssignMode.UPDATE_ADD
    assert isinstance(loop, While)
    assert isinstance(loop.condition, Compare)
    assert loop.body.statements[0].mode is AssignMode.UPDATE_ADD
    assert loop.body.statements[1].mode is AssignMode.UPDATE_ADD


def test_parse_compound_logical_conditions():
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

    branch = program.body.statements[0]
    assert isinstance(branch, If)
    assert isinstance(branch.condition, BinOp)
    assert branch.condition.op == "&&"
    assert isinstance(branch.condition.left, Compare)
    assert isinstance(branch.condition.right, UnaryOp)
    assert branch.condition.right.op == "!"
    assert isinstance(branch.condition.right.operand, BinOp)
    assert branch.condition.right.operand.op == "||"


def test_error_messages_include_coordinates():
    with pytest.raises(ValidationError) as exc_info:
        parse_program(
            """
            void step(void) {
                int x;
                y = x + 1;
            }
            """
        )

    assert ":4:" in str(exc_info.value)


def test_reject_side_effecting_expression_usage():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            y = ++x + 1;
        }
        """
    )

    first, second = program.body.statements
    assert first.target == "x"
    assert first.mode is AssignMode.UPDATE_ADD
    assert second.target == "y"
    assert isinstance(second.value, BinOp)
    assert isinstance(second.value.left, Var)
    assert second.value.left.name == "x"


def test_reject_side_effecting_condition_usage():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            if (++x && y) {
                x = 0;
            }
        }
        """
    )

    first, second = program.body.statements
    assert first.target == "x"
    assert first.mode is AssignMode.UPDATE_ADD
    assert isinstance(second, If)
    assert isinstance(second.condition, BinOp)
    assert second.condition.op == "&&"


def test_parse_assignment_expression_rhs():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            y = (x = 3) + 1;
        }
        """
    )

    first, second = program.body.statements
    assert first.target == "x"
    assert first.mode is AssignMode.SET
    assert isinstance(first.value, IntConst)
    assert first.value.value == 3
    assert second.target == "y"
    assert isinstance(second.value, BinOp)
    assert isinstance(second.value.left, Var)
    assert second.value.left.name == "x"


def test_parse_assignment_expression_initializer():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y = (x = 2) + 1;
        }
        """
    )

    first, second = program.body.statements
    assert first.target == "x"
    assert first.mode is AssignMode.SET
    assert second.target == "y"
    assert isinstance(second.value, BinOp)


def test_parse_assignment_expression_if_condition():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            y = 2;
            if (x = y) {
                y += x;
            }
        }
        """
    )

    first, second, third = program.body.statements
    assert first.target == "y"
    assert second.target == "x"
    assert second.mode is AssignMode.SET
    assert isinstance(third, If)
    assert isinstance(third.condition, Compare)
    assert isinstance(third.condition.left, Var)
    assert third.condition.left.name == "x"


def test_reject_assignment_expression_updating_outer_target():
    with pytest.raises(UnsupportedSyntaxError) as exc_info:
        parse_program(
            """
            void step(void) {
                int x;
                x = (x = 1) + 2;
            }
            """
        )

    assert "must not update the assignment target" in str(exc_info.value)


def test_reject_compound_assignment_expression_updating_outer_target():
    with pytest.raises(UnsupportedSyntaxError) as exc_info:
        parse_program(
            """
            void step(void) {
                int x;
                x += (x = 1);
            }
            """
        )

    assert "must not update the assignment target" in str(exc_info.value)


def test_parse_postfix_expression_rhs():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            y = x++ + 1;
        }
        """
    )

    first, second = program.body.statements
    assert first.target == "y"
    assert isinstance(first.value, BinOp)
    assert isinstance(first.value.left, Var)
    assert first.value.left.name == "x"
    assert second.target == "x"
    assert second.mode is AssignMode.UPDATE_ADD


def test_parse_postfix_expression_initializer():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y = x++ + 1;
        }
        """
    )

    first, second = program.body.statements
    assert first.target == "y"
    assert isinstance(first.value, BinOp)
    assert second.target == "x"
    assert second.mode is AssignMode.UPDATE_ADD


def test_parse_postfix_expression_compound_assignment_rhs():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            y += x++;
        }
        """
    )

    first, second = program.body.statements
    assert first.target == "y"
    assert first.mode is AssignMode.UPDATE_ADD
    assert isinstance(first.value, Var)
    assert first.value.name == "x"
    assert second.target == "x"
    assert second.mode is AssignMode.UPDATE_ADD


def test_reject_postfix_side_effecting_condition_usage():
    program = parse_program(
        """
        void step(void) {
            int x;
            if (x++) {
                x = 0;
            }
        }
        """
    )

    assert program.variables == ("x",)
    assert [decl.role for decl in program.variable_decls] == [
        VariableRole.LOCAL,
        VariableRole.TEMP_EXPR,
    ]
    first, second, branch = program.body.statements
    assert first.target.startswith("__rcc_expr_tmp")
    assert first.mode is AssignMode.SET
    assert isinstance(first.value, Var)
    assert first.value.name == "x"
    assert second.target == "x"
    assert second.mode is AssignMode.UPDATE_ADD
    assert isinstance(branch, If)
    assert isinstance(branch.condition, Compare)
    assert isinstance(branch.condition.left, Var)
    assert branch.condition.left.name == first.target


def test_parse_postfix_expression_while_condition():
    program = parse_program(
        """
        void step(void) {
            int x;
            while (x--) {
                x = x - 1;
            }
        }
        """
    )

    assert program.variables == ("x",)
    first, second, loop = program.body.statements
    assert first.target.startswith("__rcc_expr_tmp")
    assert first.mode is AssignMode.SET
    assert second.target == "x"
    assert second.mode is AssignMode.UPDATE_SUB
    assert isinstance(loop, While)
    assert isinstance(loop.condition, Compare)
    assert isinstance(loop.condition.left, Var)
    assert loop.condition.left.name == first.target
    assert loop.body.statements[0].mode is AssignMode.UPDATE_SUB
    assert loop.body.statements[1].target == first.target
    assert loop.body.statements[2].target == "x"
    assert loop.body.statements[2].mode is AssignMode.UPDATE_SUB


def test_parse_postfix_comparison_conditions():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            if (x++ < y) {
                y = 0;
            }
            while (x-- > y) {
                x = y;
            }
        }
        """
    )

    first, second, branch, third, fourth, loop = program.body.statements
    assert first.target.startswith("__rcc_expr_tmp")
    assert isinstance(first.value, Compare)
    assert second.target == "x"
    assert second.mode is AssignMode.UPDATE_ADD
    assert isinstance(branch, If)
    assert isinstance(branch.condition.left, Var)
    assert branch.condition.left.name == first.target
    assert third.target.startswith("__rcc_expr_tmp")
    assert isinstance(third.value, Compare)
    assert fourth.target == "x"
    assert fourth.mode is AssignMode.UPDATE_SUB
    assert isinstance(loop, While)
    assert isinstance(loop.condition.left, Var)
    assert loop.condition.left.name == third.target


def test_parse_postfix_assignment_and_ternary_conditions():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            int z;
            if (x = y++) {
                z = 1;
            }
            if (x++ ? y : z) {
                y = 0;
            }
        }
        """
    )

    first, second, third, branch, fourth, fifth, branch2 = program.body.statements
    assert first.target == "x"
    assert first.mode is AssignMode.SET
    assert isinstance(first.value, Var)
    assert first.value.name == "y"
    assert second.target.startswith("__rcc_expr_tmp")
    assert second.mode is AssignMode.SET
    assert isinstance(second.value, Var)
    assert second.value.name == "x"
    assert third.target == "y"
    assert third.mode is AssignMode.UPDATE_ADD
    assert isinstance(branch, If)
    assert isinstance(branch.condition.left, Var)
    assert branch.condition.left.name == second.target
    assert fourth.target.startswith("__rcc_expr_tmp")
    assert fourth.mode is AssignMode.SET
    assert isinstance(fourth.value, Var)
    assert fourth.value.name == "x"
    assert fifth.target == "x"
    assert fifth.mode is AssignMode.UPDATE_ADD
    assert isinstance(branch2, If)
    assert isinstance(branch2.condition.left, TernaryOp)
    assert isinstance(branch2.condition.left.condition, Var)
    assert branch2.condition.left.condition.name == fourth.target


def test_parse_effectful_ternary_branch_expressions():
    program = parse_program(
        """
        void step(void) {
            int c;
            int x;
            int y;
            y = c ? ++x : 0;
            if (c ? x++ : y) {
                y = 1;
            }
        }
        """
    )

    assert isinstance(program.body, Block)


def test_parse_bitwise_and_shift_expressions():
    program = parse_program(
        """
        int g = (1 << 3) | 2;

        void step(void) {
            int x;
            int y;
            x = (y & 3) ^ (g >> 1);
            y = ~x | (g << 1);
        }
        """
    )

    assert program.initial_state["g"] == 10
    first, second = program.body.statements
    assert isinstance(first.value, BinOp)
    assert first.value.op == "^"
    assert isinstance(second.value, BinOp)
    assert second.value.op == "|"


def test_parse_division_and_remainder_expressions():
    program = parse_program(
        """
        int g = (-7 / 3) + (-7 % 3);

        void step(void) {
            int x;
            int y;
            x = y / 3;
            y = x % 3;
        }
        """
    )

    assert program.initial_state["g"] == -3
    first, second = program.body.statements
    assert isinstance(first.value, BinOp)
    assert first.value.op == "/"
    assert isinstance(second.value, BinOp)
    assert second.value.op == "%"


def test_parse_comma_operator_expressions():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            y = (x = 1, x + 2);
            if (x = 0, y) {
                x = 3;
            }
        }
        """
    )

    assert isinstance(program.body, Block)


def test_reject_postfix_inside_assignment_expression():
    with pytest.raises(UnsupportedSyntaxError) as exc_info:
        parse_program(
            """
            void step(void) {
                int x;
                int y;
                y = (x = y++) + 1;
            }
            """
        )

    assert "post-increment and post-decrement are not supported inside assignment expressions" in str(exc_info.value)


def test_reject_multiple_side_effecting_subexpressions():
    with pytest.raises(UnsupportedSyntaxError) as exc_info:
        parse_program(
            """
            void step(void) {
                int x;
                int y;
                y = ++x + ++y;
            }
            """
        )

    assert "only one side-effecting subexpression is supported" in str(exc_info.value)


def test_reject_same_variable_read_elsewhere_in_effectful_expression():
    with pytest.raises(UnsupportedSyntaxError) as exc_info:
        parse_program(
            """
            void step(void) {
                int x;
                int y;
                y = ++x + x;
            }
            """
        )

    assert "updated variable is not read elsewhere" in str(exc_info.value)


def test_reject_postfix_same_variable_read_elsewhere_in_effectful_expression():
    with pytest.raises(UnsupportedSyntaxError) as exc_info:
        parse_program(
            """
            void step(void) {
                int x;
                int y;
                y = x++ + x;
            }
            """
        )

    assert "updated variable is not read elsewhere" in str(exc_info.value)


def test_reject_right_operand_effect_of_short_circuit_expression():
    program = parse_program(
        """
        void step(void) {
            int x;
            int y;
            if (y && ++x) {
                x = 0;
            }
            if (y || x++) {
                y = 1;
            }
        }
        """
    )

    assert isinstance(program.body, Block)


def test_reject_unsupported_for_comma_expression_items():
    with pytest.raises(UnsupportedSyntaxError) as exc_info:
        parse_program(
            """
            void step(void) {
                int i;
                for (i = 0; i < 3; i++, i + 1) {
                    i++;
                }
            }
            """
        )

    assert "for-next comma expressions only support assignments and increment/decrement statements" in str(
        exc_info.value
    )


def test_parse_direct_self_recursive_helper_call_expression():
    program = parse_program(
        """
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
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_parse_direct_self_recursive_helper_call_expression_with_multiple_int_args():
    program = parse_program(
        """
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
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_parse_direct_self_recursive_helper_call_expression_with_local_addend():
    program = parse_program(
        """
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
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_parse_direct_self_recursive_helper_call_expression_with_if_else_returns():
    program = parse_program(
        """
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
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_parse_direct_self_recursive_helper_call_expression_with_local_update_before_return():
    program = parse_program(
        """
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
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_parse_direct_self_recursive_helper_call_expression_with_compound_addend():
    program = parse_program(
        """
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
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_parse_direct_self_recursive_helper_call_expression_with_conditional_addend():
    program = parse_program(
        """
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
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_parse_direct_self_recursive_helper_call_expression_with_conditional_argument():
    program = parse_program(
        """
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
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_parse_direct_self_recursive_helper_call_expression_with_recursive_call_on_right():
    program = parse_program(
        """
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
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_parse_direct_self_recursive_helper_call_expression_with_block_local_values():
    program = parse_program(
        """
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
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_parse_direct_self_recursive_helper_call_expression_with_multiple_pre_statements():
    program = parse_program(
        """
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
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_parse_helper_calling_direct_self_recursive_helper_expression():
    program = parse_program(
        """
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
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_parse_nested_helper_call_with_direct_self_recursive_helper_result():
    program = parse_program(
        """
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
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_parse_direct_self_recursive_helper_mixed_with_other_helper_call():
    program = parse_program(
        """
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
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_parse_tail_mutual_recursive_helper_calls():
    program = parse_program(
        """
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
    )

    assert program.name == "step"
    assert "y" in program.variables


def test_reject_additive_mutual_recursive_helper_calls():
    with pytest.raises(UnsupportedSyntaxError, match="recursive function calls are not supported"):
        parse_program(
            """
            int f(int x) {
                if (x == 0) {
                    return 0;
                }
                return g(x - 1) + 1;
            }

            int g(int x) {
                if (x == 0) {
                    return 0;
                }
                return f(x - 1);
            }

            void step(void) {
                int y;
                y = f(3);
            }
            """
        )


def test_parse_direct_self_recursive_helper_with_loop_before_recursion():
    """Loop without recursive call followed by recursive return is accepted."""
    program = parse_program(
        """
        int sum_down(int n) {
            int s;
            int i;
            s = 0;
            i = 0;
            while (i < n) {
                s = s + 1;
                i = i + 1;
            }
            if (n > 0) {
                return sum_down(n - 1) + s;
            }
            return 0;
        }

        void step(void) {
            int y;
            y = sum_down(3);
        }
        """
    )

    assert "y" in program.variables


def test_reject_direct_self_recursive_helper_with_loop_body():
    with pytest.raises(
        UnsupportedSyntaxError,
        match="recursive function calls are only supported as direct tail returns or direct self-recursive returns",
    ):
        parse_program(
            """
            int count_loop(int x) {
                while (x > 0) {
                    return count_loop(x - 1) + 1;
                }
                return 0;
            }

            void step(void) {
                int y;
                y = count_loop(3);
            }
            """
        )


def test_reject_direct_self_recursive_helper_with_multiple_recursive_calls():
    with pytest.raises(
        UnsupportedSyntaxError,
        match="recursive function calls are only supported as direct tail returns or direct self-recursive returns",
    ):
        parse_program(
            """
            int count_twice(int x) {
                if (x == 0) {
                    return 0;
                }
                return count_twice(x - 1) + count_twice(x - 1);
            }

            void step(void) {
                int y;
                y = count_twice(3);
            }
            """
        )


def test_reject_direct_self_recursive_helper_with_for_body():
    with pytest.raises(
        UnsupportedSyntaxError,
        match="recursive function calls are only supported as direct tail returns or direct self-recursive returns",
    ):
        parse_program(
            """
            int count_for(int x) {
                int i;
                for (i = 0; i < 1; i++) {
                    return count_for(x - 1) + 1;
                }
                return 0;
            }

            void step(void) {
                int y;
                y = count_for(3);
            }
            """
        )


def test_reject_direct_self_recursive_helper_with_do_while_body():
    with pytest.raises(
        UnsupportedSyntaxError,
        match="recursive function calls are only supported as direct tail returns or direct self-recursive returns",
    ):
        parse_program(
            """
            int count_do(int x) {
                if (x == 0) {
                    return 0;
                }
                do {
                    return count_do(x - 1) + 1;
                } while (x > 1);
            }

            void step(void) {
                int y;
                y = count_do(3);
            }
            """
        )


def test_reject_direct_self_recursive_helper_call_in_condition():
    with pytest.raises(
        UnsupportedSyntaxError,
        match="recursive function calls are not supported",
    ):
        parse_program(
            """
            int count_cond(int x) {
                if (count_cond(x - 1)) {
                    return 1;
                }
                return 0;
            }

            void step(void) {
                int y;
                y = count_cond(3);
            }
            """
        )


def test_reject_direct_self_recursive_helper_with_subtractive_addend():
    with pytest.raises(
        UnsupportedSyntaxError,
        match="recursive function calls are only supported as direct tail returns or direct self-recursive returns",
    ):
        parse_program(
            """
            int count_sub(int x) {
                if (x == 0) {
                    return 0;
                }
                return count_sub(x - 1) - 1;
            }

            void step(void) {
                int y;
                y = count_sub(3);
            }
            """
        )


def test_reject_direct_self_recursive_helper_with_recursive_call_on_rhs_of_subtraction():
    with pytest.raises(
        UnsupportedSyntaxError,
        match="recursive function calls are only supported as direct tail returns or direct self-recursive returns",
    ):
        parse_program(
            """
            int count_sub_right(int x) {
                if (x == 0) {
                    return 0;
                }
                return 1 - count_sub_right(x - 1);
            }

            void step(void) {
                int y;
                y = count_sub_right(3);
            }
            """
        )


def test_reject_direct_self_recursive_helper_with_extra_additive_layer():
    with pytest.raises(
        UnsupportedSyntaxError,
        match="recursive function calls are only supported as direct tail returns or direct self-recursive returns",
    ):
        parse_program(
            """
            int bump(int x) {
                return x + 1;
            }

            int count_mix(int x) {
                if (x == 0) {
                    return 0;
                }
                return count_mix(x - 1) + bump(x) + 1;
            }

            void step(void) {
                int y;
                y = count_mix(3);
            }
            """
        )


def test_parse_paper_core_nested_while_program():
    program = parse_program(
        """
        int g = 2;

        void step(void) {
            int x;
            int y;
            x = g;
            while (x < 4) {
                if (y < 1) {
                    y = y + 1;
                }
                x = x + 1;
            }
        }
        """,
        paper_core=True,
    )

    assert program.name == "step"
    assert "g" in program.variables
    assert "x" in program.variables
    assert "y" in program.variables


def test_reject_for_loop_in_paper_core_mode():
    with pytest.raises(UnsupportedSyntaxError, match="paper-core mode does not support For"):
        parse_program(
            """
            void step(void) {
                int x;
                for (x = 0; x < 3; x = x + 1) {
                    x = x + 1;
                }
            }
            """,
            paper_core=True,
        )


def test_reject_truthy_condition_in_paper_core_mode():
    with pytest.raises(UnsupportedSyntaxError, match="paper-core mode only supports comparison conditions"):
        parse_program(
            """
            void step(void) {
                int x;
                while (x) {
                    x = x + 1;
                }
            }
            """,
            paper_core=True,
        )


def test_reject_pointer_decl_in_paper_core_mode():
    with pytest.raises(UnsupportedSyntaxError, match="paper-core mode only supports int local variable declarations"):
        parse_program(
            """
            void step(void) {
                int x;
                int *p;
                x = 1;
            }
            """,
            paper_core=True,
        )


def test_parse_float_comparison_in_if():
    program = parse_program(
        """
        float x;
        float y;
        int r;

        void step(void) {
            if (x < y) {
                r = 1;
            } else {
                r = 0;
            }
        }
        """
    )

    if_stmt = program.body.statements[0]
    assert isinstance(if_stmt, If)
    cond = if_stmt.condition
    assert isinstance(cond, Compare)
    assert cond.op == "<"
    assert isinstance(cond.left, Var)
    assert isinstance(cond.right, Var)
    assert cond.left.name == "x"
    assert cond.right.name == "y"
