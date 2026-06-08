from __future__ import annotations

from dataclasses import dataclass, field

from pycparser import c_ast, c_parser

from .errors import ParseError, UnsupportedSyntaxError, ValidationError
from .ir import (
    ArrayAssign,
    ArrayDecl,
    ArrayRead,
    Assign,
    AssignMode,
    BinOp,
    Block,
    Compare,
    Expr,
    FloatConst,
    If,
    IntConst,
    PutChar,
    PutsString,
    PrintInt,
    Program,
    Require,
    TernaryOp,
    UnaryOp,
    Var,
    VariableDecl,
    VariableRole,
    ScalarType,
    While,
)

_ARITH_BINOPS = {"+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"}
_POINTER_REF_PREFIX = "__ptr__:"


@dataclass
class DynamicPointerTarget:
    elements: tuple[str, ...]
    index_var: str


@dataclass
class _LoweringContext:
    variable_decls: list[VariableDecl] = field(default_factory=list)
    scopes: list[dict[str, str]] = field(default_factory=lambda: [{}])
    array_scopes: list[dict[str, tuple[str, ...]]] = field(default_factory=lambda: [{}])
    vla_scopes: list[dict[str, str]] = field(default_factory=lambda: [{}])
    struct_scopes: list[dict[str, dict[str, str]]] = field(default_factory=lambda: [{}])
    pointer_scopes: list[dict[str, str | DynamicPointerTarget | None]] = field(default_factory=lambda: [{}])
    used_internal_names: set[str] = field(default_factory=set)
    functions: dict[str, c_ast.FuncDef] = field(default_factory=dict)
    struct_defs: dict[str, tuple[tuple[str, ScalarType | str], ...]] = field(default_factory=dict)
    call_stack: list[str] = field(default_factory=list)
    array_dimensions: dict[str, tuple[int, ...]] = field(default_factory=dict)
    _const_values: dict[str, int] = field(default_factory=dict)
    _tracked_values: dict[str, int] = field(default_factory=dict)
    _type_aliases: dict[str, list[str]] = field(default_factory=dict)
    goto_flags: dict[str, str] = field(default_factory=dict)

    def push_scope(self) -> None:
        self.scopes.append({})
        self.array_scopes.append({})
        self.vla_scopes.append({})
        self.struct_scopes.append({})
        self.pointer_scopes.append({})

    def pop_scope(self) -> None:
        self.scopes.pop()
        self.array_scopes.pop()
        self.vla_scopes.pop()
        self.struct_scopes.pop()
        self.pointer_scopes.pop()

    def declare(
        self,
        source_name: str,
        role: VariableRole,
        node: c_ast.Node | None = None,
        *,
        scalar_type: ScalarType = ScalarType.INT,
        initial_value: int | None = None,
    ) -> str:
        scope = self.scopes[-1]
        if source_name in scope:
            _raise_validation(node, f"duplicate declaration in the same scope: {source_name}")
        internal_name = self._fresh_name(source_name)
        scope[source_name] = internal_name
        self.variable_decls.append(
            VariableDecl(
                name=internal_name,
                role=role,
                source_name=source_name,
                scalar_type=scalar_type,
                initial_value=initial_value,
                coord=_coord_str(node),
            )
        )
        return internal_name

    def resolve(self, source_name: str, node: c_ast.Node | None = None) -> str:
        for scope in reversed(self.scopes):
            if source_name in scope:
                return scope[source_name]
        _raise_validation(node, f"use of undeclared variable: {source_name}")

    def declare_array(
        self,
        source_name: str,
        size: int,
        role: VariableRole,
        node: c_ast.Node | None = None,
        *,
        scalar_type: ScalarType = ScalarType.INT,
        initial_values: tuple[int, ...] | None = None,
        dimensions: tuple[int, ...] | None = None,
    ) -> tuple[str, ...]:
        array_scope = self.array_scopes[-1]
        scalar_scope = self.scopes[-1]
        if source_name in array_scope or source_name in scalar_scope:
            _raise_validation(node, f"duplicate declaration in the same scope: {source_name}")
        names = tuple(self._fresh_name(f"{source_name}__{index}") for index in range(size))
        array_scope[source_name] = names
        if dimensions is not None and len(dimensions) > 1:
            self.array_dimensions[source_name] = dimensions
        for index, internal_name in enumerate(names):
            self.variable_decls.append(
                VariableDecl(
                    name=internal_name,
                    role=role,
                    source_name=f"{source_name}[{index}]",
                    scalar_type=scalar_type,
                    initial_value=initial_values[index] if initial_values is not None else None,
                    coord=_coord_str(node),
                )
            )
        return names

    def resolve_array(self, source_name: str, index: int, node: c_ast.Node | None = None) -> str:
        for scope in reversed(self.array_scopes):
            if source_name in scope:
                names = scope[source_name]
                if index < 0 or index >= len(names):
                    _raise_validation(node, f"array index out of bounds for {source_name}: {index}")
                return names[index]
        _raise_validation(node, f"use of undeclared array: {source_name}")

    def resolve_array_names(self, source_name: str, node: c_ast.Node | None = None) -> tuple[str, ...]:
        for scope in reversed(self.array_scopes):
            if source_name in scope:
                return scope[source_name]
        _raise_validation(node, f"use of undeclared array: {source_name}")

    def declare_vla(self, source_name: str, node: c_ast.Node | None = None) -> str:
        if (
            source_name in self.scopes[-1]
            or source_name in self.array_scopes[-1]
            or source_name in self.vla_scopes[-1]
            or source_name in self.struct_scopes[-1]
            or source_name in self.pointer_scopes[-1]
        ):
            _raise_validation(node, f"duplicate declaration in the same scope: {source_name}")
        internal_name = self._fresh_name(source_name)
        self.vla_scopes[-1][source_name] = internal_name
        return internal_name

    def is_vla(self, source_name: str) -> bool:
        return any(source_name in scope for scope in reversed(self.vla_scopes))

    def resolve_vla(self, source_name: str, node: c_ast.Node | None = None) -> str:
        for scope in reversed(self.vla_scopes):
            if source_name in scope:
                return scope[source_name]
        _raise_validation(node, f"use of undeclared array: {source_name}")

    def declare_struct(
        self,
        source_name: str,
        struct_name: str,
        role: VariableRole,
        node: c_ast.Node | None = None,
        *,
        initial_values: dict[str, int | float] | None = None,
    ) -> dict[str, str]:
        struct_scope = self.struct_scopes[-1]
        if (
            source_name in struct_scope
            or source_name in self.scopes[-1]
            or source_name in self.array_scopes[-1]
            or source_name in self.vla_scopes[-1]
        ):
            _raise_validation(node, f"duplicate declaration in the same scope: {source_name}")
        if struct_name not in self.struct_defs:
            _raise_validation(node, f"use of undeclared struct type: {struct_name}")
        fields = self.struct_defs[struct_name]
        mapping: dict[str, str] = {}
        for field_name, field_info in fields:
            if isinstance(field_info, ScalarType):
                internal_name = self._fresh_name(f"{source_name}__{field_name}")
                mapping[field_name] = internal_name
                self.variable_decls.append(
                    VariableDecl(
                        name=internal_name,
                        role=role,
                        source_name=f"{source_name}.{field_name}",
                        scalar_type=field_info,
                        initial_value=initial_values[field_name] if initial_values is not None else None,
                        coord=_coord_str(node),
                    )
                )
            else:
                # Nested struct field — field_info is the struct type name
                nested_name = f"{source_name}__{field_name}"
                self.declare_struct(nested_name, field_info, role, node)
                mapping[field_name] = f"__struct__:{nested_name}"
        struct_scope[source_name] = mapping
        return mapping

    def resolve_struct_field(self, source_name: str, field_name: str, node: c_ast.Node | None = None) -> str:
        for scope in reversed(self.struct_scopes):
            if source_name in scope:
                mapping = scope[source_name]
                if field_name not in mapping:
                    _raise_validation(node, f"struct field does not exist: {source_name}.{field_name}")
                result = mapping[field_name]
                # For nested struct fields, return the __struct__: sentinel
                # so that further .field access can chain
                return result
        _raise_validation(node, f"use of undeclared struct variable: {source_name}")

    def is_struct_var(self, source_name: str) -> bool:
        return any(source_name in scope for scope in reversed(self.struct_scopes))

    def declare_pointer(self, source_name: str, node: c_ast.Node | None = None) -> None:
        if (
            source_name in self.scopes[-1]
            or source_name in self.array_scopes[-1]
            or source_name in self.vla_scopes[-1]
            or source_name in self.struct_scopes[-1]
            or source_name in self.pointer_scopes[-1]
        ):
            _raise_validation(node, f"duplicate declaration in the same scope: {source_name}")
        self.pointer_scopes[-1][source_name] = None

    def is_pointer(self, source_name: str) -> bool:
        return any(source_name in scope for scope in reversed(self.pointer_scopes))

    def assign_pointer(self, source_name: str, target_name: str, node: c_ast.Node | None = None) -> None:
        for scope in reversed(self.pointer_scopes):
            if source_name in scope:
                scope[source_name] = target_name
                return
        _raise_validation(node, f"use of undeclared pointer: {source_name}")

    def assign_dynamic_pointer(
        self, source_name: str, target: DynamicPointerTarget, node: c_ast.Node | None = None,
    ) -> None:
        for scope in reversed(self.pointer_scopes):
            if source_name in scope:
                scope[source_name] = target
                return
        _raise_validation(node, f"use of undeclared pointer: {source_name}")

    def is_dynamic_pointer(self, source_name: str) -> bool:
        for scope in reversed(self.pointer_scopes):
            if source_name in scope:
                return isinstance(scope[source_name], DynamicPointerTarget)
        return False

    def resolve_dynamic_pointer(self, source_name: str, node: c_ast.Node | None = None) -> DynamicPointerTarget:
        for scope in reversed(self.pointer_scopes):
            if source_name in scope:
                target = scope[source_name]
                if not isinstance(target, DynamicPointerTarget):
                    _raise_validation(node, f"pointer is not a dynamic pointer: {source_name}")
                return target
        _raise_validation(node, f"use of undeclared pointer: {source_name}")

    def resolve_pointer(self, source_name: str, node: c_ast.Node | None = None) -> str:
        for scope in reversed(self.pointer_scopes):
            if source_name in scope:
                target = scope[source_name]
                if target is None:
                    _raise_validation(node, f"use of uninitialized pointer: {source_name}")
                if isinstance(target, DynamicPointerTarget):
                    _raise_validation(node, f"dynamic pointer cannot be resolved statically: {source_name}")
                return target
        _raise_validation(node, f"use of undeclared pointer: {source_name}")

    def resolve_pointer_binding(
        self,
        source_name: str,
        node: c_ast.Node | None = None,
    ) -> str | DynamicPointerTarget:
        for scope in reversed(self.pointer_scopes):
            if source_name in scope:
                target = scope[source_name]
                if target is None:
                    _raise_validation(node, f"use of uninitialized pointer: {source_name}")
                return target
        _raise_validation(node, f"use of undeclared pointer: {source_name}")

    def resolve_pointer_offset(self, source_name: str, offset: int, node: c_ast.Node | None = None) -> str:
        target = self.resolve_pointer(source_name, node)
        for scope in reversed(self.array_scopes):
            for array_name, names in scope.items():
                if target not in names:
                    continue
                index = names.index(target) + offset
                if index < 0 or index >= len(names):
                    _raise_validation(node, f"pointer offset out of bounds for {array_name}: {index}")
                return names[index]
        _raise_unsupported(node, "pointer arithmetic is only supported for pointers to named array elements")

    def _fresh_name(self, base: str) -> str:
        if base not in self.used_internal_names:
            self.used_internal_names.add(base)
            return base
        index = 1
        candidate = f"{base}__{index}"
        while candidate in self.used_internal_names:
            index += 1
            candidate = f"{base}__{index}"
        self.used_internal_names.add(candidate)
        return candidate

    def allocate_temp(
        self,
        base: str,
        node: c_ast.Node | None = None,
        *,
        scalar_type: ScalarType = ScalarType.INT,
    ) -> str:
        internal_name = self._fresh_name(base)
        self.variable_decls.append(
            VariableDecl(
                name=internal_name,
                role=VariableRole.TEMP_EXPR,
                source_name=base,
                scalar_type=scalar_type,
                coord=_coord_str(node),
            )
        )
        return internal_name


@dataclass(frozen=True)
class _LoweredExpr:
    prefix_statements: tuple[Assign, ...]
    expr: Expr
    suffix_statements: tuple[Assign, ...] = ()
    effect_target: str | None = None


@dataclass(frozen=True)
class _LoweredCondition:
    setup_statements: tuple = ()
    expr: Expr = Compare(op="!=", left=IntConst(0), right=IntConst(0))


@dataclass(frozen=True)
class _ArrayRefInfo:
    kind: str
    source_name: str
    indices: tuple[c_ast.Node, ...]


_PAPER_CORE_COMPARE_OPS = {"==", "!=", "<", "<=", ">", ">="}
_PAPER_CORE_EXPR_BINOPS = {"+", "-", "*"}


def parse_program(source: str, *, paper_core: bool = False) -> Program:
    parser = c_parser.CParser()
    try:
        file_ast = parser.parse(source)
    except Exception as exc:  # pycparser exposes heterogeneous parse errors
        raise ParseError(str(exc)) from exc

    if paper_core:
        _validate_paper_core_ast(file_ast)

    context = _LoweringContext()
    for ext in file_ast.ext:
        if isinstance(ext, c_ast.Decl) and isinstance(ext.type, c_ast.Enum):
            val = 0
            for e in (ext.type.values.enumerators if ext.type.values else []):
                if e.value is not None:
                    val = int(_evaluate_const_expr(
                        _lower_expr(e.value, context), e.value,
                        const_env=_global_const_env(context)))
                context._const_values[e.name] = val
                val += 1
            continue
        if isinstance(ext, c_ast.Decl):
            if getattr(ext, 'storage', None) and 'extern' in ext.storage:
                continue
            if _is_struct_definition_decl(ext):
                _register_struct_decl(ext, context)
                continue
            _collect_global_decl(ext, context)
            continue
        if isinstance(ext, c_ast.Typedef):
            if (
                isinstance(ext.type, c_ast.TypeDecl)
                and isinstance(ext.type.type, c_ast.IdentifierType)
            ):
                context._type_aliases[ext.name] = ext.type.type.names
            continue
        if isinstance(ext, c_ast.FuncDef):
            _validate_function_decl(ext.decl)
            if ext.decl.name in context.functions:
                raise ValidationError(f"duplicate function definition: {ext.decl.name}")
            context.functions[ext.decl.name] = ext
            continue
        _raise_unsupported(ext, f"unsupported top-level node: {type(ext).__name__}")

    if not context.functions:
        raise ValidationError("expected a single void function")
    if len(context.functions) == 1:
        func_def = next(iter(context.functions.values()))
    else:
        func_def = context.functions.get("step")
        if func_def is None:
            raise ValidationError("multiple functions are supported only when one entry function is named step")
    _validate_entry_function_decl(func_def.decl)

    if not isinstance(func_def.body, c_ast.Compound):
        raise ValidationError("function body must be a compound statement")

    context.call_stack.append(func_def.decl.name)
    try:
        entry_params = tuple(_function_params(func_def.decl))
        entry_items = func_def.body.block_items or []
        if _contains_direct_return_items(entry_items):
            body = _lower_entry_body_items(
                entry_items,
                context,
                params=entry_params,
                return_type=_function_return_type_name(func_def.decl),
                coord=_coord_str(func_def.decl),
            )
        else:
            body = _lower_compound(func_def.body, context=context, pre_decls=entry_params)
    finally:
        context.call_stack.pop()
    return Program(name=func_def.decl.name, variable_decls=tuple(context.variable_decls), body=body)


def _validate_paper_core_ast(file_ast: c_ast.FileAST) -> None:
    global_names: set[str] = set()
    func_defs = [ext for ext in file_ast.ext if isinstance(ext, c_ast.FuncDef)]
    if len(func_defs) != 1:
        raise ValidationError("paper-core mode requires exactly one function definition")

    for ext in file_ast.ext:
        if isinstance(ext, c_ast.Decl):
            if _is_struct_definition_decl(ext):
                _raise_unsupported(ext, "paper-core mode does not support struct definitions")
            if isinstance(ext.type, c_ast.FuncDecl):
                _raise_unsupported(ext, "paper-core mode does not support function declarations")
            _validate_paper_core_global_decl(ext, global_names)
            global_names.add(ext.name)
            continue
        if isinstance(ext, c_ast.FuncDef):
            _validate_paper_core_function(ext, global_names)
            continue
        _raise_unsupported(ext, f"paper-core mode does not support top-level {type(ext).__name__}")


def _validate_paper_core_global_decl(node: c_ast.Decl, global_names: set[str]) -> None:
    if not _is_paper_core_int_decl(node):
        _raise_unsupported(node, "paper-core mode only supports int global variable declarations")
    if node.init is not None:
        _validate_paper_core_const_expr(node.init, global_names)


def _validate_paper_core_function(node: c_ast.FuncDef, global_names: set[str]) -> None:
    if not isinstance(node.decl.type, c_ast.FuncDecl):
        raise ValidationError("function declaration is malformed")
    func_decl = node.decl.type
    if _function_params(node.decl):
        _raise_unsupported(node.decl, "paper-core mode does not support function parameters")
    if not isinstance(func_decl.type, c_ast.TypeDecl) or not isinstance(func_decl.type.type, c_ast.IdentifierType):
        _raise_unsupported(node.decl, "paper-core mode only supports void step(void)-style entry functions")
    if func_decl.type.type.names != ["void"]:
        _raise_unsupported(node.decl, "paper-core mode only supports void step(void)-style entry functions")
    if not isinstance(node.body, c_ast.Compound):
        raise ValidationError("function body must be a compound statement")
    _validate_paper_core_compound(node.body, global_names, local_names=set())


def _validate_paper_core_compound(
    node: c_ast.Compound,
    global_names: set[str],
    *,
    local_names: set[str],
) -> None:
    scope_names = set(local_names)
    for item in node.block_items or []:
        if isinstance(item, c_ast.Decl):
            if not _is_paper_core_int_decl(item):
                _raise_unsupported(item, "paper-core mode only supports int local variable declarations")
            if item.name in scope_names:
                _raise_validation(item, f"duplicate declaration in the same scope: {item.name}")
            if item.init is not None:
                _validate_paper_core_expr(item.init, global_names, scope_names)
            scope_names.add(item.name)
            continue
        _validate_paper_core_stmt(item, global_names, scope_names)


def _validate_paper_core_stmt(node: c_ast.Node, global_names: set[str], local_names: set[str]) -> None:
    if isinstance(node, c_ast.Compound):
        _validate_paper_core_compound(node, global_names, local_names=local_names)
        return
    if isinstance(node, c_ast.Assignment):
        _validate_paper_core_assignment(node, global_names, local_names)
        return
    if isinstance(node, c_ast.If):
        _validate_paper_core_condition(node.cond, global_names, local_names)
        _validate_paper_core_stmt(node.iftrue, global_names, local_names)
        if node.iffalse is not None:
            _validate_paper_core_stmt(node.iffalse, global_names, local_names)
        return
    if isinstance(node, c_ast.While):
        _validate_paper_core_condition(node.cond, global_names, local_names)
        _validate_paper_core_stmt(node.stmt, global_names, local_names)
        return
    if isinstance(node, c_ast.EmptyStatement):
        _raise_unsupported(node, "paper-core mode does not support empty statements")
    _raise_unsupported(node, f"paper-core mode does not support {type(node).__name__}")


def _validate_paper_core_assignment(node: c_ast.Assignment, global_names: set[str], local_names: set[str]) -> None:
    if node.op != "=":
        _raise_unsupported(node, "paper-core mode only supports '=' assignments")
    if not isinstance(node.lvalue, c_ast.ID):
        _raise_unsupported(node, "paper-core mode only supports simple variable assignment targets")
    _validate_paper_core_name(node.lvalue.name, node.lvalue, global_names, local_names)
    _validate_paper_core_expr(node.rvalue, global_names, local_names)


def _validate_paper_core_condition(node: c_ast.Node, global_names: set[str], local_names: set[str]) -> None:
    if not isinstance(node, c_ast.BinaryOp) or node.op not in _PAPER_CORE_COMPARE_OPS:
        _raise_unsupported(node, "paper-core mode only supports comparison conditions")
    _validate_paper_core_expr(node.left, global_names, local_names)
    _validate_paper_core_expr(node.right, global_names, local_names)


def _validate_paper_core_const_expr(node: c_ast.Node, global_names: set[str]) -> None:
    _validate_paper_core_expr(node, global_names, set(), allow_global_refs=True)


def _validate_paper_core_expr(
    node: c_ast.Node,
    global_names: set[str],
    local_names: set[str],
    *,
    allow_global_refs: bool = True,
) -> None:
    if isinstance(node, c_ast.ID):
        _validate_paper_core_name(node.name, node, global_names if allow_global_refs else set(), local_names)
        return
    if isinstance(node, c_ast.Constant):
        if node.type != "int":
            _raise_unsupported(node, "paper-core mode only supports int constants")
        return
    if isinstance(node, c_ast.BinaryOp):
        if node.op not in _PAPER_CORE_EXPR_BINOPS:
            _raise_unsupported(node, f"paper-core mode does not support binary operator {node.op!r}")
        _validate_paper_core_expr(node.left, global_names, local_names, allow_global_refs=allow_global_refs)
        _validate_paper_core_expr(node.right, global_names, local_names, allow_global_refs=allow_global_refs)
        return
    if isinstance(node, c_ast.UnaryOp):
        if node.op not in {"-", "+"}:
            _raise_unsupported(node, f"paper-core mode does not support unary operator {node.op!r}")
        _validate_paper_core_expr(node.expr, global_names, local_names, allow_global_refs=allow_global_refs)
        return
    _raise_unsupported(node, f"paper-core mode does not support expression node {type(node).__name__}")


def _validate_paper_core_name(
    name: str,
    node: c_ast.Node,
    global_names: set[str],
    local_names: set[str],
) -> None:
    if name in local_names or name in global_names:
        return
    _raise_validation(node, f"use of undeclared variable: {name}")


def _is_paper_core_int_decl(node: c_ast.Decl) -> bool:
    return (
        isinstance(node.type, c_ast.TypeDecl)
        and isinstance(node.type.type, c_ast.IdentifierType)
        and node.type.type.names == ["int"]
    )


def _collect_global_decl(decl: c_ast.Decl, context: _LoweringContext) -> None:
    if _is_struct_pointer_decl(decl):
        context.declare_pointer(decl.name, decl)
        if decl.init is not None:
            context.assign_pointer(decl.name, _resolve_address_of_target(decl.init, context), decl)
        return
    if _is_supported_pointer_decl(decl):
        context.declare_pointer(decl.name, decl)
        if decl.init is not None:
            context.assign_pointer(decl.name, _resolve_address_of_target(decl.init, context), decl)
        return
    if _is_struct_var_decl(decl):
        if decl.init is None:
            _declare_struct_var(decl, context, VariableRole.GLOBAL)
            return
        _declare_struct_var_with_initializer(decl, context, VariableRole.GLOBAL)
        return
    if _is_struct_array_decl(decl):
        _declare_struct_array(decl, context, VariableRole.GLOBAL)
        return
    _validate_vla_decl_shape(decl)
    if _is_supported_vla_decl(decl):
        _raise_unsupported(decl, "variable-length arrays are only supported in local compound blocks")
    if _is_supported_scalar_array_decl(decl):
        if decl.init is None:
            _declare_array(decl, context, VariableRole.GLOBAL)
            return
        _declare_array_with_initializer(decl, context, VariableRole.GLOBAL)
        return
    scalar_type = _validate_scalar_decl(decl, context._type_aliases)
    initial_value = None
    if decl.init is not None:
        initial_value = _evaluate_const_expr(
            _lower_expr(decl.init, context),
            decl.init,
            const_env=_global_const_env(context),
        )
    context.declare(decl.name, VariableRole.GLOBAL, decl, scalar_type=scalar_type, initial_value=initial_value)


def _validate_function_decl(decl: c_ast.Decl) -> None:
    if not isinstance(decl.type, c_ast.FuncDecl):
        raise ValidationError("top-level function declaration is malformed")
    if decl.name is None:
        raise ValidationError("function must be named")
    if decl.type.args is not None and decl.type.args.params:
        params = decl.type.args.params
        if not (_is_void_parameter_list(params) or _is_supported_parameter_list(params)):
            _raise_unsupported(
                decl,
                "only int, unsigned int, unsigned char, unsigned short, unsigned long, float, double, char, short, and long parameters are supported",
            )
    return_type_name = _function_return_type_name(decl)
    if return_type_name is None:
        _raise_unsupported(decl, "unsupported function return type")


def _validate_entry_function_decl(decl: c_ast.Decl) -> None:
    return_type_name = _function_return_type_name(decl)
    if return_type_name not in {"void", *tuple(_RETURN_TYPE_TO_SCALAR.keys())}:
        _raise_unsupported(
            decl,
            "only void, int, unsigned int, unsigned char, unsigned short, unsigned long, float, double, char, short, and long entry functions are supported",
        )


def _is_void_parameter_list(params: list[c_ast.Node]) -> bool:
    if len(params) != 1:
        return False
    param = params[0]
    return (
        isinstance(param, c_ast.Typename)
        and isinstance(param.type, c_ast.TypeDecl)
        and isinstance(param.type.type, c_ast.IdentifierType)
        and param.type.type.names == ["void"]
    )


def _is_supported_parameter_list(params: list[c_ast.Node]) -> bool:
    return all(
        isinstance(param, c_ast.Decl)
        and _decl_scalar_type(param) in {
            ScalarType.INT,
            ScalarType.UNSIGNED_INT,
            ScalarType.UNSIGNED_CHAR,
            ScalarType.UNSIGNED_SHORT,
            ScalarType.UNSIGNED_LONG,
            ScalarType.FLOAT,
            ScalarType.DOUBLE,
            ScalarType.CHAR,
            ScalarType.SHORT,
            ScalarType.LONG,
        }
        and param.name is not None
        for param in params
    )


def _function_return_type_name(decl: c_ast.Decl) -> str | None:
    return_type = decl.type.type
    if (
        isinstance(return_type, c_ast.TypeDecl)
        and isinstance(return_type.type, c_ast.IdentifierType)
        and return_type.type.names in (
            ["void"],
            ["int"],
            ["unsigned", "int"],
            ["unsigned", "char"],
            ["unsigned", "short"],
            ["unsigned", "short", "int"],
            ["unsigned", "long"],
            ["unsigned", "long", "int"],
            ["float"],
            ["double"],
            ["char"],
            ["short"],
            ["short", "int"],
            ["long"],
            ["long", "int"],
        )
    ):
        return " ".join(return_type.type.names)
    return None


def _decl_scalar_type(decl: c_ast.Decl) -> ScalarType:
    return _validate_scalar_decl(decl)


_RETURN_TYPE_TO_SCALAR: dict[str, ScalarType] = {
    "int": ScalarType.INT,
    "unsigned int": ScalarType.UNSIGNED_INT,
    "unsigned char": ScalarType.UNSIGNED_CHAR,
    "unsigned short": ScalarType.UNSIGNED_SHORT,
    "unsigned short int": ScalarType.UNSIGNED_SHORT,
    "unsigned long": ScalarType.UNSIGNED_LONG,
    "unsigned long int": ScalarType.UNSIGNED_LONG,
    "float": ScalarType.FLOAT,
    "double": ScalarType.DOUBLE,
    "char": ScalarType.CHAR,
    "short": ScalarType.SHORT,
    "short int": ScalarType.SHORT,
    "long": ScalarType.LONG,
    "long int": ScalarType.LONG,
}


def _function_params(decl: c_ast.Decl) -> list[c_ast.Node]:
    assert isinstance(decl.type, c_ast.FuncDecl)
    params = decl.type.args.params if decl.type.args is not None else []
    if params and _is_void_parameter_list(params):
        return []
    return params


def _lower_compound_decl_item(
    item: c_ast.Decl,
    context: _LoweringContext,
    block_depth: int,
    statements: list,
) -> None:
    role = VariableRole.LOCAL if block_depth == 0 else VariableRole.BLOCK_LOCAL
    if getattr(item, 'quals', None) and "const" in item.quals and item.init is not None:
        try:
            val = _evaluate_const_expr(
                _lower_expr(item.init, context), item.init,
                const_env=_global_const_env(context))
            context._const_values[item.name] = int(val)
            return
        except Exception:
            pass
    if _is_struct_pointer_decl(item):
        context.declare_pointer(item.name, item)
        if item.init is not None:
            context.assign_pointer(item.name, _resolve_address_of_target(item.init, context), item)
        return
    if _is_supported_pointer_decl(item):
        context.declare_pointer(item.name, item)
        if item.init is not None:
            context.assign_pointer(item.name, _resolve_address_of_target(item.init, context), item)
        return
    if _is_struct_var_decl(item):
        if item.init is None:
            _declare_struct_var(item, context, role)
        else:
            statements.extend(_lower_struct_decl_with_initializer(item, context, role))
        return
    if _is_struct_array_decl(item):
        _declare_struct_array(item, context, role)
        return
    _validate_vla_decl_shape(item)
    if _is_supported_vla_decl(item):
        statements.extend(_lower_vla_decl_item(item, context))
        return
    if _is_supported_scalar_array_decl(item):
        if item.init is None:
            _declare_array(item, context, role)
        else:
            statements.extend(_lower_array_decl_with_initializer(item, context, role))
        return
    scalar_type = _validate_scalar_decl(item, context._type_aliases)
    internal_name = context.declare(item.name, role, item, scalar_type=scalar_type)
    if item.init is not None:
        init_expr = _lower_expr_with_effects(item.init, context)
        if init_expr.effect_target == internal_name:
            _raise_unsupported(item.init, "initializer must not update the variable being declared")
        statements.extend(init_expr.prefix_statements)
        statements.append(Assign(target=internal_name, value=init_expr.expr, mode=AssignMode.SET, coord=_coord_str(item)))
        statements.extend(init_expr.suffix_statements)


def _lower_compound(
    compound: c_ast.Compound,
    *,
    context: _LoweringContext,
    block_depth: int = 0,
    pre_decls: tuple[c_ast.Decl, ...] | None = None,
) -> Block:
    items = _normalize_backward_goto_loops(compound.block_items or [])

    # Detect cross-block goto targets: labels in this compound targeted by gotos in nested if bodies.
    local_label_names = {it.name for it in items if isinstance(it, c_ast.Label)}
    cross_block_targets: dict[str, str] = {}  # label_name -> flag_var_name
    for i, it in enumerate(items):
        if isinstance(it, c_ast.Label) and it.name in local_label_names and it.name not in cross_block_targets:
            label_name = it.name
            for j in range(i):
                src = items[j]
                if isinstance(src, (c_ast.While, c_ast.DoWhile, c_ast.For, c_ast.If)) and _block_contains_goto_to(src, label_name):
                    flag_name = context.allocate_temp(f"__rcc_goto_{label_name}")
                    cross_block_targets[label_name] = flag_name
                    context.goto_flags[label_name] = flag_name
                    break

    context.push_scope()
    statements = []
    try:
        if pre_decls:
            for decl in pre_decls:
                assert isinstance(decl, c_ast.Decl)
                context.declare(decl.name, VariableRole.LOCAL, decl)

        if not cross_block_targets:
            # Simple path: no cross-block gotos
            for item in _normalize_compound_items(items, outer_goto_labels=frozenset(context.goto_flags.keys())):
                if isinstance(item, c_ast.Decl):
                    _lower_compound_decl_item(item, context, block_depth, statements)
                    continue
                lowered = _lower_stmt(item, context=context)
                if not isinstance(item, c_ast.Compound) and isinstance(lowered, Block):
                    statements.extend(lowered.statements)
                else:
                    statements.append(lowered)
        else:
            # Cross-block goto path: manual item processing with flag tracking
            for flag_name in cross_block_targets.values():
                statements.append(Assign(target=flag_name, value=IntConst(0), mode=AssignMode.SET, coord=None))

            active_flags: set[str] = set()  # labels whose flags might currently be set
            label_pos = {it.name: i for i, it in enumerate(items) if isinstance(it, c_ast.Label)}

            i = 0
            while i < len(items):
                item = items[i]

                # Same-block goto: skip to label
                if isinstance(item, c_ast.Goto) and item.name in label_pos:
                    target_i = label_pos[item.name]
                    if target_i <= i:
                        _raise_unsupported(item, "goto is only supported as a forward jump in the same block")
                    skipped = items[i + 1 : target_i]
                    if any(isinstance(s, c_ast.Decl) for s in skipped):
                        _raise_unsupported(item, "goto must not jump over declarations")
                    i = target_i
                    continue

                # Cross-block label: clear flag and use label's statement
                if isinstance(item, c_ast.Label) and item.name in cross_block_targets:
                    flag_name = cross_block_targets[item.name]
                    statements.append(Assign(target=flag_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(item)))
                    active_flags.discard(item.name)
                    item = item.stmt
                elif isinstance(item, c_ast.Label):
                    item = item.stmt  # non-cross-block label: strip

                # Declarations cannot be under a conditional
                if isinstance(item, c_ast.Decl):
                    if active_flags:
                        _raise_unsupported(item, "goto must not jump over declarations")
                    _lower_compound_decl_item(item, context, block_depth, statements)
                    i += 1
                    continue

                lowered = _lower_stmt(item, context=context)

                if active_flags:
                    # Wrap in if (all goto flags == 0) { lowered }
                    flag_names = sorted(cross_block_targets[f] for f in active_flags)
                    cond: Expr = Compare(op="==", left=Var(flag_names[0]), right=IntConst(0))
                    for fname in flag_names[1:]:
                        cond = BinOp("&&", cond, Compare(op="==", left=Var(fname), right=IntConst(0)))
                    then_block = lowered if isinstance(lowered, Block) else Block((lowered,))
                    statements.append(If(condition=cond, then_block=then_block, else_block=Block(()), coord=_coord_str(item)))
                else:
                    if not isinstance(item, c_ast.Compound) and isinstance(lowered, Block):
                        statements.extend(lowered.statements)
                    else:
                        statements.append(lowered)

                # After processing, check if this item can activate a goto flag
                for label_name in cross_block_targets:
                    if label_name not in active_flags and _block_contains_goto_to(item, label_name):
                        active_flags.add(label_name)

                i += 1
    finally:
        for label_name in cross_block_targets:
            context.goto_flags.pop(label_name, None)
        context.pop_scope()
    return Block(tuple(statements))


def _collect_assigned_names(node: c_ast.Node | None) -> set[str]:
    """Collect names of variables assigned anywhere inside *node* (AST walk)."""
    if node is None:
        return set()
    names: set[str] = set()
    if isinstance(node, c_ast.Assignment) and isinstance(node.lvalue, c_ast.ID):
        names.add(node.lvalue.name)
    if isinstance(node, c_ast.UnaryOp) and node.op in {"p++", "p--", "++", "--"}:
        if isinstance(node.expr, c_ast.ID):
            names.add(node.expr.name)
    for _child_name, child_node in node.children():
        names |= _collect_assigned_names(child_node)
    return names


def _invalidate_loop_const_values(body_node: c_ast.Node, context: _LoweringContext) -> None:
    """Remove tracked value entries for any variable assigned inside a loop body."""
    for name in _collect_assigned_names(body_node):
        context._tracked_values.pop(name, None)


def _block_contains_goto_to(node: c_ast.Node | None, label_name: str) -> bool:
    """Recursively check whether node or any descendant is a Goto targeting label_name."""
    if node is None:
        return False
    if isinstance(node, c_ast.Goto):
        return node.name == label_name
    if isinstance(node, c_ast.Compound):
        return any(_block_contains_goto_to(item, label_name) for item in (node.block_items or []))
    if isinstance(node, c_ast.If):
        return _block_contains_goto_to(node.iftrue, label_name) or _block_contains_goto_to(node.iffalse, label_name)
    if isinstance(node, c_ast.Label):
        return _block_contains_goto_to(node.stmt, label_name)
    if isinstance(node, (c_ast.While, c_ast.DoWhile)):
        return _block_contains_goto_to(node.stmt, label_name)
    if isinstance(node, c_ast.For):
        return _block_contains_goto_to(node.stmt, label_name)
    return False


def _block_contains_goto_other_than(node: c_ast.Node | None, allowed_label: str) -> bool:
    if node is None:
        return False
    if isinstance(node, c_ast.Goto):
        return node.name != allowed_label
    if isinstance(node, c_ast.Compound):
        return any(_block_contains_goto_other_than(item, allowed_label) for item in (node.block_items or []))
    if isinstance(node, c_ast.If):
        return _block_contains_goto_other_than(node.iftrue, allowed_label) or _block_contains_goto_other_than(
            node.iffalse, allowed_label
        )
    if isinstance(node, c_ast.Label):
        return True
    if isinstance(node, (c_ast.While, c_ast.DoWhile, c_ast.For)):
        return _block_contains_goto_other_than(node.stmt, allowed_label)
    return False


def _normalize_backward_goto_loops(items: list[c_ast.Node]) -> list[c_ast.Node]:
    normalized: list[c_ast.Node] = []
    index = 0
    while index < len(items):
        item = items[index]
        if not isinstance(item, c_ast.Label):
            normalized.append(item)
            index += 1
            continue

        loop_label = item.name
        top_level_gotos = [
            i for i in range(index + 1, len(items))
            if isinstance(items[i], c_ast.Goto) and items[i].name == loop_label
        ]
        nested_backward_refs = [
            i for i in range(index + 1, len(items))
            if not isinstance(items[i], c_ast.Goto) and _block_contains_goto_to(items[i], loop_label)
        ]
        if not top_level_gotos and not nested_backward_refs:
            normalized.append(item)
            index += 1
            continue
        if nested_backward_refs or len(top_level_gotos) != 1:
            offender = items[top_level_gotos[0]] if top_level_gotos else items[nested_backward_refs[0]]
            _raise_unsupported(offender, "backward goto is only supported as a single tail jump in the same block")

        tail_index = top_level_gotos[0]
        if tail_index + 1 >= len(items) or not isinstance(items[tail_index + 1], c_ast.Label):
            _raise_unsupported(items[tail_index], "backward goto loop exit label must immediately follow the tail goto")
        exit_label = items[tail_index + 1]
        assert isinstance(exit_label, c_ast.Label)

        if any(_block_contains_goto_to(other, loop_label) or _block_contains_goto_to(other, exit_label.name) for other in items[:index]):
            _raise_unsupported(item, "backward goto loops must not be targeted from outside the loop shape")
        if any(_block_contains_goto_to(other, loop_label) or _block_contains_goto_to(other, exit_label.name) for other in items[tail_index + 2 :]):
            _raise_unsupported(exit_label, "backward goto loops must not be targeted from outside the loop shape")

        body_items = [item.stmt] + items[index + 1 : tail_index]
        if any(isinstance(body_item, c_ast.Decl) for body_item in body_items):
            _raise_unsupported(items[tail_index], "backward goto loops must not cross declarations")
        if any(_block_contains_goto_other_than(body_item, exit_label.name) for body_item in body_items):
            _raise_unsupported(items[tail_index], "backward goto loops support only a single same-block forward exit label")
        if not any(_block_contains_goto_to(body_item, exit_label.name) for body_item in body_items):
            _raise_unsupported(items[tail_index], "backward goto loops require a same-block forward exit goto")

        normalized.append(
            c_ast.While(
                cond=c_ast.Constant(type="int", value="1"),
                stmt=c_ast.Compound(block_items=body_items),
                coord=getattr(item, "coord", None),
            )
        )
        normalized.append(exit_label)
        index = tail_index + 2
    return normalized


def _normalize_compound_items(
    items: list[c_ast.Node],
    outer_goto_labels: frozenset[str] = frozenset(),
) -> list[c_ast.Node]:
    label_positions: dict[str, int] = {}
    for index, item in enumerate(items):
        if isinstance(item, c_ast.Label):
            if item.name in label_positions:
                _raise_validation(item, f"duplicate label in the same block: {item.name}")
            label_positions[item.name] = index

    normalized: list[c_ast.Node] = []
    index = 0
    while index < len(items):
        item = items[index]
        if isinstance(item, c_ast.Goto):
            target_index = label_positions.get(item.name)
            if target_index is not None:
                if target_index <= index:
                    _raise_unsupported(item, "goto is only supported as a forward jump in the same block")
                skipped_items = items[index + 1 : target_index]
                if any(isinstance(skipped, c_ast.Decl) for skipped in skipped_items):
                    _raise_unsupported(item, "goto must not jump over declarations")
                index = target_index
                continue
            if item.name in outer_goto_labels:
                # Cross-block goto to an outer label — pass through for _lower_stmt to handle
                normalized.append(item)
                index += 1
                continue
            _raise_validation(item, f"goto target label does not exist in the same block: {item.name}")
        if isinstance(item, c_ast.Label):
            normalized.append(item.stmt)
        else:
            normalized.append(item)
        index += 1
    return normalized


def _lower_stmt(node: c_ast.Node, *, context: _LoweringContext):
    if isinstance(node, c_ast.Compound):
        return _lower_compound(node, context=context, block_depth=1)
    if isinstance(node, c_ast.Assignment):
        if isinstance(node.lvalue, c_ast.ID) and context.is_pointer(node.lvalue.name):
            return _lower_pointer_assignment(node, context)
        return _lower_assignment(node, context)
    if isinstance(node, c_ast.For):
        return _lower_for(node, context)
    if isinstance(node, c_ast.DoWhile):
        return _lower_do_while(node, context)
    if isinstance(node, c_ast.UnaryOp) and node.op in {"p++", "p--", "++", "--"}:
        return _lower_update_unary(node, context, context_label="statement")
    if isinstance(node, c_ast.FuncCall):
        return _lower_func_call_stmt(node, context)
    if isinstance(node, c_ast.Goto):
        if node.name in context.goto_flags:
            flag_name = context.goto_flags[node.name]
            return Assign(target=flag_name, value=IntConst(1), mode=AssignMode.SET, coord=_coord_str(node))
        _raise_validation(node, f"goto target label does not exist in the same block: {node.name}")
    if isinstance(node, c_ast.Return):
        _raise_unsupported(node, "return statements are not supported")
    if isinstance(node, c_ast.DeclList):
        _raise_unsupported(node, "declaration lists are only supported inside blocks")
    if isinstance(node, c_ast.If):
        invalidate_names = _collect_assigned_names(node.iftrue) | _collect_assigned_names(node.iffalse)
        lowered_condition = _lower_condition_with_short_circuit(node.cond, context)
        then_block = _ensure_block(node.iftrue, context=context)
        else_block = (
            _ensure_block(node.iffalse, context=context)
            if node.iffalse is not None
            else Block(())
        )
        for name in invalidate_names:
            context._tracked_values.pop(name, None)
        branch = If(
            condition=lowered_condition.expr,
            then_block=then_block,
            else_block=else_block,
            coord=_coord_str(node),
        )
        if not lowered_condition.setup_statements:
            return branch
        return Block(lowered_condition.setup_statements + (branch,))
    if isinstance(node, c_ast.While):
        _invalidate_loop_const_values(node.stmt, context)
        if _contains_direct_loop_exit(node.stmt, frozenset(context.goto_flags)):
            return _lower_while_with_loop_exit(node, context)
        body = _ensure_block(node.stmt, context=context)
        lowered_condition = _lower_condition_with_short_circuit(node.cond, context)
        loop = While(
            condition=lowered_condition.expr,
            body=Block(body.statements + lowered_condition.setup_statements),
            coord=_coord_str(node),
        )
        if not lowered_condition.setup_statements:
            return While(condition=lowered_condition.expr, body=body, coord=_coord_str(node))
        return Block(lowered_condition.setup_statements + (loop,))
    if isinstance(node, c_ast.EmptyStatement):
        return Block(())
    if isinstance(node, c_ast.Switch):
        return _lower_switch(node, context)
    _raise_unsupported(node, f"unsupported statement node: {type(node).__name__}")


def _lower_assignment(node: c_ast.Assignment, context: _LoweringContext):
    if isinstance(node.lvalue, c_ast.ArrayRef):
        info = _classify_array_ref(node.lvalue, context)
        if info.kind == "vla":
            return _lower_vla_assignment(node, context)
        if info.kind == "dynamic":
            return _lower_dynamic_array_assignment(node, context)
    if (
        isinstance(node.lvalue, c_ast.UnaryOp)
        and node.lvalue.op == "*"
        and isinstance(node.lvalue.expr, c_ast.ID)
        and context.is_dynamic_pointer(node.lvalue.expr.name)
    ):
        return _lower_dynamic_deref_write(node, context)
    lowered_assignment = _lower_assignment_effect(node, context, allow_rhs_suffix=True)
    statements = lowered_assignment.prefix_statements + lowered_assignment.suffix_statements
    if node.op == "=" and isinstance(node.lvalue, c_ast.ID):
        if isinstance(node.rvalue, c_ast.Constant) and node.rvalue.type == "int":
            context._tracked_values[node.lvalue.name] = int(node.rvalue.value, 0)
        else:
            context._tracked_values.pop(node.lvalue.name, None)
    if len(statements) == 1:
        return statements[0]
    return Block(statements)


def _lower_for(node: c_ast.For, context: _LoweringContext) -> Block:
    context.push_scope()
    try:
        _invalidate_loop_const_values(node.stmt, context)
        if node.next is not None:
            _invalidate_loop_const_values(node.next, context)
        init_stmts = _lower_for_component(node.init, context, position="for-init")
        next_stmts = _lower_for_component(node.next, context, position="for-next")
        if _contains_direct_loop_exit(node.stmt, frozenset(context.goto_flags)):
            return _lower_for_with_loop_exit(node, context, init_stmts, next_stmts)
        lowered_condition = _lower_condition_with_short_circuit(node.cond, context) if node.cond is not None else _raise_and_return(
            node, "for conditions must not be omitted"
        )
        body = _ensure_block(node.stmt, context=context)
        loop_body = Block(body.statements + tuple(next_stmts) + lowered_condition.setup_statements)
        statements = init_stmts + list(lowered_condition.setup_statements)
        statements.append(While(condition=lowered_condition.expr, body=loop_body))
        return Block(tuple(statements))
    finally:
        context.pop_scope()


def _lower_for_with_loop_exit(
    node: c_ast.For,
    context: _LoweringContext,
    init_stmts: list,
    next_stmts: list,
) -> Block:
    lowered_condition = _lower_condition_with_short_circuit(node.cond, context) if node.cond is not None else _raise_and_return(
        node, "for conditions must not be omitted"
    )
    condition_name = context.allocate_temp("__rcc_loop_cond", node)
    active_name = context.allocate_temp("__rcc_loop_active", node)
    break_name = context.allocate_temp("__rcc_loop_break", node)
    init_condition = Assign(target=condition_name, value=lowered_condition.expr, mode=AssignMode.SET, coord=_coord_str(node.cond))
    loop_body_statements = (
        Assign(target=active_name, value=IntConst(1), mode=AssignMode.SET, coord=_coord_str(node)),
    ) + _lower_loop_control_statements(node.stmt, context, active_name=active_name, break_name=break_name) + (
        If(
            condition=Compare(op="!=", left=Var(break_name), right=IntConst(0)),
            then_block=Block(
                (
                    Assign(target=condition_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(node)),
                    Assign(target=break_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(node)),
                )
            ),
            else_block=Block(tuple(next_stmts) + lowered_condition.setup_statements + (init_condition,)),
            coord=_coord_str(node),
        ),
    )
    return Block(
        tuple(init_stmts)
        + lowered_condition.setup_statements
        + (
            Assign(target=break_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(node)),
            init_condition,
            While(
                condition=Compare(op="!=", left=Var(condition_name), right=IntConst(0)),
                body=Block(loop_body_statements),
                coord=_coord_str(node),
            ),
        )
    )


def _lower_do_while(node: c_ast.DoWhile, context: _LoweringContext) -> Block:
    _invalidate_loop_const_values(node.stmt, context)
    if _contains_direct_loop_exit(node.stmt, frozenset(context.goto_flags)):
        return _lower_do_while_with_loop_exit(node, context)
    body = _ensure_block(node.stmt, context=context)
    lowered_condition = _lower_condition_with_short_circuit(node.cond, context)
    # Normalize do-while into one mandatory body execution plus a regular while.
    if not lowered_condition.setup_statements:
        return Block((body, While(condition=lowered_condition.expr, body=body, coord=_coord_str(node))))
    return Block(
        (body,)
        + lowered_condition.setup_statements
        + (
            While(
                condition=lowered_condition.expr,
                body=Block(body.statements + lowered_condition.setup_statements),
                coord=_coord_str(node),
            ),
        )
    )


def _lower_do_while_with_loop_exit(node: c_ast.DoWhile, context: _LoweringContext) -> Block:
    lowered_condition = _lower_condition_with_short_circuit(node.cond, context)
    condition_name = context.allocate_temp("__rcc_loop_cond", node)
    active_name = context.allocate_temp("__rcc_loop_active", node)
    break_name = context.allocate_temp("__rcc_loop_break", node)
    init_condition = Assign(target=condition_name, value=lowered_condition.expr, mode=AssignMode.SET, coord=_coord_str(node.cond))
    iteration_block = Block(
        (
            Assign(target=active_name, value=IntConst(1), mode=AssignMode.SET, coord=_coord_str(node)),
        )
        + _lower_loop_control_statements(node.stmt, context, active_name=active_name, break_name=break_name)
        + (
            If(
                condition=Compare(op="!=", left=Var(break_name), right=IntConst(0)),
                then_block=Block(
                    (
                        Assign(target=condition_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(node)),
                        Assign(target=break_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(node)),
                    )
                ),
                else_block=Block(lowered_condition.setup_statements + (init_condition,)),
                coord=_coord_str(node),
            ),
        )
    )
    return Block(
        (
            Assign(target=break_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(node)),
            iteration_block,
            While(
                condition=Compare(op="!=", left=Var(condition_name), right=IntConst(0)),
                body=iteration_block,
                coord=_coord_str(node),
            ),
        )
    )


def _lower_for_component(node: c_ast.Node | None, context: _LoweringContext, *, position: str) -> list:
    if node is None:
        return []
    if isinstance(node, c_ast.Assignment):
        return _expand_stmt(_lower_assignment(node, context))
    if isinstance(node, c_ast.UnaryOp) and node.op in {"p++", "p--", "++", "--"}:
        return [_lower_update_unary(node, context, context_label=position)]
    if isinstance(node, c_ast.DeclList):
        return _lower_for_decl_list(node, context)
    if isinstance(node, c_ast.Decl):
        return _lower_for_decl_list(c_ast.DeclList([node]), context)
    if isinstance(node, c_ast.ExprList):
        return _lower_for_expr_list(node, context, position=position)
    _raise_unsupported(node, f"unsupported {position} node: {type(node).__name__}")


def _lower_for_decl_list(node: c_ast.DeclList, context: _LoweringContext) -> list:
    statements: list = []
    for decl in node.decls:
        if _is_struct_pointer_decl(decl):
            context.declare_pointer(decl.name, decl)
            if decl.init is not None:
                context.assign_pointer(decl.name, _resolve_address_of_target(decl.init, context), decl)
            continue
        if _is_supported_pointer_decl(decl):
            context.declare_pointer(decl.name, decl)
            if decl.init is not None:
                context.assign_pointer(decl.name, _resolve_address_of_target(decl.init, context), decl)
            continue
        if _is_struct_var_decl(decl):
            if decl.init is None:
                _declare_struct_var(decl, context, VariableRole.BLOCK_LOCAL)
            else:
                statements.extend(_lower_struct_decl_with_initializer(decl, context, VariableRole.BLOCK_LOCAL))
            continue
        if _is_struct_array_decl(decl):
            _declare_struct_array(decl, context, VariableRole.BLOCK_LOCAL)
            continue
        _validate_vla_decl_shape(decl)
        if _is_supported_vla_decl(decl):
            statements.extend(_lower_vla_decl_item(decl, context))
            continue
        if _is_supported_scalar_array_decl(decl):
            if decl.init is None:
                _declare_array(decl, context, VariableRole.BLOCK_LOCAL)
            else:
                statements.extend(_lower_array_decl_with_initializer(decl, context, VariableRole.BLOCK_LOCAL))
            continue
        scalar_type = _validate_scalar_decl(decl, context._type_aliases)
        internal_name = context.declare(decl.name, VariableRole.BLOCK_LOCAL, decl, scalar_type=scalar_type)
        if decl.init is not None:
            init_expr = _lower_expr_with_effects(decl.init, context)
            if init_expr.effect_target == internal_name:
                _raise_unsupported(decl.init, "initializer must not update the variable being declared")
            statements.extend(init_expr.prefix_statements)
            statements.append(
                Assign(
                    target=internal_name,
                    value=init_expr.expr,
                    mode=AssignMode.SET,
                    coord=_coord_str(decl),
                )
            )
            statements.extend(init_expr.suffix_statements)
    return statements


def _lower_for_expr_list(node: c_ast.ExprList, context: _LoweringContext, *, position: str) -> list:
    statements: list = []
    for expr in node.exprs:
        if isinstance(expr, c_ast.Assignment):
            statements.extend(_expand_stmt(_lower_assignment(expr, context)))
            continue
        if isinstance(expr, c_ast.UnaryOp) and expr.op in {"p++", "p--", "++", "--"}:
            statements.append(_lower_update_unary(expr, context, context_label=position))
            continue
        _raise_unsupported(
            expr,
            f"{position} comma expressions only support assignments and increment/decrement statements",
        )
    return statements


def _lower_update_unary(node: c_ast.UnaryOp, context: _LoweringContext, *, context_label: str) -> Assign:
    target_name = _resolve_lvalue_name(node.expr, context)
    if target_name is None:
        _raise_unsupported(node, f"{context_label} increment/decrement target must be a simple variable")
    if node.op in {"p++", "++"}:
        return Assign(
            target=target_name,
            value=IntConst(1),
            mode=AssignMode.UPDATE_ADD,
            coord=_coord_str(node),
        )
    if node.op in {"p--", "--"}:
        return Assign(
            target=target_name,
            value=IntConst(1),
            mode=AssignMode.UPDATE_SUB,
            coord=_coord_str(node),
        )
    _raise_unsupported(node, f"unsupported unary update operator {node.op!r}")


def _lower_pointer_subtraction(node: c_ast.BinaryOp, context: _LoweringContext) -> Expr:
    """Compute p - q as an integer when both point into the same array."""
    left_target = context.resolve_pointer(node.left.name, node)
    right_target = context.resolve_pointer(node.right.name, node)
    for scope in reversed(context.array_scopes):
        for _array_name, names in scope.items():
            if left_target in names and right_target in names:
                diff = names.index(left_target) - names.index(right_target)
                return IntConst(diff)
    _raise_unsupported(node, "pointer subtraction is only supported for pointers to elements of the same array")


def _lower_pointer_assignment(node: c_ast.Assignment, context: _LoweringContext) -> Block:
    if node.op in ("+=", "-="):
        synth = c_ast.Assignment(
            op="=", lvalue=node.lvalue,
            rvalue=c_ast.BinaryOp(op=node.op[0], left=c_ast.ID(node.lvalue.name), right=node.rvalue))
        return _lower_pointer_assignment(synth, context)
    if node.op != "=":
        _raise_unsupported(node, "pointer assignments only support '='")
    assert isinstance(node.lvalue, c_ast.ID)
    ptr_name = node.lvalue.name
    # p = p + k / p = p - k (pointer arithmetic)
    if isinstance(node.rvalue, c_ast.BinaryOp) and node.rvalue.op in {"+", "-"}:
        if not isinstance(node.rvalue.left, c_ast.ID):
            _raise_unsupported(node, "pointer arithmetic assignments must read from a named pointer")
        if isinstance(node.rvalue.right, c_ast.Constant) and node.rvalue.right.type == "int":
            offset = int(node.rvalue.right.value, 0)
        elif isinstance(node.rvalue.right, c_ast.ID) and node.rvalue.right.name in (context._const_values | context._tracked_values):
            offset = (context._const_values | context._tracked_values)[node.rvalue.right.name]
        else:
            _raise_unsupported(node, "pointer arithmetic assignments require an integer constant offset")
        if node.rvalue.op == "-":
            offset = -offset
        # Dynamic pointer: p = p + k → idx_var += k
        if context.is_dynamic_pointer(node.rvalue.left.name):
            dyn = context.resolve_dynamic_pointer(node.rvalue.left.name, node)
            context.assign_dynamic_pointer(ptr_name, DynamicPointerTarget(dyn.elements, dyn.index_var), node)
            mode = AssignMode.UPDATE_ADD if offset >= 0 else AssignMode.UPDATE_SUB
            return Block((
                Assign(
                    target=dyn.index_var,
                    value=IntConst(abs(offset)),
                    mode=mode,
                    coord=_coord_str(node),
                ),
            ))
        target_name = context.resolve_pointer_offset(node.rvalue.left.name, offset, node)
    elif isinstance(node.rvalue, c_ast.ID) and context.is_pointer(node.rvalue.name):
        target_name = context.resolve_pointer(node.rvalue.name, node)
    elif isinstance(node.rvalue, c_ast.UnaryOp) and node.rvalue.op == "*":
        slot_name = _resolve_pointer_slot(node.rvalue, context)
        if slot_name is None:
            _raise_unsupported(node.rvalue, "pointer assignments only support reading through a named pointer-to-pointer")
        target_name = context.resolve_pointer(slot_name, node.rvalue)
    else:
        # Check for dynamic &a[i] pattern
        dyn_result = _try_resolve_dynamic_address_of(node.rvalue, context)
        if dyn_result is not None:
            array_names, index_expr = dyn_result
            idx_var = context.allocate_temp(f"__rcc_ptr_{ptr_name}_idx", node)
            context.assign_dynamic_pointer(
                ptr_name,
                DynamicPointerTarget(array_names, idx_var),
                node,
            )
            return Block((
                Assign(
                    target=idx_var,
                    value=index_expr,
                    mode=AssignMode.SET,
                    coord=_coord_str(node),
                ),
            ))
        target_name = _resolve_address_of_target(node.rvalue, context)
    context.assign_pointer(ptr_name, target_name, node)
    return Block(())


def _ensure_block(node: c_ast.Node, *, context: _LoweringContext) -> Block:
    stmt = _lower_stmt(node, context=context)
    if isinstance(stmt, Block):
        return stmt
    return Block((stmt,))


def _lower_func_call_stmt(node: c_ast.FuncCall, context: _LoweringContext) -> Block:
    if not isinstance(node.name, c_ast.ID):
        _raise_unsupported(node, "function calls must target a named function")
    if node.name.name == "print_int":
        return _lower_print_int_stmt(node, context)
    if node.name.name == "putchar":
        return _lower_putchar_stmt(node, context)
    if node.name.name == "puts":
        return _lower_puts_stmt(node)
    callee = context.functions.get(node.name.name)
    if callee is None:
        _raise_validation(node, f"call to undeclared function: {node.name.name}")
    if node.name.name in context.call_stack:
        _raise_unsupported(node, "recursive function calls are not supported")
    if not isinstance(callee.decl.type, c_ast.FuncDecl):
        raise ValidationError("function declaration is malformed")
    params = _function_params(callee.decl)
    args = node.args.exprs if node.args is not None else []
    if len(params) != len(args):
        _raise_validation(node, f"call argument count mismatch for {node.name.name}")
    if not isinstance(callee.body, c_ast.Compound):
        raise ValidationError("function body must be a compound statement")
    items = callee.body.block_items or []

    context.push_scope()
    context.call_stack.append(node.name.name)
    try:
        statements: tuple = ()
        lowered_args = [_lower_expr_with_effects(arg, context) for arg in args]
        for param, lowered_arg in zip(params, lowered_args, strict=False):
            assert isinstance(param, c_ast.Decl)
            internal_name = context.declare(param.name, VariableRole.TEMP_EXPR, param, scalar_type=_decl_scalar_type(param))
            statements += lowered_arg.prefix_statements
            statements += (Assign(target=internal_name, value=lowered_arg.expr, mode=AssignMode.SET, coord=_coord_str(param)),)
            statements += lowered_arg.suffix_statements
        active_name = context.allocate_temp("__rcc_call_active", node)
        statements += (Assign(target=active_name, value=IntConst(1), mode=AssignMode.SET, coord=_coord_str(node)),)
        statements += _lower_helper_body_items(
            items,
            context,
            result_name=None,
            active_name=active_name,
            return_type=_function_return_type_name(callee.decl),
            decl_role=VariableRole.TEMP_EXPR,
        )
        return Block(statements)
    finally:
        context.call_stack.pop()
        context.pop_scope()


def _lower_print_int_stmt(node: c_ast.FuncCall, context: _LoweringContext) -> Block:
    args = node.args.exprs if node.args is not None else []
    if len(args) != 1:
        _raise_validation(node, "print_int expects exactly one argument")
    lowered_arg = _lower_expr_with_effects(args[0], context)
    return Block(lowered_arg.prefix_statements + (PrintInt(value=lowered_arg.expr, coord=_coord_str(node)),) + lowered_arg.suffix_statements)


def _lower_putchar_stmt(node: c_ast.FuncCall, context: _LoweringContext) -> Block:
    args = node.args.exprs if node.args is not None else []
    if len(args) != 1:
        _raise_validation(node, "putchar expects exactly one argument")
    lowered_arg = _lower_expr_with_effects(args[0], context)
    return Block(lowered_arg.prefix_statements + (PutChar(value=lowered_arg.expr, coord=_coord_str(node)),) + lowered_arg.suffix_statements)


def _lower_puts_stmt(node: c_ast.FuncCall) -> Block:
    args = node.args.exprs if node.args is not None else []
    if len(args) != 1:
        _raise_validation(node, "puts expects exactly one argument")
    arg = args[0]
    if not isinstance(arg, c_ast.Constant) or arg.type != "string":
        _raise_unsupported(node, 'puts is only supported with a string literal argument')
    return Block((PutsString(value=arg.value, coord=_coord_str(node)),))


def _lower_entry_body_items(
    items: list[c_ast.Node],
    context: _LoweringContext,
    *,
    params: tuple[c_ast.Decl, ...],
    return_type: str | None,
    coord: str | None,
) -> Block:
    context.push_scope()
    try:
        for param in params:
            context.declare(param.name, VariableRole.LOCAL, param, scalar_type=_decl_scalar_type(param))
        statements: tuple = ()
        active_name = context.allocate_temp("__rcc_entry_active", None)
        statements += (Assign(target=active_name, value=IntConst(1), mode=AssignMode.SET, coord=coord),)
        result_name: str | None = None
        if return_type in _RETURN_TYPE_TO_SCALAR:
            result_name = context.allocate_temp(
                "__rcc_entry_result",
                None,
                scalar_type=_RETURN_TYPE_TO_SCALAR[return_type],
            )
        statements += _lower_helper_body_items(
            items,
            context,
            result_name=result_name,
            active_name=active_name,
            return_type=return_type,
            decl_role=VariableRole.LOCAL,
        )
        return Block(statements)
    finally:
        context.pop_scope()


def _lower_func_call_expr(node: c_ast.FuncCall, context: _LoweringContext) -> _LoweredExpr:
    if not isinstance(node.name, c_ast.ID):
        _raise_unsupported(node, "function calls must target a named function")
    callee = context.functions.get(node.name.name)
    if callee is None:
        _raise_validation(node, f"call to undeclared function: {node.name.name}")
    if node.name.name in context.call_stack:
        _raise_unsupported(node, "recursive function calls are not supported")
    if not isinstance(callee.decl.type, c_ast.FuncDecl):
        raise ValidationError("function declaration is malformed")
    return_type = _function_return_type_name(callee.decl)
    if return_type is None or return_type not in _RETURN_TYPE_TO_SCALAR:
        _raise_unsupported(node, "expression calls require a scalar-returning function")
    params = _function_params(callee.decl)
    args = node.args.exprs if node.args is not None else []
    if len(params) != len(args):
        _raise_validation(node, f"call argument count mismatch for {node.name.name}")
    if not isinstance(callee.body, c_ast.Compound):
        raise ValidationError("function body must be a compound statement")
    items = callee.body.block_items or []
    if not items:
        _raise_unsupported(node, "expression calls require a non-empty function body")
    if _contains_recursive_self_call_items(items, node.name.name):
        if not _is_supported_tail_recursive_items(items, node.name.name):
            if not _is_supported_direct_recursive_items(items, node.name.name):
                _raise_unsupported(
                    node,
                    "recursive function calls are only supported as direct tail returns or direct self-recursive returns",
                )
            return _lower_direct_recursive_func_call_expr(node, context, callee, items)
        return _lower_tail_recursive_func_call_expr(node, context, callee, items)
    mutual_pair = _find_supported_mutual_tail_pair(callee, context)
    if mutual_pair is not None:
        partner, partner_items = mutual_pair
        return _lower_mutual_tail_recursive_func_call_expr(node, context, callee, items, partner, partner_items)

    context.push_scope()
    context.call_stack.append(node.name.name)
    try:
        prefix_statements: tuple = ()
        lowered_args = [_lower_expr_with_effects(arg, context) for arg in args]
        for param, lowered_arg in zip(params, lowered_args, strict=False):
            assert isinstance(param, c_ast.Decl)
            internal_name = context.declare(param.name, VariableRole.TEMP_EXPR, param, scalar_type=_decl_scalar_type(param))
            prefix_statements += lowered_arg.prefix_statements
            prefix_statements += (
                Assign(target=internal_name, value=lowered_arg.expr, mode=AssignMode.SET, coord=_coord_str(param)),
            )
            prefix_statements += lowered_arg.suffix_statements
        result_name = context.allocate_temp(
            "__rcc_call_result",
            node,
            scalar_type=_RETURN_TYPE_TO_SCALAR[return_type],
        )
        active_name = context.allocate_temp("__rcc_call_active", node)
        lowered_body = _lower_helper_body_items(
            items,
            context,
            result_name=result_name,
            active_name=active_name,
            return_type="int",
            decl_role=VariableRole.TEMP_EXPR,
        )
        return _LoweredExpr(
            prefix_statements=prefix_statements
            + (
                Assign(target=active_name, value=IntConst(1), mode=AssignMode.SET, coord=_coord_str(node)),
            )
            + lowered_body,
            expr=Var(result_name),
        )
    finally:
        context.call_stack.pop()
        context.pop_scope()


def _lower_tail_recursive_func_call_expr(
    node: c_ast.FuncCall,
    context: _LoweringContext,
    callee: c_ast.FuncDef,
    items: list[c_ast.Node],
) -> _LoweredExpr:
    assert isinstance(node.name, c_ast.ID)
    assert isinstance(callee.decl.type, c_ast.FuncDecl)
    return_type = _function_return_type_name(callee.decl)
    assert return_type in _RETURN_TYPE_TO_SCALAR
    params = _function_params(callee.decl)
    args = node.args.exprs if node.args is not None else []

    context.push_scope()
    context.call_stack.append(node.name.name)
    try:
        prefix_statements: tuple = ()
        param_names: dict[str, str] = {}
        lowered_args = [_lower_expr_with_effects(arg, context) for arg in args]
        for param, lowered_arg in zip(params, lowered_args, strict=False):
            assert isinstance(param, c_ast.Decl)
            internal_name = context.declare(param.name, VariableRole.TEMP_EXPR, param, scalar_type=_decl_scalar_type(param))
            param_names[param.name] = internal_name
            prefix_statements += lowered_arg.prefix_statements
            prefix_statements += (
                Assign(target=internal_name, value=lowered_arg.expr, mode=AssignMode.SET, coord=_coord_str(param)),
            )
            prefix_statements += lowered_arg.suffix_statements
        result_name = context.allocate_temp(
            "__rcc_call_result",
            node,
            scalar_type=_RETURN_TYPE_TO_SCALAR[return_type],
        )
        active_name = context.allocate_temp("__rcc_call_active", node)
        recur_name = context.allocate_temp("__rcc_call_recur", node)
        loop_body = _lower_tail_recursive_helper_body_items(
            items,
            context,
            function_name=node.name.name,
            param_names=param_names,
            result_name=result_name,
            active_name=active_name,
            recur_name=recur_name,
            return_type=return_type,
            decl_role=VariableRole.TEMP_EXPR,
        )
        return _LoweredExpr(
            prefix_statements=prefix_statements
            + (
                Assign(target=recur_name, value=IntConst(1), mode=AssignMode.SET, coord=_coord_str(node)),
                While(
                    condition=Compare(op="!=", left=Var(recur_name), right=IntConst(0)),
                    body=Block(
                        (
                            Assign(target=recur_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(node)),
                            Assign(target=active_name, value=IntConst(1), mode=AssignMode.SET, coord=_coord_str(node)),
                        )
                        + loop_body
                    ),
                    coord=_coord_str(node),
                ),
            ),
            expr=Var(result_name),
        )
    finally:
        context.call_stack.pop()
        context.pop_scope()


def _lower_direct_recursive_func_call_expr(
    node: c_ast.FuncCall,
    context: _LoweringContext,
    callee: c_ast.FuncDef,
    items: list[c_ast.Node],
) -> _LoweredExpr:
    assert isinstance(node.name, c_ast.ID)
    assert isinstance(callee.decl.type, c_ast.FuncDecl)
    return_type = _function_return_type_name(callee.decl)
    if return_type is None or return_type not in _RETURN_TYPE_TO_SCALAR:
        _raise_unsupported(node, "direct self-recursive returns are only supported for scalar-returning functions")
    result_scalar_type = _RETURN_TYPE_TO_SCALAR[return_type]
    params = _function_params(callee.decl)
    args = node.args.exprs if node.args is not None else []
    if len(params) != len(args) or not params:
        _raise_unsupported(node, "direct self-recursive returns require at least one argument and matching arity")

    context.push_scope()
    context.call_stack.append(node.name.name)
    try:
        prefix_statements: tuple = ()
        param_names: dict[str, str] = {}
        lowered_args = [_lower_expr_with_effects(arg, context) for arg in args]
        for param, lowered_arg in zip(params, lowered_args, strict=False):
            assert isinstance(param, c_ast.Decl)
            internal_name = context.declare(param.name, VariableRole.TEMP_EXPR, param, scalar_type=_decl_scalar_type(param))
            param_names[param.name] = internal_name
            prefix_statements += lowered_arg.prefix_statements
            prefix_statements += (
                Assign(target=internal_name, value=lowered_arg.expr, mode=AssignMode.SET, coord=_coord_str(param)),
            )
            prefix_statements += lowered_arg.suffix_statements
        result_name = context.allocate_temp("__rcc_call_result", node, scalar_type=result_scalar_type)
        active_name = context.allocate_temp("__rcc_call_active", node)
        recur_name = context.allocate_temp("__rcc_call_recur", node)
        acc_name = context.allocate_temp("__rcc_call_acc", node, scalar_type=result_scalar_type)
        loop_body = _lower_direct_recursive_helper_body_items(
            items,
            context,
            function_name=node.name.name,
            param_names=param_names,
            result_name=result_name,
            active_name=active_name,
            recur_name=recur_name,
            acc_name=acc_name,
            decl_role=VariableRole.TEMP_EXPR,
        )
        acc_zero: Expr = FloatConst(0.0) if return_type == "float" else IntConst(0)
        return _LoweredExpr(
            prefix_statements=prefix_statements
            + (
                Assign(target=acc_name, value=acc_zero, mode=AssignMode.SET, coord=_coord_str(node)),
                Assign(target=recur_name, value=IntConst(1), mode=AssignMode.SET, coord=_coord_str(node)),
                While(
                    condition=Compare(op="!=", left=Var(recur_name), right=IntConst(0)),
                    body=Block(
                        (
                            Assign(target=recur_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(node)),
                            Assign(target=active_name, value=IntConst(1), mode=AssignMode.SET, coord=_coord_str(node)),
                        )
                        + loop_body
                    ),
                    coord=_coord_str(node),
                ),
            ),
            expr=Var(result_name),
        )
    finally:
        context.call_stack.pop()
        context.pop_scope()


def _lower_mutual_tail_recursive_func_call_expr(
    node: c_ast.FuncCall,
    context: _LoweringContext,
    callee: c_ast.FuncDef,
    items: list[c_ast.Node],
    partner: c_ast.FuncDef,
    partner_items: list[c_ast.Node],
) -> _LoweredExpr:
    assert isinstance(node.name, c_ast.ID)
    assert isinstance(callee.decl.type, c_ast.FuncDecl)
    assert isinstance(partner.decl.type, c_ast.FuncDecl)
    callee_name = node.name.name
    partner_name = partner.decl.name
    assert partner_name is not None
    params = _function_params(callee.decl)
    partner_params = _function_params(partner.decl)
    args = node.args.exprs if node.args is not None else []

    context.push_scope()
    context.call_stack.extend((callee_name, partner_name))
    try:
        prefix_statements: tuple = ()
        callee_param_names: dict[str, str] = {}
        partner_param_names: dict[str, str] = {}
        lowered_args = [_lower_expr_with_effects(arg, context) for arg in args]
        for param, lowered_arg in zip(params, lowered_args, strict=False):
            assert isinstance(param, c_ast.Decl) and param.name is not None
            internal_name = context.allocate_temp(f"__rcc_call_{callee_name}_{param.name}", param, scalar_type=ScalarType.INT)
            callee_param_names[param.name] = internal_name
            prefix_statements += lowered_arg.prefix_statements
            prefix_statements += (
                Assign(target=internal_name, value=lowered_arg.expr, mode=AssignMode.SET, coord=_coord_str(param)),
            )
            prefix_statements += lowered_arg.suffix_statements
        for param in partner_params:
            assert isinstance(param, c_ast.Decl) and param.name is not None
            internal_name = context.allocate_temp(f"__rcc_call_{partner_name}_{param.name}", param, scalar_type=ScalarType.INT)
            partner_param_names[param.name] = internal_name
        result_name = context.allocate_temp("__rcc_call_result", node, scalar_type=ScalarType.INT)
        active_name = context.allocate_temp("__rcc_call_active", node)
        recur_name = context.allocate_temp("__rcc_call_recur", node)
        selector_name = context.allocate_temp("__rcc_call_func", node)
        callee_body = _lower_bound_mutual_tail_recursive_helper_body_items(
            items,
            context,
            function_name=callee_name,
            param_names=callee_param_names,
            result_name=result_name,
            active_name=active_name,
            recur_name=recur_name,
            selector_name=selector_name,
            partner_name=partner_name,
            partner_param_names=partner_param_names,
            partner_selector=1,
            decl_role=VariableRole.TEMP_EXPR,
        )
        partner_body = _lower_bound_mutual_tail_recursive_helper_body_items(
            partner_items,
            context,
            function_name=partner_name,
            param_names=partner_param_names,
            result_name=result_name,
            active_name=active_name,
            recur_name=recur_name,
            selector_name=selector_name,
            partner_name=callee_name,
            partner_param_names=callee_param_names,
            partner_selector=0,
            decl_role=VariableRole.TEMP_EXPR,
        )
        return _LoweredExpr(
            prefix_statements=prefix_statements
            + (
                Assign(target=selector_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(node)),
                Assign(target=recur_name, value=IntConst(1), mode=AssignMode.SET, coord=_coord_str(node)),
                While(
                    condition=Compare(op="!=", left=Var(recur_name), right=IntConst(0)),
                    body=Block(
                        (
                            Assign(target=recur_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(node)),
                            Assign(target=active_name, value=IntConst(1), mode=AssignMode.SET, coord=_coord_str(node)),
                            If(
                                condition=Compare(op="==", left=Var(selector_name), right=IntConst(0)),
                                then_block=Block(callee_body),
                                else_block=Block(partner_body),
                                coord=_coord_str(node),
                            ),
                        )
                    ),
                    coord=_coord_str(node),
                ),
            ),
            expr=Var(result_name),
        )
    finally:
        context.call_stack.pop()
        context.call_stack.pop()
        context.pop_scope()


def _lower_bound_mutual_tail_recursive_helper_body_items(
    items: list[c_ast.Node],
    context: _LoweringContext,
    *,
    function_name: str,
    param_names: dict[str, str],
    result_name: str,
    active_name: str,
    recur_name: str,
    selector_name: str,
    partner_name: str,
    partner_param_names: dict[str, str],
    partner_selector: int,
    decl_role: VariableRole,
) -> tuple:
    context.push_scope()
    context.scopes[-1].update(param_names)
    try:
        return _lower_mutual_tail_recursive_helper_body_items(
            items,
            context,
            function_name=function_name,
            result_name=result_name,
            active_name=active_name,
            recur_name=recur_name,
            selector_name=selector_name,
            partner_name=partner_name,
            partner_param_names=partner_param_names,
            partner_selector=partner_selector,
            decl_role=decl_role,
        )
    finally:
        context.pop_scope()


def _lower_mutual_tail_recursive_helper_body_items(
    items: list[c_ast.Node],
    context: _LoweringContext,
    *,
    function_name: str,
    result_name: str,
    active_name: str,
    recur_name: str,
    selector_name: str,
    partner_name: str,
    partner_param_names: dict[str, str],
    partner_selector: int,
    decl_role: VariableRole,
) -> tuple:
    statements: tuple = ()
    for item in items:
        statements += _lower_mutual_tail_recursive_helper_body_item(
            item,
            context,
            function_name=function_name,
            result_name=result_name,
            active_name=active_name,
            recur_name=recur_name,
            selector_name=selector_name,
            partner_name=partner_name,
            partner_param_names=partner_param_names,
            partner_selector=partner_selector,
            decl_role=decl_role,
        )
    return statements


def _lower_mutual_tail_recursive_helper_body_item(
    item: c_ast.Node,
    context: _LoweringContext,
    *,
    function_name: str,
    result_name: str,
    active_name: str,
    recur_name: str,
    selector_name: str,
    partner_name: str,
    partner_param_names: dict[str, str],
    partner_selector: int,
    decl_role: VariableRole,
) -> tuple:
    if isinstance(item, c_ast.Compound):
        context.push_scope()
        try:
            return _lower_mutual_tail_recursive_helper_body_items(
                item.block_items or [],
                context,
                function_name=function_name,
                result_name=result_name,
                active_name=active_name,
                recur_name=recur_name,
                selector_name=selector_name,
                partner_name=partner_name,
                partner_param_names=partner_param_names,
                partner_selector=partner_selector,
                decl_role=decl_role,
            )
        finally:
            context.pop_scope()
    if isinstance(item, c_ast.Return):
        if (
            item.expr is not None
            and isinstance(item.expr, c_ast.FuncCall)
            and isinstance(item.expr.name, c_ast.ID)
            and item.expr.name.name == partner_name
        ):
            args = item.expr.args.exprs if item.expr.args is not None else []
            if len(args) != len(partner_param_names):
                _raise_validation(item, f"call argument count mismatch for {partner_name}")
            lowered_args = [_lower_expr_with_effects(arg, context) for arg in args]
            statements: tuple = ()
            for param_name, lowered_arg in zip(partner_param_names.values(), lowered_args, strict=False):
                statements += lowered_arg.prefix_statements
                statements += (
                    Assign(target=param_name, value=lowered_arg.expr, mode=AssignMode.SET, coord=_coord_str(item)),
                )
                statements += lowered_arg.suffix_statements
            return (
                If(
                    condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
                    then_block=Block(
                        statements
                        + (
                            Assign(target=selector_name, value=IntConst(partner_selector), mode=AssignMode.SET, coord=_coord_str(item)),
                            Assign(target=active_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(item)),
                            Assign(target=recur_name, value=IntConst(1), mode=AssignMode.SET, coord=_coord_str(item)),
                        )
                    ),
                    else_block=Block(()),
                    coord=_coord_str(item),
                ),
            )
        return _lower_helper_body_item(
            item,
            context,
            result_name=result_name,
            active_name=active_name,
            return_type="int",
            decl_role=decl_role,
        )
    if isinstance(item, c_ast.If):
        lowered_condition = _lower_condition_with_short_circuit(item.cond, context)
        then_block = Block(
            _lower_mutual_tail_recursive_helper_body_item(
                item.iftrue,
                context,
                function_name=function_name,
                result_name=result_name,
                active_name=active_name,
                recur_name=recur_name,
                selector_name=selector_name,
                partner_name=partner_name,
                partner_param_names=partner_param_names,
                partner_selector=partner_selector,
                decl_role=decl_role,
            )
        )
        else_block = (
            Block(
                _lower_mutual_tail_recursive_helper_body_item(
                    item.iffalse,
                    context,
                    function_name=function_name,
                    result_name=result_name,
                    active_name=active_name,
                    recur_name=recur_name,
                    selector_name=selector_name,
                    partner_name=partner_name,
                    partner_param_names=partner_param_names,
                    partner_selector=partner_selector,
                    decl_role=decl_role,
                )
            )
            if item.iffalse is not None
            else Block(())
        )
        return (
            If(
                condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
                then_block=Block(
                    lowered_condition.setup_statements
                    + (
                        If(
                            condition=lowered_condition.expr,
                            then_block=then_block,
                            else_block=else_block,
                            coord=_coord_str(item),
                        ),
                    )
                ),
                else_block=Block(()),
                coord=_coord_str(item),
            ),
        )
    if isinstance(item, c_ast.Decl):
        return _lower_helper_decl_item(item, context, active_name=active_name, decl_role=decl_role)
    lowered_stmt = _lower_stmt(item, context=context)
    wrapped_block = lowered_stmt if isinstance(lowered_stmt, Block) else Block((lowered_stmt,))
    return (
        If(
            condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
            then_block=wrapped_block,
            else_block=Block(()),
            coord=_coord_str(item),
        ),
    )


def _lower_helper_body_items(
    items: list[c_ast.Node],
    context: _LoweringContext,
    *,
    result_name: str | None,
    active_name: str,
    return_type: str | None,
    decl_role: VariableRole,
) -> tuple:
    statements: tuple = ()
    for item in items:
        statements += _lower_helper_body_item(
            item,
            context,
            result_name=result_name,
            active_name=active_name,
            return_type=return_type,
            decl_role=decl_role,
        )
    return statements


def _lower_tail_recursive_helper_body_items(
    items: list[c_ast.Node],
    context: _LoweringContext,
    *,
    function_name: str,
    param_names: dict[str, str],
    result_name: str,
    active_name: str,
    recur_name: str,
    return_type: str,
    decl_role: VariableRole,
) -> tuple:
    statements: tuple = ()
    for item in items:
        statements += _lower_tail_recursive_helper_body_item(
            item,
            context,
            function_name=function_name,
            param_names=param_names,
            result_name=result_name,
            active_name=active_name,
            recur_name=recur_name,
            return_type=return_type,
            decl_role=decl_role,
        )
    return statements


def _lower_helper_body_item(
    item: c_ast.Node,
    context: _LoweringContext,
    *,
    result_name: str | None,
    active_name: str,
    return_type: str | None,
    decl_role: VariableRole,
) -> tuple:
    if isinstance(item, c_ast.Compound):
        return _lower_helper_body_items(
            item.block_items or [],
            context,
            result_name=result_name,
            active_name=active_name,
            return_type=return_type,
            decl_role=decl_role,
        )
    if isinstance(item, c_ast.Return):
        if return_type == "void":
            if item.expr is not None:
                _raise_validation(item, "void helper returns must not include a value")
            return (
                If(
                    condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
                    then_block=Block(
                        (
                            Assign(target=active_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(item)),
                        )
                    ),
                    else_block=Block(()),
                    coord=_coord_str(item),
                ),
            )
        if item.expr is None or result_name is None:
            _raise_unsupported(item, "expression calls require a return value")
        lowered_return = _lower_expr_with_effects(item.expr, context)
        return (
            If(
                condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
                then_block=Block(
                    lowered_return.prefix_statements
                    + (
                        Assign(target=result_name, value=lowered_return.expr, mode=AssignMode.SET, coord=_coord_str(item)),
                        Assign(target=active_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(item)),
                    )
                    + lowered_return.suffix_statements
                ),
                else_block=Block(()),
                coord=_coord_str(item),
            ),
        )
    if isinstance(item, c_ast.If):
        lowered_condition = _lower_condition_with_short_circuit(item.cond, context)
        then_block = Block(
            _lower_helper_body_item(
                item.iftrue,
                context,
                result_name=result_name,
                active_name=active_name,
                return_type=return_type,
                decl_role=decl_role,
            )
        )
        else_block = (
            Block(
                _lower_helper_body_item(
                    item.iffalse,
                    context,
                    result_name=result_name,
                    active_name=active_name,
                    return_type=return_type,
                    decl_role=decl_role,
                )
            )
            if item.iffalse is not None
            else Block(())
        )
        return (
            If(
                condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
                then_block=Block(
                    lowered_condition.setup_statements
                    + (
                        If(
                            condition=lowered_condition.expr,
                            then_block=then_block,
                            else_block=else_block,
                            coord=_coord_str(item),
                        ),
                    )
                ),
                else_block=Block(()),
                coord=_coord_str(item),
            ),
        )
    if isinstance(item, c_ast.Decl):
        return _lower_helper_decl_item(item, context, active_name=active_name, decl_role=decl_role)
    lowered_stmt = _lower_stmt(item, context=context)
    wrapped_block = lowered_stmt if isinstance(lowered_stmt, Block) else Block((lowered_stmt,))
    return (
        If(
            condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
            then_block=wrapped_block,
            else_block=Block(()),
            coord=_coord_str(item),
        ),
    )


def _lower_tail_recursive_helper_body_item(
    item: c_ast.Node,
    context: _LoweringContext,
    *,
    function_name: str,
    param_names: dict[str, str],
    result_name: str,
    active_name: str,
    recur_name: str,
    return_type: str,
    decl_role: VariableRole,
) -> tuple:
    if isinstance(item, c_ast.Compound):
        context.push_scope()
        try:
            return _lower_tail_recursive_helper_body_items(
                item.block_items or [],
                context,
                function_name=function_name,
                param_names=param_names,
                result_name=result_name,
                active_name=active_name,
                recur_name=recur_name,
                return_type=return_type,
                decl_role=decl_role,
            )
        finally:
            context.pop_scope()
    if isinstance(item, c_ast.Return):
        if (
            item.expr is not None
            and isinstance(item.expr, c_ast.FuncCall)
            and isinstance(item.expr.name, c_ast.ID)
            and item.expr.name.name == function_name
        ):
            args = item.expr.args.exprs if item.expr.args is not None else []
            lowered_args = [_lower_expr_with_effects(arg, context) for arg in args]
            statements: tuple = ()
            for param_name, lowered_arg in zip(param_names.values(), lowered_args, strict=False):
                statements += lowered_arg.prefix_statements
                statements += (
                    Assign(target=param_name, value=lowered_arg.expr, mode=AssignMode.SET, coord=_coord_str(item)),
                )
                statements += lowered_arg.suffix_statements
            return (
                If(
                    condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
                    then_block=Block(
                        statements
                        + (
                            Assign(target=active_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(item)),
                            Assign(target=recur_name, value=IntConst(1), mode=AssignMode.SET, coord=_coord_str(item)),
                        )
                    ),
                    else_block=Block(()),
                    coord=_coord_str(item),
                ),
            )
        return _lower_helper_body_item(
            item,
            context,
            result_name=result_name,
            active_name=active_name,
            return_type=return_type,
            decl_role=decl_role,
        )
    if isinstance(item, c_ast.If):
        lowered_condition = _lower_condition_with_short_circuit(item.cond, context)
        then_block = Block(
            _lower_tail_recursive_helper_body_item(
                item.iftrue,
                context,
                function_name=function_name,
                param_names=param_names,
                result_name=result_name,
                active_name=active_name,
                recur_name=recur_name,
                return_type=return_type,
                decl_role=decl_role,
            )
        )
        else_block = (
            Block(
                _lower_tail_recursive_helper_body_item(
                    item.iffalse,
                    context,
                    function_name=function_name,
                    param_names=param_names,
                    result_name=result_name,
                    active_name=active_name,
                    recur_name=recur_name,
                    return_type=return_type,
                    decl_role=decl_role,
                )
            )
            if item.iffalse is not None
            else Block(())
        )
        return (
            If(
                condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
                then_block=Block(
                    lowered_condition.setup_statements
                    + (
                        If(
                            condition=lowered_condition.expr,
                            then_block=then_block,
                            else_block=else_block,
                            coord=_coord_str(item),
                        ),
                    )
                ),
                else_block=Block(()),
                coord=_coord_str(item),
            ),
        )
    if isinstance(item, c_ast.Decl):
        return _lower_helper_decl_item(item, context, active_name=active_name, decl_role=decl_role)
    lowered_stmt = _lower_stmt(item, context=context)
    wrapped_block = lowered_stmt if isinstance(lowered_stmt, Block) else Block((lowered_stmt,))
    return (
        If(
            condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
            then_block=wrapped_block,
            else_block=Block(()),
            coord=_coord_str(item),
        ),
    )


def _lower_direct_recursive_helper_body_items(
    items: list[c_ast.Node],
    context: _LoweringContext,
    *,
    function_name: str,
    param_names: dict[str, str],
    result_name: str,
    active_name: str,
    recur_name: str,
    acc_name: str,
    decl_role: VariableRole,
) -> tuple:
    statements: tuple = ()
    for item in items:
        statements += _lower_direct_recursive_helper_body_item(
            item,
            context,
            function_name=function_name,
            param_names=param_names,
            result_name=result_name,
            active_name=active_name,
            recur_name=recur_name,
            acc_name=acc_name,
            decl_role=decl_role,
        )
    return statements


def _lower_direct_recursive_helper_body_item(
    item: c_ast.Node,
    context: _LoweringContext,
    *,
    function_name: str,
    param_names: dict[str, str],
    result_name: str,
    active_name: str,
    recur_name: str,
    acc_name: str,
    decl_role: VariableRole,
) -> tuple:
    if isinstance(item, c_ast.Compound):
        context.push_scope()
        try:
            return _lower_direct_recursive_helper_body_items(
                item.block_items or [],
                context,
                function_name=function_name,
                param_names=param_names,
                result_name=result_name,
                active_name=active_name,
                recur_name=recur_name,
                acc_name=acc_name,
                decl_role=decl_role,
            )
        finally:
            context.pop_scope()
    if isinstance(item, c_ast.Return):
        recursive_parts = _split_direct_recursive_return(item.expr, function_name)
        if recursive_parts is not None:
            recursive_args, extra_expr = recursive_parts
            lowered_args = [_lower_expr_with_effects(arg, context) for arg in recursive_args]
            lowered_extra = _lower_expr_with_effects(extra_expr, context)
            if any(lowered_arg.suffix_statements for lowered_arg in lowered_args) or lowered_extra.suffix_statements:
                _raise_unsupported(item, "direct self-recursive returns do not support post-increment or post-decrement")
            statements: tuple = ()
            for param_name, lowered_arg in zip(param_names.values(), lowered_args, strict=False):
                statements += lowered_arg.prefix_statements
            statements += lowered_extra.prefix_statements
            statements += (
                Assign(target=acc_name, value=lowered_extra.expr, mode=AssignMode.UPDATE_ADD, coord=_coord_str(item)),
            )
            for param_name, lowered_arg in zip(param_names.values(), lowered_args, strict=False):
                statements += (
                    Assign(target=param_name, value=lowered_arg.expr, mode=AssignMode.SET, coord=_coord_str(item)),
                )
            return (
                If(
                    condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
                    then_block=Block(
                        statements
                        + (
                            Assign(target=active_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(item)),
                            Assign(target=recur_name, value=IntConst(1), mode=AssignMode.SET, coord=_coord_str(item)),
                        )
                    ),
                    else_block=Block(()),
                    coord=_coord_str(item),
                ),
            )
        lowered_return = _lower_expr_with_effects(item.expr, context)
        if lowered_return.suffix_statements:
            _raise_unsupported(item, "direct self-recursive returns do not support post-increment or post-decrement")
        return (
            If(
                condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
                then_block=Block(
                    lowered_return.prefix_statements
                    + (
                        Assign(target=result_name, value=lowered_return.expr, mode=AssignMode.SET, coord=_coord_str(item)),
                        Assign(target=result_name, value=Var(acc_name), mode=AssignMode.UPDATE_ADD, coord=_coord_str(item)),
                        Assign(target=active_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(item)),
                    )
                ),
                else_block=Block(()),
                coord=_coord_str(item),
            ),
        )
    if isinstance(item, c_ast.If):
        lowered_condition = _lower_condition_with_short_circuit(item.cond, context)
        then_block = Block(
            _lower_direct_recursive_helper_body_item(
                item.iftrue,
                context,
                function_name=function_name,
                param_names=param_names,
                result_name=result_name,
                active_name=active_name,
                recur_name=recur_name,
                acc_name=acc_name,
                decl_role=decl_role,
            )
        )
        else_block = (
            Block(
                _lower_direct_recursive_helper_body_item(
                    item.iffalse,
                    context,
                    function_name=function_name,
                    param_names=param_names,
                    result_name=result_name,
                    active_name=active_name,
                    recur_name=recur_name,
                    acc_name=acc_name,
                    decl_role=decl_role,
                )
            )
            if item.iffalse is not None
            else Block(())
        )
        return (
            If(
                condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
                then_block=Block(
                    lowered_condition.setup_statements
                    + (
                        If(condition=lowered_condition.expr, then_block=then_block, else_block=else_block, coord=_coord_str(item)),
                    )
                ),
                else_block=Block(()),
                coord=_coord_str(item),
            ),
        )
    if isinstance(item, c_ast.Decl):
        return _lower_helper_decl_item(item, context, active_name=active_name, decl_role=decl_role)
    lowered_stmt = _lower_stmt(item, context=context)
    wrapped_block = lowered_stmt if isinstance(lowered_stmt, Block) else Block((lowered_stmt,))
    return (
        If(
            condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
            then_block=wrapped_block,
            else_block=Block(()),
            coord=_coord_str(item),
        ),
    )


def _contains_recursive_self_call_items(items: list[c_ast.Node], function_name: str) -> bool:
    return any(_contains_recursive_self_call(item, function_name) for item in items)


def _contains_recursive_self_call(node: c_ast.Node | None, function_name: str) -> bool:
    if node is None:
        return False
    if isinstance(node, c_ast.FuncCall):
        return isinstance(node.name, c_ast.ID) and node.name.name == function_name
    for _, child in node.children():
        if _contains_recursive_self_call(child, function_name):
            return True
    return False


def _contains_named_function_call(node: c_ast.Node | None, function_names: frozenset[str]) -> bool:
    if node is None:
        return False
    if isinstance(node, c_ast.FuncCall) and isinstance(node.name, c_ast.ID) and node.name.name in function_names:
        return True
    return any(_contains_named_function_call(child, function_names) for _, child in node.children())


def _collect_named_function_calls(node: c_ast.Node | None) -> set[str]:
    if node is None:
        return set()
    calls: set[str] = set()
    if isinstance(node, c_ast.FuncCall) and isinstance(node.name, c_ast.ID):
        calls.add(node.name.name)
    for _, child in node.children():
        calls.update(_collect_named_function_calls(child))
    return calls


def _find_supported_mutual_tail_pair(
    callee: c_ast.FuncDef,
    context: _LoweringContext,
) -> tuple[c_ast.FuncDef, list[c_ast.Node]] | None:
    callee_name = callee.decl.name
    if callee_name is None or _function_return_type_name(callee.decl) != "int":
        return None
    params = _function_params(callee.decl)
    if not params or any(_decl_scalar_type(param) is not ScalarType.INT for param in params):
        return None
    if not isinstance(callee.body, c_ast.Compound):
        return None
    items = callee.body.block_items or []
    callee_calls = _collect_named_function_calls(callee.body)
    if callee_name in callee_calls:
        return None
    partner_names = {name for name in callee_calls if name in context.functions}
    if len(partner_names) != 1:
        return None
    partner_name = next(iter(partner_names))
    partner = context.functions.get(partner_name)
    if partner is None or partner.decl.name is None or _function_return_type_name(partner.decl) != "int":
        return None
    partner_params = _function_params(partner.decl)
    if not partner_params or any(_decl_scalar_type(param) is not ScalarType.INT for param in partner_params):
        return None
    if not isinstance(partner.body, c_ast.Compound):
        return None
    partner_items = partner.body.block_items or []
    partner_calls = _collect_named_function_calls(partner.body)
    if partner_name in partner_calls:
        return None
    if callee_name not in partner_calls:
        return None
    if {name for name in callee_calls if name in context.functions} != {partner_name}:
        return None
    if {name for name in partner_calls if name in context.functions} != {callee_name}:
        return None
    if not _is_supported_mutual_tail_recursive_items(items, callee_name, partner_name):
        return None
    if not _is_supported_mutual_tail_recursive_items(partner_items, partner_name, callee_name):
        return None
    return partner, partner_items


def _is_supported_tail_recursive_items(items: list[c_ast.Node], function_name: str) -> bool:
    return all(_is_supported_tail_recursive_item(item, function_name) for item in items)


def _is_supported_tail_recursive_item(node: c_ast.Node, function_name: str) -> bool:
    if isinstance(node, c_ast.Compound):
        return all(_is_supported_tail_recursive_item(item, function_name) for item in (node.block_items or []))
    if isinstance(node, c_ast.If):
        return _is_supported_tail_recursive_item(node.iftrue, function_name) and (
            node.iffalse is None or _is_supported_tail_recursive_item(node.iffalse, function_name)
        )
    if isinstance(node, c_ast.Return):
        if (
            isinstance(node.expr, c_ast.FuncCall)
            and isinstance(node.expr.name, c_ast.ID)
            and node.expr.name.name == function_name
        ):
            return True
        return not _contains_recursive_self_call(node.expr, function_name)
    return not _contains_recursive_self_call(node, function_name)


def _is_supported_direct_recursive_items(items: list[c_ast.Node], function_name: str) -> bool:
    return all(_is_supported_direct_recursive_item(item, function_name) for item in items)


def _is_supported_mutual_tail_recursive_items(
    items: list[c_ast.Node],
    function_name: str,
    partner_name: str,
) -> bool:
    return all(_is_supported_mutual_tail_recursive_item(item, function_name, partner_name) for item in items)


def _is_supported_mutual_tail_recursive_item(
    node: c_ast.Node,
    function_name: str,
    partner_name: str,
) -> bool:
    pair = frozenset({function_name, partner_name})
    if isinstance(node, c_ast.Compound):
        return all(_is_supported_mutual_tail_recursive_item(item, function_name, partner_name) for item in (node.block_items or []))
    if isinstance(node, c_ast.If):
        return _is_supported_mutual_tail_recursive_item(node.iftrue, function_name, partner_name) and (
            node.iffalse is None or _is_supported_mutual_tail_recursive_item(node.iffalse, function_name, partner_name)
        )
    if isinstance(node, c_ast.Return):
        if (
            isinstance(node.expr, c_ast.FuncCall)
            and isinstance(node.expr.name, c_ast.ID)
            and node.expr.name.name == partner_name
        ):
            return True
        return not _contains_named_function_call(node.expr, pair)
    return not _contains_named_function_call(node, pair)


def _is_supported_direct_recursive_item(node: c_ast.Node, function_name: str) -> bool:
    if isinstance(node, c_ast.Compound):
        return all(_is_supported_direct_recursive_item(item, function_name) for item in (node.block_items or []))
    if isinstance(node, c_ast.If):
        return _is_supported_direct_recursive_item(node.iftrue, function_name) and (
            node.iffalse is None or _is_supported_direct_recursive_item(node.iffalse, function_name)
        )
    if isinstance(node, c_ast.Return):
        recursive_parts = _split_direct_recursive_return(node.expr, function_name)
        if recursive_parts is not None:
            return True
        return not _contains_recursive_self_call(node.expr, function_name)
    if isinstance(node, (c_ast.Decl, c_ast.Assignment)):
        return not _contains_recursive_self_call(node, function_name)
    if isinstance(node, (c_ast.While, c_ast.For, c_ast.DoWhile)):
        return not _contains_recursive_self_call(node, function_name)
    return False


def _split_direct_recursive_return(
    node: c_ast.Node | None,
    function_name: str,
) -> tuple[list[c_ast.Node], c_ast.Node] | None:
    if not isinstance(node, c_ast.BinaryOp) or node.op != "+":
        return None
    left_call = _extract_recursive_self_call(node.left, function_name)
    if left_call is not None and not _contains_recursive_self_call(node.right, function_name):
        return left_call, node.right
    right_call = _extract_recursive_self_call(node.right, function_name)
    if right_call is not None and not _contains_recursive_self_call(node.left, function_name):
        return right_call, node.left
    return None


def _extract_recursive_self_call(node: c_ast.Node, function_name: str) -> list[c_ast.Node] | None:
    if (
        isinstance(node, c_ast.FuncCall)
        and isinstance(node.name, c_ast.ID)
        and node.name.name == function_name
        and node.args is not None
        and len(node.args.exprs) >= 1
    ):
        return list(node.args.exprs)
    return None


def _lower_helper_decl_item(
    item: c_ast.Decl,
    context: _LoweringContext,
    *,
    active_name: str,
    decl_role: VariableRole,
) -> tuple:
    if _is_struct_pointer_decl(item) or _is_supported_pointer_decl(item):
        context.declare_pointer(item.name, item)
        if item.init is not None:
            context.assign_pointer(item.name, _resolve_address_of_target(item.init, context), item)
        return ()
    if _is_struct_var_decl(item):
        if item.init is None:
            _declare_struct_var(item, context, decl_role)
            return ()
        return _guard_helper_statements(
            _lower_struct_decl_with_initializer(item, context, decl_role),
            active_name=active_name,
            coord=_coord_str(item),
        )
    if _is_struct_array_decl(item):
        _declare_struct_array(item, context, decl_role)
        return ()
    _validate_vla_decl_shape(item)
    if _is_supported_vla_decl(item):
        lowered_vla = _lower_vla_decl_item(item, context)
        decl_end = next(index for index, stmt in enumerate(lowered_vla) if isinstance(stmt, ArrayDecl)) + 1
        if decl_end == len(lowered_vla):
            return tuple(lowered_vla)
        return tuple(lowered_vla[:decl_end]) + _guard_helper_statements(
            lowered_vla[decl_end:],
            active_name=active_name,
            coord=_coord_str(item),
        )
    if _is_supported_scalar_array_decl(item):
        if item.init is None:
            _declare_array(item, context, decl_role)
            return ()
        return _guard_helper_statements(
            _lower_array_decl_with_initializer(item, context, decl_role),
            active_name=active_name,
            coord=_coord_str(item),
        )
    scalar_type = _validate_scalar_decl(item, context._type_aliases)
    internal_name = context.declare(item.name, decl_role, item, scalar_type=scalar_type)
    if item.init is None:
        return ()
    init_expr = _lower_expr_with_effects(item.init, context)
    if init_expr.effect_target == internal_name:
        _raise_unsupported(item.init, "initializer must not update the variable being declared")
    return (
        If(
            condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
            then_block=Block(
                init_expr.prefix_statements
                + (
                    Assign(
                        target=internal_name,
                        value=init_expr.expr,
                        mode=AssignMode.SET,
                        coord=_coord_str(item),
                    ),
                )
                + init_expr.suffix_statements
            ),
            else_block=Block(()),
            coord=_coord_str(item),
        ),
    )


def _guard_helper_statements(statements: list, *, active_name: str, coord: str | None) -> tuple:
    if not statements:
        return ()
    return (
        If(
            condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
            then_block=Block(tuple(statements)),
            else_block=Block(()),
            coord=coord,
        ),
    )


def _declare_struct_var_with_initializer(decl: c_ast.Decl, context: _LoweringContext, role: VariableRole) -> None:
    assert isinstance(decl.type, c_ast.TypeDecl)
    assert isinstance(decl.type.type, c_ast.Struct)
    struct_name = decl.type.type.name
    assert struct_name is not None
    field_names = tuple(field_name for field_name, _ in context.struct_defs[struct_name])
    initial_values = _evaluate_init_list_values(
        decl.init,
        field_names,
        context,
        kind="struct initializer",
        const_env=_global_const_env(context),
    )
    context.declare_struct(
        decl.name,
        struct_name,
        role,
        decl,
        initial_values={field_name: value for field_name, value in zip(field_names, initial_values, strict=False)},
    )


def _declare_array_with_initializer(decl: c_ast.Decl, context: _LoweringContext, role: VariableRole) -> None:
    size = _array_decl_size(decl)
    scalar_type = _array_decl_scalar_type(decl)
    initial_values = _evaluate_init_list_values(
        decl.init,
        tuple(str(index) for index in range(size)),
        context,
        kind="array initializer",
        const_env=_global_const_env(context),
    )
    context.declare_array(decl.name, size, role, decl, scalar_type=scalar_type, initial_values=initial_values)


def _lower_struct_decl_with_initializer(decl: c_ast.Decl, context: _LoweringContext, role: VariableRole) -> list:
    _declare_struct_var(decl, context, role)
    assert isinstance(decl.type, c_ast.TypeDecl)
    assert isinstance(decl.type.type, c_ast.Struct)
    struct_name = decl.type.type.name
    assert struct_name is not None
    field_names = tuple(field_name for field_name, _ in context.struct_defs[struct_name])
    target_names = tuple(context.resolve_struct_field(decl.name, field_name, decl) for field_name in field_names)
    assert decl.init is not None
    return _lower_init_list_assignments(target_names, decl.init, context, kind="struct initializer")


def _lower_array_decl_with_initializer(decl: c_ast.Decl, context: _LoweringContext, role: VariableRole) -> list:
    target_names = _declare_array(decl, context, role)
    assert decl.init is not None
    return _lower_init_list_assignments(target_names, decl.init, context, kind="array initializer")


def _lower_vla_decl_item(decl: c_ast.Decl, context: _LoweringContext) -> list:
    assert isinstance(decl.type, c_ast.ArrayDecl)
    coord = _coord_str(decl)
    scalar_type = _array_decl_scalar_type(decl)
    size_name = context.allocate_temp(f"__rcc_vla_{decl.name}_size", decl)
    size_value = _lower_expr_with_effects(decl.type.dim, context)
    array_decl = _declare_vla(decl, context, size_name=size_name)
    statements = list(size_value.prefix_statements)
    statements.append(Assign(target=size_name, value=size_value.expr, mode=AssignMode.SET, coord=coord))
    statements.extend(size_value.suffix_statements)
    statements.append(array_decl)
    if decl.init is None:
        return statements
    init_exprs = _normalize_open_init_list(decl.init, kind="variable-length array initializer")
    statements.append(
        Require(
            condition=Compare(op=">=", left=Var(size_name), right=IntConst(len(init_exprs))),
            message="variable-length array initializer requires runtime size >= initializer length",
            coord=coord,
        )
    )
    statements.extend(_lower_vla_zero_fill(array_decl.name, size_name, scalar_type, context, decl))
    statements.extend(_lower_vla_initializer_assignments(array_decl.name, init_exprs, context))
    return statements


def _lower_vla_zero_fill(
    array_name: str,
    size_name: str,
    scalar_type: ScalarType,
    context: _LoweringContext,
    node: c_ast.Node,
) -> list:
    index_name = context.allocate_temp("__rcc_vla_init_index", node)
    zero_value: Expr = FloatConst(0.0) if scalar_type is ScalarType.FLOAT else IntConst(0)
    coord = _coord_str(node)
    return [
        Assign(target=index_name, value=IntConst(0), mode=AssignMode.SET, coord=coord),
        While(
            condition=Compare(op="<", left=Var(index_name), right=Var(size_name)),
            body=Block(
                (
                    ArrayAssign(array_name=array_name, index=Var(index_name), value=zero_value, mode=AssignMode.SET, coord=coord),
                    Assign(target=index_name, value=IntConst(1), mode=AssignMode.UPDATE_ADD, coord=coord),
                )
            ),
            coord=coord,
        ),
    ]


def _lower_vla_initializer_assignments(
    array_name: str,
    init_exprs: tuple[c_ast.Node, ...],
    context: _LoweringContext,
) -> list:
    statements: list = []
    for index, expr_node in enumerate(init_exprs):
        lowered_expr = _lower_expr_with_effects(expr_node, context)
        statements.extend(lowered_expr.prefix_statements)
        statements.append(
            ArrayAssign(
                array_name=array_name,
                index=IntConst(index),
                value=lowered_expr.expr,
                mode=AssignMode.SET,
                coord=_coord_str(expr_node),
            )
        )
        statements.extend(lowered_expr.suffix_statements)
    return statements


def _lower_init_list_assignments(
    target_names: tuple[str, ...],
    init: c_ast.Node,
    context: _LoweringContext,
    *,
    kind: str,
) -> list:
    exprs = _normalize_init_list(init, len(target_names), kind=kind)
    statements: list = []
    for target_name, expr_node in zip(target_names, exprs, strict=False):
        lowered_expr = _lower_expr_with_effects(expr_node, context)
        if lowered_expr.effect_target == target_name:
            _raise_unsupported(expr_node, "initializer must not update the variable being declared")
        statements.extend(lowered_expr.prefix_statements)
        statements.append(Assign(target=target_name, value=lowered_expr.expr, mode=AssignMode.SET, coord=_coord_str(expr_node)))
        statements.extend(lowered_expr.suffix_statements)
    return statements


def _evaluate_init_list_values(
    init: c_ast.Node | None,
    target_names: tuple[str, ...],
    context: _LoweringContext,
    *,
    kind: str,
    const_env: dict[str, int] | None = None,
) -> tuple[int, ...]:
    assert init is not None
    exprs = _normalize_init_list(init, len(target_names), kind=kind)
    return tuple(_evaluate_const_expr(_lower_expr(expr_node, context), expr_node, const_env=const_env) for expr_node in exprs)


def _normalize_open_init_list(init: c_ast.Node, *, kind: str) -> tuple[c_ast.Node, ...]:
    if not isinstance(init, c_ast.InitList):
        _raise_unsupported(init, f"{kind} must use a brace initializer")
    return tuple(_flatten_init_list(init))


def _normalize_init_list(init: c_ast.Node, target_count: int, *, kind: str) -> tuple[c_ast.Node, ...]:
    exprs = list(_normalize_open_init_list(init, kind=kind))
    if len(exprs) > target_count:
        _raise_validation(init, f"{kind} has too many elements")
    while len(exprs) < target_count:
        exprs.append(c_ast.Constant(type="int", value="0"))
    return tuple(exprs)


def _flatten_init_list(init: c_ast.InitList) -> list[c_ast.Node]:
    """Recursively flatten nested InitList for multi-dimensional arrays."""
    result: list[c_ast.Node] = []
    for expr in (init.exprs or []):
        if isinstance(expr, c_ast.InitList):
            result.extend(_flatten_init_list(expr))
        else:
            result.append(expr)
    return result


def _array_decl_size(decl: c_ast.Decl) -> int:
    dims = _extract_array_dimensions(decl)
    total = 1
    for d in dims:
        total *= d
    return total


def _contains_direct_loop_exit(node: c_ast.Node, outer_goto_labels: frozenset[str] = frozenset()) -> bool:
    if isinstance(node, (c_ast.While, c_ast.For, c_ast.DoWhile)):
        return False
    if isinstance(node, (c_ast.Break, c_ast.Continue)):
        return True
    if isinstance(node, c_ast.Goto) and node.name in outer_goto_labels:
        return True
    if isinstance(node, c_ast.Compound):
        return any(_contains_direct_loop_exit(item, outer_goto_labels) for item in (node.block_items or []))
    if isinstance(node, c_ast.If):
        return _contains_direct_loop_exit(node.iftrue, outer_goto_labels) or (
            node.iffalse is not None and _contains_direct_loop_exit(node.iffalse, outer_goto_labels)
        )
    return False


def _contains_direct_return_items(items: list[c_ast.Node]) -> bool:
    return any(_contains_direct_return(item) for item in items)


def _contains_direct_return(node: c_ast.Node) -> bool:
    if isinstance(node, c_ast.Return):
        return True
    if isinstance(node, c_ast.Compound):
        return any(_contains_direct_return(item) for item in (node.block_items or []))
    if isinstance(node, c_ast.If):
        return _contains_direct_return(node.iftrue) or (
            node.iffalse is not None and _contains_direct_return(node.iffalse)
        )
    if isinstance(node, c_ast.While):
        return _contains_direct_return(node.stmt)
    if isinstance(node, c_ast.For):
        return _contains_direct_return(node.stmt)
    if isinstance(node, c_ast.DoWhile):
        return _contains_direct_return(node.stmt)
    return False


def _lower_while_with_loop_exit(node: c_ast.While, context: _LoweringContext) -> Block:
    condition = _lower_condition_with_short_circuit(node.cond, context)
    condition_name = context.allocate_temp("__rcc_loop_cond", node)
    active_name = context.allocate_temp("__rcc_loop_active", node)
    break_name = context.allocate_temp("__rcc_loop_break", node)
    init_condition = Assign(target=condition_name, value=condition.expr, mode=AssignMode.SET, coord=_coord_str(node.cond))
    loop_body_statements = (
        Assign(target=active_name, value=IntConst(1), mode=AssignMode.SET, coord=_coord_str(node)),
    ) + _lower_loop_control_statements(node.stmt, context, active_name=active_name, break_name=break_name) + (
        If(
            condition=Compare(op="!=", left=Var(break_name), right=IntConst(0)),
            then_block=Block(
                (
                    Assign(target=condition_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(node)),
                    Assign(target=break_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(node)),
                )
            ),
            else_block=Block(condition.setup_statements + (init_condition,)),
            coord=_coord_str(node),
        ),
    )
    return Block(
        condition.setup_statements
        + (
            Assign(target=break_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(node)),
            init_condition,
            While(
                condition=Compare(op="!=", left=Var(condition_name), right=IntConst(0)),
                body=Block(loop_body_statements),
                coord=_coord_str(node),
            ),
        )
    )


def _lower_loop_control_statements(
    node: c_ast.Node,
    context: _LoweringContext,
    *,
    active_name: str,
    break_name: str,
) -> tuple:
    if isinstance(node, c_ast.Compound):
        context.push_scope()
        try:
            statements: list = []
            for item in node.block_items or []:
                statements.extend(
                    _lower_loop_control_statements(item, context, active_name=active_name, break_name=break_name)
                )
            return tuple(statements)
        finally:
            context.pop_scope()
    if isinstance(node, c_ast.If):
        lowered_condition = _lower_condition_with_short_circuit(node.cond, context)
        then_block = Block(
            _lower_loop_control_statements(node.iftrue, context, active_name=active_name, break_name=break_name)
        )
        else_block = Block(
            _lower_loop_control_statements(node.iffalse, context, active_name=active_name, break_name=break_name)
        ) if node.iffalse is not None else Block(())
        guarded_if = If(
            condition=lowered_condition.expr,
            then_block=then_block,
            else_block=else_block,
            coord=_coord_str(node),
        )
        wrapped = If(
            condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
            then_block=Block(lowered_condition.setup_statements + (guarded_if,)),
            else_block=Block(()),
            coord=_coord_str(node),
        )
        return (wrapped,)
    if isinstance(node, c_ast.Break):
        return (
            If(
                condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
                then_block=Block(
                    (
                        Assign(target=active_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(node)),
                        Assign(target=break_name, value=IntConst(1), mode=AssignMode.SET, coord=_coord_str(node)),
                    )
                ),
                else_block=Block(()),
                coord=_coord_str(node),
            ),
        )
    if isinstance(node, c_ast.Continue):
        return (
            If(
                condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
                then_block=Block(
                    (Assign(target=active_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(node)),)
                ),
                else_block=Block(()),
                coord=_coord_str(node),
            ),
        )
    if isinstance(node, c_ast.Goto) and node.name in context.goto_flags:
        flag_name = context.goto_flags[node.name]
        return (
            If(
                condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
                then_block=Block(
                    (
                        Assign(target=flag_name, value=IntConst(1), mode=AssignMode.SET, coord=_coord_str(node)),
                        Assign(target=active_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(node)),
                        Assign(target=break_name, value=IntConst(1), mode=AssignMode.SET, coord=_coord_str(node)),
                    )
                ),
                else_block=Block(()),
                coord=_coord_str(node),
            ),
        )
    if isinstance(node, c_ast.Decl):
        return _lower_helper_decl_item(node, context, active_name=active_name, decl_role=VariableRole.BLOCK_LOCAL)
    lowered = _lower_stmt(node, context=context)
    wrapped_block = lowered if isinstance(lowered, Block) else Block((lowered,))
    return (
        If(
            condition=Compare(op="!=", left=Var(active_name), right=IntConst(0)),
            then_block=wrapped_block,
            else_block=Block(()),
            coord=_coord_str(node),
        ),
    )


def _lower_condition(node: c_ast.Node, context: _LoweringContext) -> Expr:
    if isinstance(node, c_ast.BinaryOp) and node.op in {"&&", "||"}:
        return BinOp(op=node.op, left=_lower_condition(node.left, context), right=_lower_condition(node.right, context))
    if isinstance(node, c_ast.UnaryOp) and node.op == "!":
        return UnaryOp(op="!", operand=_lower_condition(node.expr, context))
    if isinstance(node, c_ast.BinaryOp) and node.op in {"==", "!=", "<", "<=", ">", ">="}:
        return Compare(op=node.op, left=_lower_expr(node.left, context), right=_lower_expr(node.right, context))
    return Compare(op="!=", left=_lower_expr(node, context), right=IntConst(0))


def _lower_single_eval_condition(node: c_ast.Node, context: _LoweringContext) -> _LoweredExpr:
    if isinstance(node, c_ast.Assignment):
        lowered = _lower_assignment_effect(node, context, allow_rhs_suffix=True)
    else:
        lowered = _lower_expr_with_effects(node, context)
    if lowered.suffix_statements:
        temp_name = context.allocate_temp("__rcc_expr_tmp", node)
        temp_assign = Assign(target=temp_name, value=lowered.expr, mode=AssignMode.SET, coord=_coord_str(node))
        return _LoweredExpr(
            prefix_statements=lowered.prefix_statements + (temp_assign,) + lowered.suffix_statements,
            expr=_normalize_condition_expr(Var(temp_name)),
            effect_target=lowered.effect_target,
        )
    return _LoweredExpr(
        prefix_statements=lowered.prefix_statements,
        expr=_normalize_condition_expr(lowered.expr),
        effect_target=lowered.effect_target,
    )


def _lower_switch(node: c_ast.Switch, context: _LoweringContext):
    """Lower switch/case to chained if-else."""
    lowered_cond = _lower_expr_with_effects(node.cond, context)
    expr_var = context.allocate_temp("__rcc_switch_expr", node.cond)
    setup: list[Stmt] = list(lowered_cond.prefix_statements)
    setup.append(Assign(target=expr_var, value=lowered_cond.expr,
                        mode=AssignMode.SET, coord=_coord_str(node.cond)))
    setup.extend(lowered_cond.suffix_statements)

    # Collect all items from the compound statement
    items = node.stmt.block_items if isinstance(node.stmt, c_ast.Compound) else [node.stmt]
    if items is None:
        items = []

    # Find case/default entries
    case_entries: list[tuple[int, c_ast.Node]] = [
        (i, it) for i, it in enumerate(items)
        if isinstance(it, (c_ast.Case, c_ast.Default))
    ]

    def collect_body(start_idx: int) -> list[c_ast.Node]:
        """Collect statements from start_idx until break (fallthrough)."""
        body: list[c_ast.Node] = []
        for j in range(start_idx, len(items)):
            stmts = items[j].stmts if isinstance(items[j], (c_ast.Case, c_ast.Default)) else [items[j]]
            for s in (stmts or []):
                if isinstance(s, c_ast.Break):
                    return body
                body.append(s)
        return body

    # Build if-else chain from bottom up
    chain: Stmt = Block(())
    for idx, case_node in reversed(case_entries):
        body_stmts = collect_body(idx)
        then_block = Block(tuple(
            _lower_stmt(s, context=context) for s in body_stmts
        ))
        if isinstance(case_node, c_ast.Default):
            chain = then_block
        else:
            val = _evaluate_const_expr(
                _lower_expr(case_node.expr, context), case_node.expr,
                const_env=_global_const_env(context))
            else_block = chain if isinstance(chain, Block) else Block((chain,))
            chain = If(
                condition=Compare(op="==", left=Var(expr_var), right=IntConst(int(val))),
                then_block=then_block,
                else_block=else_block,
                coord=_coord_str(case_node),
            )

    return Block(tuple(setup) + (chain,))


def _lower_sizeof(node: c_ast.UnaryOp) -> Expr:
    """Lower sizeof(type) to an IntConst."""
    if (isinstance(node.expr, c_ast.Typename)
            and isinstance(node.expr.type, c_ast.TypeDecl)
            and isinstance(node.expr.type.type, c_ast.IdentifierType)
            and node.expr.type.type.names in (["int"], ["unsigned", "int"], ["float"])):
        return IntConst(4)
    _raise_unsupported(node, "sizeof is only supported for int, unsigned int, and float")


def _lower_condition_with_short_circuit(node: c_ast.Node, context: _LoweringContext) -> _LoweredCondition:
    if isinstance(node, c_ast.BinaryOp) and node.op in {"&&", "||"}:
        try:
            lowered = _lower_single_eval_condition(node, context)
            return _LoweredCondition(setup_statements=lowered.prefix_statements, expr=lowered.expr)
        except UnsupportedSyntaxError as exc:
            message = str(exc)
            if "left operand of" not in message and "short-circuit expressions" not in message:
                raise
        left = _lower_condition_with_short_circuit(node.left, context)
        right = _lower_condition_with_short_circuit(node.right, context)
        result_name = context.allocate_temp("__rcc_expr_tmp", node)
        set_left = Assign(
            target=result_name,
            value=left.expr,
            mode=AssignMode.SET,
            coord=_coord_str(node.left),
        )
        if node.op == "&&":
            branch = If(
                condition=_normalize_condition_expr(Var(result_name)),
                then_block=Block(
                    right.setup_statements
                    + (
                        Assign(
                            target=result_name,
                            value=right.expr,
                            mode=AssignMode.SET,
                            coord=_coord_str(node.right),
                        ),
                    )
                ),
                else_block=Block(()),
                coord=_coord_str(node),
            )
        else:
            branch = If(
                condition=_normalize_condition_expr(Var(result_name)),
                then_block=Block(()),
                else_block=Block(
                    right.setup_statements
                    + (
                        Assign(
                            target=result_name,
                            value=right.expr,
                            mode=AssignMode.SET,
                            coord=_coord_str(node.right),
                        ),
                    )
                ),
                coord=_coord_str(node),
            )
        return _LoweredCondition(
            setup_statements=left.setup_statements + (set_left, branch),
            expr=_normalize_condition_expr(Var(result_name)),
        )

    lowered = _lower_single_eval_condition(node, context)
    return _LoweredCondition(setup_statements=lowered.prefix_statements, expr=lowered.expr)


def _lower_array_read_expr(node: c_ast.ArrayRef, context: _LoweringContext) -> Expr:
    info = _classify_array_ref(node, context)
    if info.kind == "vla":
        array_name, index_node = _resolve_vla_array_ref(node, context)
        return ArrayRead(array_name=array_name, index=_lower_expr(index_node, context))
    if info.kind == "static":
        return Var(_resolve_array_ref_name(node, context))
    _raise_unsupported(node, "dynamic array indices are only supported in effect-aware lowering")


def _lower_array_read_expr_with_effects(node: c_ast.ArrayRef, context: _LoweringContext) -> _LoweredExpr:
    info = _classify_array_ref(node, context)
    if info.kind == "vla":
        array_name, index_node = _resolve_vla_array_ref(node, context)
        lowered_index = _lower_expr_with_effects(index_node, context)
        return _LoweredExpr(
            prefix_statements=lowered_index.prefix_statements,
            expr=ArrayRead(array_name=array_name, index=lowered_index.expr),
            suffix_statements=lowered_index.suffix_statements,
            effect_target=lowered_index.effect_target,
        )
    if info.kind == "dynamic":
        return _lower_dynamic_array_ref_expr(node, context)
    return _LoweredExpr((), Var(_resolve_array_ref_name(node, context)))


def _lower_expr(node: c_ast.Node, context: _LoweringContext) -> Expr:
    if isinstance(node, c_ast.ID):
        if node.name in context._const_values:
            return IntConst(context._const_values[node.name])
        return Var(context.resolve(node.name, node))
    if isinstance(node, c_ast.ArrayRef):
        return _lower_array_read_expr(node, context)
    if isinstance(node, c_ast.StructRef):
        return Var(_resolve_struct_ref_name(node, context))
    if isinstance(node, c_ast.UnaryOp) and node.op == "*":
        if isinstance(node.expr, c_ast.ID) and context.is_dynamic_pointer(node.expr.name):
            _raise_unsupported(node, "dynamic pointer dereference is only supported in effect-aware lowering")
        return Var(_resolve_deref_target(node, context))
    if isinstance(node, c_ast.Constant) and node.type == "int":
        return IntConst(int(node.value, 0))
    if isinstance(node, c_ast.Constant) and node.type.startswith("unsigned "):
        return IntConst(_parse_unsigned_constant(node))
    if isinstance(node, c_ast.Constant) and node.type == "double":
        return FloatConst(float(node.value))
    if (
        isinstance(node, c_ast.BinaryOp)
        and node.op == "-"
        and isinstance(node.left, c_ast.ID)
        and isinstance(node.right, c_ast.ID)
        and context.is_pointer(node.left.name)
        and context.is_pointer(node.right.name)
    ):
        return _lower_pointer_subtraction(node, context)
    if isinstance(node, c_ast.BinaryOp) and node.op in _ARITH_BINOPS:
        return BinOp(
            op=node.op,
            left=_lower_expr(node.left, context),
            right=_lower_expr(node.right, context),
        )
    if isinstance(node, c_ast.BinaryOp) and node.op in {"&&", "||"}:
        return BinOp(
            op=node.op,
            left=_lower_expr(node.left, context),
            right=_lower_expr(node.right, context),
        )
    if isinstance(node, c_ast.BinaryOp) and node.op in {"==", "!=", "<", "<=", ">", ">="}:
        return Compare(
            op=node.op,
            left=_lower_expr(node.left, context),
            right=_lower_expr(node.right, context),
        )
    if isinstance(node, c_ast.UnaryOp) and node.op == "-":
        return BinOp(op="-", left=IntConst(0), right=_lower_expr(node.expr, context))
    if isinstance(node, c_ast.UnaryOp) and node.op == "+":
        return _lower_expr(node.expr, context)
    if isinstance(node, c_ast.UnaryOp) and node.op == "~":
        return UnaryOp(op="~", operand=_lower_expr(node.expr, context))
    if isinstance(node, c_ast.UnaryOp) and node.op == "!":
        return UnaryOp(op="!", operand=_lower_expr(node.expr, context))
    if isinstance(node, c_ast.TernaryOp):
        return TernaryOp(
            condition=_lower_expr(node.cond, context),
            then_expr=_lower_expr(node.iftrue, context),
            else_expr=_lower_expr(node.iffalse, context),
        )
    if isinstance(node, c_ast.FuncCall):
        lowered = _lower_func_call_expr(node, context)
        if lowered.prefix_statements or lowered.suffix_statements:
            _raise_unsupported(node, "function calls with side effects are only supported in expression lowering")
        return lowered.expr
    if isinstance(node, c_ast.ExprList):
        if not node.exprs:
            _raise_unsupported(node, "empty comma expressions are not supported")
        return _lower_expr(node.exprs[-1], context)
    if isinstance(node, c_ast.UnaryOp) and node.op in {"p++", "p--", "++", "--"}:
        _raise_unsupported(node, "increment and decrement are only supported as standalone statements or for-updates")
    if isinstance(node, c_ast.Cast):
        if _is_numeric_cast_type(node.to_type):
            return _lower_expr(node.expr, context)
        _raise_unsupported(
            node,
            "only casts to int, unsigned int, unsigned char, unsigned short, unsigned long, float, double, char, short, and long are supported",
        )
    if isinstance(node, c_ast.UnaryOp) and node.op == "sizeof":
        return _lower_sizeof(node)
    if isinstance(node, c_ast.CompoundLiteral):
        if node.init and node.init.exprs and len(node.init.exprs) == 1:
            return _lower_expr(node.init.exprs[0], context)
        _raise_unsupported(node, "only single-value compound literals are supported in simple expressions")
    _raise_unsupported(node, f"unsupported expression node: {type(node).__name__}")


def _lower_expr_with_effects(node: c_ast.Node, context: _LoweringContext) -> _LoweredExpr:
    if isinstance(node, c_ast.ID):
        if node.name in context._const_values:
            return _LoweredExpr((), IntConst(context._const_values[node.name]))
        return _LoweredExpr((), Var(context.resolve(node.name, node)))
    if isinstance(node, c_ast.ArrayRef):
        return _lower_array_read_expr_with_effects(node, context)
    if isinstance(node, c_ast.StructRef):
        return _LoweredExpr((), Var(_resolve_struct_ref_name(node, context)))
    if isinstance(node, c_ast.UnaryOp) and node.op == "*":
        if isinstance(node.expr, c_ast.ID) and context.is_dynamic_pointer(node.expr.name):
            return _lower_dynamic_deref_read(node.expr.name, node, context)
        return _LoweredExpr((), Var(_resolve_deref_target(node, context)))
    if isinstance(node, c_ast.Constant) and node.type == "int":
        return _LoweredExpr((), IntConst(int(node.value, 0)))
    if isinstance(node, c_ast.Constant) and node.type.startswith("unsigned "):
        return _LoweredExpr((), IntConst(_parse_unsigned_constant(node)))
    if isinstance(node, c_ast.Constant) and node.type == "double":
        return _LoweredExpr((), FloatConst(float(node.value)))
    if isinstance(node, c_ast.UnaryOp) and node.op == "-":
        operand = _lower_expr_with_effects(node.expr, context)
        return _LoweredExpr(
            prefix_statements=operand.prefix_statements,
            expr=BinOp(op="-", left=IntConst(0), right=operand.expr),
            suffix_statements=operand.suffix_statements,
            effect_target=operand.effect_target,
        )
    if isinstance(node, c_ast.UnaryOp) and node.op == "+":
        return _lower_expr_with_effects(node.expr, context)
    if isinstance(node, c_ast.UnaryOp) and node.op == "~":
        operand = _lower_expr_with_effects(node.expr, context)
        return _LoweredExpr(
            prefix_statements=operand.prefix_statements,
            expr=UnaryOp(op="~", operand=operand.expr),
            suffix_statements=operand.suffix_statements,
            effect_target=operand.effect_target,
        )
    if isinstance(node, c_ast.UnaryOp) and node.op == "!":
        operand = _lower_expr_with_effects(node.expr, context)
        return _LoweredExpr(
            prefix_statements=operand.prefix_statements,
            expr=UnaryOp(op="!", operand=operand.expr),
            suffix_statements=operand.suffix_statements,
            effect_target=operand.effect_target,
        )
    if isinstance(node, c_ast.UnaryOp) and node.op in {"++", "--"}:
        return _lower_prefix_update_expr(node, context)
    if isinstance(node, c_ast.UnaryOp) and node.op in {"p++", "p--"}:
        return _lower_postfix_update_expr(node, context)
    if (
        isinstance(node, c_ast.BinaryOp)
        and node.op == "-"
        and isinstance(node.left, c_ast.ID)
        and isinstance(node.right, c_ast.ID)
        and context.is_pointer(node.left.name)
        and context.is_pointer(node.right.name)
    ):
        return _LoweredExpr((), _lower_pointer_subtraction(node, context))
    if isinstance(node, c_ast.BinaryOp) and node.op in _ARITH_BINOPS:
        return _combine_unsequenced_binary(node, context, node.op)
    if isinstance(node, c_ast.BinaryOp) and node.op in {"==", "!=", "<", "<=", ">", ">="}:
        combined = _combine_unsequenced_binary(node, context, node.op)
        return _LoweredExpr(
            prefix_statements=combined.prefix_statements,
            expr=Compare(op=node.op, left=combined.expr.left, right=combined.expr.right),
            suffix_statements=combined.suffix_statements,
            effect_target=combined.effect_target,
        )
    if isinstance(node, c_ast.BinaryOp) and node.op in {"&&", "||"}:
        left = _lower_expr_with_effects(node.left, context)
        right = _lower_expr_with_effects(node.right, context)
        if left.suffix_statements or right.suffix_statements:
            _raise_unsupported(node, "post-increment and post-decrement are not supported in short-circuit expressions")
        if right.effect_target is not None:
            _raise_unsupported(
                node.right,
                f"side-effecting expressions are only supported in the left operand of {node.op}",
            )
        return _LoweredExpr(
            prefix_statements=left.prefix_statements,
            expr=BinOp(op=node.op, left=left.expr, right=right.expr),
            effect_target=left.effect_target,
        )
    if isinstance(node, c_ast.TernaryOp):
        condition = _lower_expr_with_effects(node.cond, context)
        then_expr = _lower_expr_with_effects(node.iftrue, context)
        else_expr = _lower_expr_with_effects(node.iffalse, context)
        condition_setup = condition.prefix_statements
        condition_expr = condition.expr
        if condition.suffix_statements:
            temp_name = context.allocate_temp("__rcc_expr_tmp", node.cond)
            temp_assign = Assign(target=temp_name, value=condition.expr, mode=AssignMode.SET, coord=_coord_str(node.cond))
            condition_setup = condition_setup + (temp_assign,) + condition.suffix_statements
            condition_expr = Var(temp_name)
        if (
            then_expr.prefix_statements
            or then_expr.suffix_statements
            or else_expr.prefix_statements
            or else_expr.suffix_statements
        ):
            result_name = context.allocate_temp("__rcc_expr_tmp", node)
            then_block = Block(
                then_expr.prefix_statements
                + (
                    Assign(
                        target=result_name,
                        value=then_expr.expr,
                        mode=AssignMode.SET,
                        coord=_coord_str(node.iftrue),
                    ),
                )
                + then_expr.suffix_statements
            )
            else_block = Block(
                else_expr.prefix_statements
                + (
                    Assign(
                        target=result_name,
                        value=else_expr.expr,
                        mode=AssignMode.SET,
                        coord=_coord_str(node.iffalse),
                    ),
                )
                + else_expr.suffix_statements
            )
            return _LoweredExpr(
                prefix_statements=condition_setup
                + (
                    If(
                        condition=_normalize_condition_expr(condition_expr),
                        then_block=then_block,
                        else_block=else_block,
                        coord=_coord_str(node),
                    ),
                ),
                expr=Var(result_name),
            )
        return _LoweredExpr(
            prefix_statements=condition_setup,
            expr=TernaryOp(
                condition=condition_expr,
                then_expr=then_expr.expr,
                else_expr=else_expr.expr,
            ),
            effect_target=condition.effect_target,
        )
    if isinstance(node, c_ast.FuncCall):
        return _lower_func_call_expr(node, context)
    if isinstance(node, c_ast.ExprList):
        if not node.exprs:
            _raise_unsupported(node, "empty comma expressions are not supported")
        prefix_statements: tuple = ()
        for expr in node.exprs[:-1]:
            lowered = (
                _lower_assignment_effect(expr, context, allow_rhs_suffix=True)
                if isinstance(expr, c_ast.Assignment)
                else _lower_expr_with_effects(expr, context)
            )
            prefix_statements = prefix_statements + lowered.prefix_statements + lowered.suffix_statements
        last = _lower_expr_with_effects(node.exprs[-1], context)
        return _LoweredExpr(
            prefix_statements=prefix_statements + last.prefix_statements,
            expr=last.expr,
            suffix_statements=last.suffix_statements,
            effect_target=last.effect_target,
        )
    if isinstance(node, c_ast.Assignment):
        return _lower_assignment_effect(node, context)
    if isinstance(node, c_ast.Cast):
        if _is_numeric_cast_type(node.to_type):
            return _lower_expr_with_effects(node.expr, context)
        _raise_unsupported(
            node,
            "only casts to int, unsigned int, unsigned char, unsigned short, unsigned long, float, double, char, short, and long are supported",
        )
    if isinstance(node, c_ast.UnaryOp) and node.op == "sizeof":
        return _LoweredExpr((), _lower_sizeof(node))
    if isinstance(node, c_ast.CompoundLiteral):
        if node.init and node.init.exprs and len(node.init.exprs) == 1:
            return _lower_expr_with_effects(node.init.exprs[0], context)
        _raise_unsupported(node, "only single-value compound literals are supported")
    _raise_unsupported(node, f"unsupported expression node: {type(node).__name__}")


def _lower_prefix_update_expr(node: c_ast.UnaryOp, context: _LoweringContext) -> _LoweredExpr:
    target_name = _resolve_lvalue_name(node.expr, context)
    if target_name is None:
        _raise_unsupported(node, "expression increment/decrement target must be a simple variable")
    if node.op == "++":
        update_stmt = Assign(
            target=target_name,
            value=IntConst(1),
            mode=AssignMode.UPDATE_ADD,
            coord=_coord_str(node),
        )
    elif node.op == "--":
        update_stmt = Assign(
            target=target_name,
            value=IntConst(1),
            mode=AssignMode.UPDATE_SUB,
            coord=_coord_str(node),
        )
    else:
        raise AssertionError(f"unexpected prefix update operator: {node.op}")
    return _LoweredExpr(prefix_statements=(update_stmt,), expr=Var(target_name), effect_target=target_name)


def _lower_postfix_update_expr(node: c_ast.UnaryOp, context: _LoweringContext) -> _LoweredExpr:
    target_name = _resolve_lvalue_name(node.expr, context)
    if target_name is None:
        _raise_unsupported(node, "expression increment/decrement target must be a simple variable")
    if node.op == "p++":
        update_stmt = Assign(
            target=target_name,
            value=IntConst(1),
            mode=AssignMode.UPDATE_ADD,
            coord=_coord_str(node),
        )
    elif node.op == "p--":
        update_stmt = Assign(
            target=target_name,
            value=IntConst(1),
            mode=AssignMode.UPDATE_SUB,
            coord=_coord_str(node),
        )
    else:
        raise AssertionError(f"unexpected postfix update operator: {node.op}")
    return _LoweredExpr(expr=Var(target_name), suffix_statements=(update_stmt,), effect_target=target_name, prefix_statements=())


def _lower_dynamic_deref_write(node: c_ast.Assignment, context: _LoweringContext) -> Block:
    assert isinstance(node.lvalue, c_ast.UnaryOp) and node.lvalue.op == "*"
    assert isinstance(node.lvalue.expr, c_ast.ID)
    ptr_name = node.lvalue.expr.name
    dyn = context.resolve_dynamic_pointer(ptr_name, node)
    lowered_rhs = _lower_expr_with_effects(node.rvalue, context)
    if lowered_rhs.effect_target in dyn.elements:
        _raise_unsupported(node.rvalue, "expression must not update the assignment target in this prototype")
    rhs_name = context.allocate_temp("__rcc_expr_tmp", node.rvalue)
    statements: list = list(lowered_rhs.prefix_statements)
    statements.append(Assign(target=rhs_name, value=lowered_rhs.expr, mode=AssignMode.SET, coord=_coord_str(node.rvalue)))
    for index, target_name in enumerate(dyn.elements):
        assignment = _classify_assignment(
            target_name,
            _assignment_result_expr(node.op, target_name, Var(rhs_name), node),
            coord=_coord_str(node),
        )
        statements.append(
            If(
                condition=Compare(op="==", left=Var(dyn.index_var), right=IntConst(index)),
                then_block=Block((assignment,)),
                else_block=Block(()),
                coord=_coord_str(node),
            )
        )
    statements.extend(lowered_rhs.suffix_statements)
    return Block(tuple(statements))


def _lower_dynamic_deref_read(ptr_name: str, node: c_ast.Node, context: _LoweringContext) -> _LoweredExpr:
    dyn = context.resolve_dynamic_pointer(ptr_name, node)
    value_name = context.allocate_temp("__rcc_deref_tmp", node)
    statements: tuple = (
        Assign(target=value_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(node)),
    )
    for index, target_name in enumerate(dyn.elements):
        statements += (
            If(
                condition=Compare(op="==", left=Var(dyn.index_var), right=IntConst(index)),
                then_block=Block(
                    (
                        Assign(target=value_name, value=Var(target_name), mode=AssignMode.SET, coord=_coord_str(node)),
                    )
                ),
                else_block=Block(()),
                coord=_coord_str(node),
            ),
        )
    return _LoweredExpr(prefix_statements=statements, expr=Var(value_name))


def _lower_dynamic_flat_index(
    node: c_ast.ArrayRef, context: _LoweringContext
) -> _LoweredExpr:
    """Lower a (possibly multi-dimensional) dynamic array index to a flat index expression."""
    array_name, index_nodes = _unwrap_array_ref(node)
    dims = context.array_dimensions.get(array_name)
    if dims is None:
        # 1D array — single index
        return _lower_expr_with_effects(index_nodes[0], context)
    # Multi-dimensional: flat = i0*stride0 + i1*stride1 + ... + i(n-1)
    strides = _row_major_strides(dims)
    # Build flat index expression
    lowered_parts: list[_LoweredExpr] = [_lower_expr_with_effects(idx, context) for idx in index_nodes]
    prefix: list[Stmt] = []
    suffix: list[Stmt] = []
    terms: list[Expr] = []
    effect_target = None
    for part, stride in zip(lowered_parts, strides):
        prefix.extend(part.prefix_statements)
        suffix.extend(part.suffix_statements)
        if part.effect_target is not None:
            effect_target = part.effect_target
        if stride == 1:
            terms.append(part.expr)
        else:
            terms.append(BinOp(op="*", left=part.expr, right=IntConst(stride)))
    # Sum all terms
    flat_expr = terms[0]
    for term in terms[1:]:
        flat_expr = BinOp(op="+", left=flat_expr, right=term)
    return _LoweredExpr(
        prefix_statements=tuple(prefix),
        expr=flat_expr,
        suffix_statements=tuple(suffix),
        effect_target=effect_target,
    )


def _lower_dynamic_array_ref_expr(node: c_ast.ArrayRef, context: _LoweringContext) -> _LoweredExpr:
    names = _array_ref_names(node, context)
    lowered_index = _lower_dynamic_flat_index(node, context)
    index_name = context.allocate_temp("__rcc_expr_tmp", node.subscript)
    value_name = context.allocate_temp("__rcc_expr_tmp", node)
    statements: tuple = lowered_index.prefix_statements + (
        Assign(target=index_name, value=lowered_index.expr, mode=AssignMode.SET, coord=_coord_str(node.subscript)),
        Assign(target=value_name, value=IntConst(0), mode=AssignMode.SET, coord=_coord_str(node)),
    )
    for index, target_name in enumerate(names):
        statements += (
            If(
                condition=Compare(op="==", left=Var(index_name), right=IntConst(index)),
                then_block=Block(
                    (
                        Assign(target=value_name, value=Var(target_name), mode=AssignMode.SET, coord=_coord_str(node)),
                    )
                ),
                else_block=Block(()),
                coord=_coord_str(node),
            ),
        )
    return _LoweredExpr(
        prefix_statements=statements,
        expr=Var(value_name),
        suffix_statements=lowered_index.suffix_statements,
        effect_target=lowered_index.effect_target,
    )


def _stage_indexed_assignment_operands(
    *,
    node: c_ast.Assignment,
    lowered_index: _LoweredExpr,
    lowered_rhs: _LoweredExpr,
    context: _LoweringContext,
) -> tuple[str, str, list]:
    if lowered_index.effect_target is not None and lowered_rhs.effect_target is not None:
        _raise_unsupported(node, "only one side-effecting subexpression is supported in this expression context")
    if lowered_index.effect_target is not None and _contains_var(lowered_rhs.expr, lowered_index.effect_target):
        _raise_unsupported(
            node,
            "side-effecting expressions are only supported when the updated variable is not read elsewhere in the same expression",
        )
    if lowered_rhs.effect_target is not None and _contains_var(lowered_index.expr, lowered_rhs.effect_target):
        _raise_unsupported(
            node,
            "side-effecting expressions are only supported when the updated variable is not read elsewhere in the same expression",
        )
    index_name = context.allocate_temp("__rcc_expr_tmp", node.lvalue)
    rhs_name = context.allocate_temp("__rcc_expr_tmp", node.rvalue)
    statements: list = list(lowered_index.prefix_statements)
    statements.append(Assign(target=index_name, value=lowered_index.expr, mode=AssignMode.SET, coord=_coord_str(node.lvalue)))
    statements.extend(lowered_index.suffix_statements)
    statements.extend(lowered_rhs.prefix_statements)
    statements.append(Assign(target=rhs_name, value=lowered_rhs.expr, mode=AssignMode.SET, coord=_coord_str(node.rvalue)))
    return index_name, rhs_name, statements


def _lower_dynamic_array_assignment(node: c_ast.Assignment, context: _LoweringContext) -> Block:
    assert isinstance(node.lvalue, c_ast.ArrayRef)
    names = _array_ref_names(node.lvalue, context)
    lowered_index = _lower_dynamic_flat_index(node.lvalue, context)
    lowered_rhs = _lower_expr_with_effects(node.rvalue, context)
    if lowered_rhs.effect_target in names:
        _raise_unsupported(node.rvalue, "expression must not update the assignment target in this prototype")
    index_name, rhs_name, statements = _stage_indexed_assignment_operands(
        node=node,
        lowered_index=lowered_index,
        lowered_rhs=lowered_rhs,
        context=context,
    )
    for index, target_name in enumerate(names):
        assignment = _classify_assignment(
            target_name,
            _assignment_result_expr(node.op, target_name, Var(rhs_name), node),
            coord=_coord_str(node),
        )
        statements.append(
            If(
                condition=Compare(op="==", left=Var(index_name), right=IntConst(index)),
                then_block=Block(
                    (
                        assignment,
                    )
                ),
                else_block=Block(()),
                coord=_coord_str(node),
            )
        )
    statements.extend(lowered_rhs.suffix_statements)
    return Block(tuple(statements))


def _lower_vla_assignment(node: c_ast.Assignment, context: _LoweringContext) -> Block:
    assert isinstance(node.lvalue, c_ast.ArrayRef)
    internal_name, index_node = _resolve_vla_array_ref(node.lvalue, context)
    lowered_index = _lower_expr_with_effects(index_node, context)
    lowered_rhs = _lower_expr_with_effects(node.rvalue, context)
    index_name, rhs_name, statements = _stage_indexed_assignment_operands(
        node=node,
        lowered_index=lowered_index,
        lowered_rhs=lowered_rhs,
        context=context,
    )
    statements.append(
        ArrayAssign(
            array_name=internal_name,
            index=Var(index_name),
            value=_assignment_result_expr(node.op, ArrayRead(internal_name, Var(index_name)), Var(rhs_name), node),
            mode=AssignMode.SET,
            coord=_coord_str(node),
        )
    )
    statements.extend(lowered_rhs.suffix_statements)
    return Block(tuple(statements))


def _lower_assignment_effect(
    node: c_ast.Assignment,
    context: _LoweringContext,
    *,
    allow_rhs_suffix: bool = False,
) -> _LoweredExpr:
    target_name = _resolve_lvalue_name(node.lvalue, context)
    if target_name is None:
        _raise_unsupported(node, "assignment target must be a simple variable")
    lowered_rhs = _lower_expr_with_effects(node.rvalue, context)
    if lowered_rhs.suffix_statements and not allow_rhs_suffix:
        _raise_unsupported(node.rvalue, "post-increment and post-decrement are not supported inside assignment expressions")
    if lowered_rhs.effect_target == target_name:
        _raise_unsupported(node.rvalue, "expression must not update the assignment target in this prototype")
    assignment = _classify_assignment(
        target_name,
        _assignment_result_expr(node.op, target_name, lowered_rhs.expr, node),
        coord=_coord_str(node),
    )
    return _LoweredExpr(
        prefix_statements=lowered_rhs.prefix_statements + (assignment,),
        suffix_statements=lowered_rhs.suffix_statements,
        expr=Var(target_name),
        effect_target=target_name,
    )


def _assignment_result_expr(op: str, target_name: str | Expr, rhs: Expr, node: c_ast.Node | None) -> Expr:
    target_expr = Var(target_name) if isinstance(target_name, str) else target_name
    if op == "=":
        return rhs
    if op == "+=":
        return BinOp("+", target_expr, rhs)
    if op == "-=":
        return BinOp("-", target_expr, rhs)
    if op == "*=":
        return BinOp("*", target_expr, rhs)
    if op == "/=":
        return BinOp("/", target_expr, rhs)
    if op == "%=":
        return BinOp("%", target_expr, rhs)
    if op == "&=":
        return BinOp("&", target_expr, rhs)
    if op == "|=":
        return BinOp("|", target_expr, rhs)
    if op == "<<=":
        return BinOp("<<", target_expr, rhs)
    if op == ">>=":
        return BinOp(">>", target_expr, rhs)
    if op == "^=":
        return BinOp("^", target_expr, rhs)
    _raise_unsupported(node, f"assignment operator {op!r} is not supported")


def _combine_unsequenced_binary(node: c_ast.BinaryOp, context: _LoweringContext, op: str) -> _LoweredExpr:
    left = _lower_expr_with_effects(node.left, context)
    right = _lower_expr_with_effects(node.right, context)
    if left.effect_target is not None and right.effect_target is not None:
        _raise_unsupported(node, "only one side-effecting subexpression is supported in this expression context")
    if left.effect_target is not None and _contains_var(right.expr, left.effect_target):
        _raise_unsupported(
            node,
            "side-effecting expressions are only supported when the updated variable is not read elsewhere in the same expression",
        )
    if right.effect_target is not None and _contains_var(left.expr, right.effect_target):
        _raise_unsupported(
            node,
            "side-effecting expressions are only supported when the updated variable is not read elsewhere in the same expression",
        )
    return _LoweredExpr(
        prefix_statements=left.prefix_statements + right.prefix_statements,
        expr=BinOp(op=op, left=left.expr, right=right.expr),
        suffix_statements=left.suffix_statements + right.suffix_statements,
        effect_target=left.effect_target or right.effect_target,
    )


def _normalize_condition_expr(expr: Expr) -> Expr:
    if isinstance(expr, BinOp) and expr.op in {"&&", "||"}:
        return BinOp(op=expr.op, left=_normalize_condition_expr(expr.left), right=_normalize_condition_expr(expr.right))
    if isinstance(expr, UnaryOp) and expr.op == "!":
        return UnaryOp(op="!", operand=_normalize_condition_expr(expr.operand))
    if isinstance(expr, Compare):
        return expr
    return Compare(op="!=", left=expr, right=IntConst(0))


def _expand_stmt(stmt) -> list:
    if isinstance(stmt, Block):
        return list(stmt.statements)
    return [stmt]


def _classify_assignment(target: str, expr: Expr, *, coord: str | None = None) -> Assign:
    if isinstance(expr, BinOp) and expr.op == "+":
        if isinstance(expr.left, Var) and expr.left.name == target and not _contains_var(expr.right, target):
            return Assign(target=target, value=expr.right, mode=AssignMode.UPDATE_ADD, coord=coord)
        if isinstance(expr.right, Var) and expr.right.name == target and not _contains_var(expr.left, target):
            return Assign(target=target, value=expr.left, mode=AssignMode.UPDATE_ADD, coord=coord)
    if (
        isinstance(expr, BinOp)
        and expr.op == "-"
        and isinstance(expr.left, Var)
        and expr.left.name == target
        and not _contains_var(expr.right, target)
    ):
        return Assign(target=target, value=expr.right, mode=AssignMode.UPDATE_SUB, coord=coord)
    if (
        isinstance(expr, BinOp)
        and expr.op == "^"
        and isinstance(expr.left, Var)
        and expr.left.name == target
        and not _contains_var(expr.right, target)
    ):
        return Assign(target=target, value=expr.right, mode=AssignMode.UPDATE_XOR, coord=coord)
    return Assign(target=target, value=expr, mode=AssignMode.SET, coord=coord)


def _contains_var(expr: Expr, name: str) -> bool:
    if isinstance(expr, Var):
        return expr.name == name
    if isinstance(expr, IntConst):
        return False
    if isinstance(expr, FloatConst):
        return False
    if isinstance(expr, ArrayRead):
        return _contains_var(expr.index, name)
    if isinstance(expr, UnaryOp):
        return _contains_var(expr.operand, name)
    if isinstance(expr, TernaryOp):
        return (
            _contains_var(expr.condition, name)
            or _contains_var(expr.then_expr, name)
            or _contains_var(expr.else_expr, name)
        )
    if isinstance(expr, BinOp):
        return _contains_var(expr.left, name) or _contains_var(expr.right, name)
    if isinstance(expr, Compare):
        return _contains_var(expr.left, name) or _contains_var(expr.right, name)
    raise AssertionError(f"unexpected expression type: {type(expr).__name__}")


def _global_const_env(context: _LoweringContext) -> dict[str, int | float]:
    env: dict[str, int | float] = {}
    for decl in context.variable_decls:
        if decl.role is not VariableRole.GLOBAL:
            continue
        env[decl.name] = 0 if decl.initial_value is None else decl.initial_value
    return env


def _evaluate_const_expr(expr: Expr, node: c_ast.Node | None, *, const_env: dict[str, int | float] | None = None) -> int | float:
    if isinstance(expr, Var):
        if const_env is not None and expr.name in const_env:
            return const_env[expr.name]
        _raise_validation(node, "global initializers must be constant expressions without undeclared variables")
    if isinstance(expr, IntConst):
        return expr.value
    if isinstance(expr, FloatConst):
        return expr.value
    if isinstance(expr, UnaryOp):
        if expr.op == "!":
            return int(not bool(_evaluate_const_expr(expr.operand, node, const_env=const_env)))
        if expr.op == "~":
            return ~_evaluate_const_expr(expr.operand, node, const_env=const_env)
        raise AssertionError(f"unexpected unary operator: {expr.op}")
    if isinstance(expr, TernaryOp):
        if bool(_evaluate_const_expr(expr.condition, node, const_env=const_env)):
            return _evaluate_const_expr(expr.then_expr, node, const_env=const_env)
        return _evaluate_const_expr(expr.else_expr, node, const_env=const_env)
    if isinstance(expr, Compare):
        left = _evaluate_const_expr(expr.left, node, const_env=const_env)
        right = _evaluate_const_expr(expr.right, node, const_env=const_env)
        if expr.op == "==":
            return int(left == right)
        if expr.op == "!=":
            return int(left != right)
        if expr.op == "<":
            return int(left < right)
        if expr.op == "<=":
            return int(left <= right)
        if expr.op == ">":
            return int(left > right)
        if expr.op == ">=":
            return int(left >= right)
        raise AssertionError(f"unexpected compare operator: {expr.op}")
    if isinstance(expr, BinOp):
        if expr.op == "&&":
            left = _evaluate_const_expr(expr.left, node, const_env=const_env)
            if not bool(left):
                return 0
            return int(bool(_evaluate_const_expr(expr.right, node, const_env=const_env)))
        if expr.op == "||":
            left = _evaluate_const_expr(expr.left, node, const_env=const_env)
            if bool(left):
                return 1
            return int(bool(_evaluate_const_expr(expr.right, node, const_env=const_env)))
        left = _evaluate_const_expr(expr.left, node, const_env=const_env)
        right = _evaluate_const_expr(expr.right, node, const_env=const_env)
        if expr.op == "+":
            return left + right
        if expr.op == "-":
            return left - right
        if expr.op == "*":
            return left * right
        if expr.op == "/":
            if isinstance(left, float) or isinstance(right, float):
                return left / right
            return _c_int_div(left, right)
        if expr.op == "%":
            return _c_int_mod(left, right)
        if expr.op == "&":
            return left & right
        if expr.op == "|":
            return left | right
        if expr.op == "^":
            return left ^ right
        if expr.op == "<<":
            return left << right
        if expr.op == ">>":
            return left >> right
        raise AssertionError(f"unexpected binary operator: {expr.op}")
    raise AssertionError(f"unexpected expression type: {type(expr).__name__}")


def _validate_scalar_decl(decl: c_ast.Decl, type_aliases: dict[str, list[str]] | None = None) -> ScalarType:
    if not (
        isinstance(decl.type, c_ast.TypeDecl)
        and isinstance(decl.type.type, c_ast.IdentifierType)
    ):
        _raise_unsupported(
            decl,
            "only int, unsigned int, unsigned char, unsigned short, unsigned long, float, double, char, short, and long variable declarations are supported",
        )
    names = decl.type.type.names
    if type_aliases and len(names) == 1 and names[0] in type_aliases:
        names = type_aliases[names[0]]
    if names == ["int"]:
        return ScalarType.INT
    if names == ["unsigned", "int"]:
        return ScalarType.UNSIGNED_INT
    if names == ["unsigned", "char"]:
        return ScalarType.UNSIGNED_CHAR
    if names == ["unsigned", "short"] or names == ["unsigned", "short", "int"]:
        return ScalarType.UNSIGNED_SHORT
    if names == ["unsigned", "long"] or names == ["unsigned", "long", "int"]:
        return ScalarType.UNSIGNED_LONG
    if names == ["float"]:
        return ScalarType.FLOAT
    if names == ["double"]:
        return ScalarType.DOUBLE
    if names == ["char"]:
        return ScalarType.CHAR
    if names == ["short"] or names == ["short", "int"]:
        return ScalarType.SHORT
    if names == ["long"] or names == ["long", "int"]:
        return ScalarType.LONG
    _raise_unsupported(
        decl,
        "only int, unsigned int, unsigned char, unsigned short, unsigned long, float, double, char, short, and long variable declarations are supported",
    )


def _validate_plain_int_decl(decl: c_ast.Decl) -> None:
    if not (
        isinstance(decl.type, c_ast.TypeDecl)
        and isinstance(decl.type.type, c_ast.IdentifierType)
        and decl.type.type.names == ["int"]
    ):
        _raise_unsupported(decl, "only int variable declarations are supported")


def _validate_supported_scalar_decl(decl: c_ast.Decl) -> ScalarType:
    return _validate_scalar_decl(decl)


def _array_decl_scalar_type(decl: c_ast.Decl) -> ScalarType:
    # Walk through nested ArrayDecl to find the innermost TypeDecl
    inner = decl.type
    while isinstance(inner, c_ast.ArrayDecl):
        inner = inner.type
    if not (isinstance(inner, c_ast.TypeDecl) and isinstance(inner.type, c_ast.IdentifierType)):
        _raise_unsupported(
            decl,
            "only int, unsigned int, unsigned char, unsigned short, unsigned long, and float array declarations are supported",
        )
    names = inner.type.names
    if names == ["int"]:
        return ScalarType.INT
    if names == ["unsigned", "int"]:
        return ScalarType.UNSIGNED_INT
    if names == ["unsigned", "char"]:
        return ScalarType.UNSIGNED_CHAR
    if names == ["unsigned", "short"] or names == ["unsigned", "short", "int"]:
        return ScalarType.UNSIGNED_SHORT
    if names == ["unsigned", "long"] or names == ["unsigned", "long", "int"]:
        return ScalarType.UNSIGNED_LONG
    if names == ["float"]:
        return ScalarType.FLOAT
    _raise_unsupported(
        decl,
        "only int, unsigned int, unsigned char, unsigned short, unsigned long, and float array declarations are supported",
    )


def _is_supported_scalar_array_decl(decl: c_ast.Decl) -> bool:
    if not isinstance(decl.type, c_ast.ArrayDecl):
        return False
    inner = decl.type
    while isinstance(inner, c_ast.ArrayDecl):
        inner = inner.type
    return (
        isinstance(inner, c_ast.TypeDecl)
        and isinstance(inner.type, c_ast.IdentifierType)
        and inner.type.names in (
            ["int"],
            ["unsigned", "int"],
            ["unsigned", "char"],
            ["unsigned", "short"],
            ["unsigned", "short", "int"],
            ["unsigned", "long"],
            ["unsigned", "long", "int"],
            ["float"],
        )
    )


def _is_supported_vla_decl(decl: c_ast.Decl) -> bool:
    return (
        isinstance(decl.type, c_ast.ArrayDecl)
        and not isinstance(decl.type.dim, c_ast.Constant)
        and not isinstance(decl.type.type, c_ast.ArrayDecl)
        and _array_decl_scalar_type(decl) in {
            ScalarType.INT,
            ScalarType.UNSIGNED_INT,
            ScalarType.UNSIGNED_CHAR,
            ScalarType.UNSIGNED_SHORT,
            ScalarType.UNSIGNED_LONG,
            ScalarType.FLOAT,
        }
    )


def _is_vla_decl(decl: c_ast.Decl) -> bool:
    inner = decl.type
    saw_dynamic_dim = False
    while isinstance(inner, c_ast.ArrayDecl):
        if not isinstance(inner.dim, c_ast.Constant):
            saw_dynamic_dim = True
        inner = inner.type
    return saw_dynamic_dim


def _validate_vla_decl_shape(decl: c_ast.Decl) -> None:
    if _is_vla_decl(decl) and not _is_supported_vla_decl(decl):
        _raise_unsupported(decl, "variable-length arrays are only supported for 1-dimensional declarations")


def _declare_vla(
    decl: c_ast.Decl,
    context: _LoweringContext,
    *,
    size_name: str,
) -> ArrayDecl:
    assert isinstance(decl.type, c_ast.ArrayDecl)
    name = context.declare_vla(decl.name, decl)
    return ArrayDecl(name=name, size=Var(size_name), scalar_type=_array_decl_scalar_type(decl), coord=_coord_str(decl))


def _is_struct_array_decl(decl: c_ast.Decl) -> bool:
    """Check if decl is an array of struct, e.g. struct Pair a[3]."""
    if not isinstance(decl.type, c_ast.ArrayDecl):
        return False
    inner = decl.type
    while isinstance(inner, c_ast.ArrayDecl):
        inner = inner.type
    return (
        isinstance(inner, c_ast.TypeDecl)
        and isinstance(inner.type, c_ast.Struct)
        and inner.type.name is not None
    )


def _struct_array_struct_name(decl: c_ast.Decl) -> str:
    """Extract the struct type name from an array-of-struct declaration."""
    inner = decl.type
    while isinstance(inner, c_ast.ArrayDecl):
        inner = inner.type
    assert isinstance(inner, c_ast.TypeDecl) and isinstance(inner.type, c_ast.Struct)
    return inner.type.name


def _declare_struct_array(
    decl: c_ast.Decl, context: _LoweringContext, role: VariableRole
) -> None:
    """Declare an array of structs by creating per-element struct variables."""
    dims = _extract_array_dimensions(decl)
    total_size = 1
    for d in dims:
        total_size *= d
    struct_name = _struct_array_struct_name(decl)
    # Register element names in array scope for ArrayRef resolution
    element_names: list[str] = []
    for i in range(total_size):
        elem_name = f"{decl.name}__{i}"
        element_names.append(elem_name)
        context.declare_struct(elem_name, struct_name, role, decl)
    # Also register as an array so a[i] resolves to the element name
    array_scope = context.array_scopes[-1]
    array_scope[decl.name] = tuple(element_names)
    if len(dims) > 1:
        context.array_dimensions[decl.name] = dims


def _is_struct_definition_decl(decl: c_ast.Decl) -> bool:
    return isinstance(decl.type, c_ast.Struct) and decl.name is None and decl.type.name is not None


def _is_struct_var_decl(decl: c_ast.Decl) -> bool:
    return (
        isinstance(decl.type, c_ast.TypeDecl)
        and isinstance(decl.type.type, c_ast.Struct)
        and decl.type.type.name is not None
    )


def _pointer_decl_scalar_type(decl: c_ast.Decl) -> ScalarType:
    if not (
        isinstance(decl.type, c_ast.PtrDecl)
        and isinstance(decl.type.type, c_ast.TypeDecl)
        and isinstance(decl.type.type.type, c_ast.IdentifierType)
    ):
        _raise_unsupported(
            decl,
            "only int, unsigned int, unsigned char, unsigned short, unsigned long, and float pointer declarations are supported",
        )
    names = decl.type.type.type.names
    if names == ["int"]:
        return ScalarType.INT
    if names == ["unsigned", "int"]:
        return ScalarType.UNSIGNED_INT
    if names == ["unsigned", "char"]:
        return ScalarType.UNSIGNED_CHAR
    if names == ["unsigned", "short"] or names == ["unsigned", "short", "int"]:
        return ScalarType.UNSIGNED_SHORT
    if names == ["unsigned", "long"] or names == ["unsigned", "long", "int"]:
        return ScalarType.UNSIGNED_LONG
    if names == ["float"]:
        return ScalarType.FLOAT
    _raise_unsupported(
        decl,
        "only int, unsigned int, unsigned char, unsigned short, unsigned long, and float pointer declarations are supported",
    )


def _pointer_base_type_names(decl: c_ast.Decl) -> list[str] | None:
    inner = decl.type
    while isinstance(inner, c_ast.PtrDecl):
        inner = inner.type
    if isinstance(inner, c_ast.TypeDecl) and isinstance(inner.type, c_ast.IdentifierType):
        return inner.type.names
    return None


def _is_supported_scalar_pointer_decl(decl: c_ast.Decl) -> bool:
    return (
        isinstance(decl.type, c_ast.PtrDecl)
        and isinstance(decl.type.type, c_ast.TypeDecl)
        and isinstance(decl.type.type.type, c_ast.IdentifierType)
        and decl.type.type.type.names in (
            ["int"],
            ["unsigned", "int"],
            ["unsigned", "char"],
            ["unsigned", "short"],
            ["unsigned", "short", "int"],
            ["unsigned", "long"],
            ["unsigned", "long", "int"],
            ["float"],
        )
    )


def _is_supported_pointer_to_pointer_decl(decl: c_ast.Decl) -> bool:
    return (
        isinstance(decl.type, c_ast.PtrDecl)
        and isinstance(decl.type.type, c_ast.PtrDecl)
        and _pointer_base_type_names(decl) == ["int"]
    )


def _is_supported_pointer_decl(decl: c_ast.Decl) -> bool:
    return _is_supported_scalar_pointer_decl(decl) or _is_supported_pointer_to_pointer_decl(decl)


def _is_numeric_cast_type(typename: c_ast.Typename) -> bool:
    return (
        isinstance(typename.type, c_ast.TypeDecl)
        and isinstance(typename.type.type, c_ast.IdentifierType)
        and typename.type.type.names in (
            ["int"],
            ["unsigned", "int"],
            ["unsigned", "char"],
            ["unsigned", "short"],
            ["unsigned", "short", "int"],
            ["unsigned", "long"],
            ["unsigned", "long", "int"],
            ["float"],
            ["double"],
            ["char"],
            ["short"],
            ["short", "int"],
            ["long"],
            ["long", "int"],
        )
    )


def _is_struct_pointer_decl(decl: c_ast.Decl) -> bool:
    return (
        isinstance(decl.type, c_ast.PtrDecl)
        and isinstance(decl.type.type, c_ast.TypeDecl)
        and isinstance(decl.type.type.type, c_ast.Struct)
        and decl.type.type.type.name is not None
    )


def _register_struct_decl(decl: c_ast.Decl, context: _LoweringContext) -> None:
    assert isinstance(decl.type, c_ast.Struct)
    struct_name = decl.type.name
    assert struct_name is not None
    if struct_name in context.struct_defs:
        raise ValidationError(f"duplicate struct definition: {struct_name}")
    fields = decl.type.decls or []
    field_defs: list[tuple[str, ScalarType | str]] = []
    for field in fields:
        assert field.name is not None
        if _is_struct_var_decl(field):
            # Nested struct field — store the struct type name as a string
            nested_struct_name = field.type.type.name
            assert nested_struct_name is not None
            if nested_struct_name not in context.struct_defs:
                _raise_validation(field, f"use of undeclared struct type: {nested_struct_name}")
            field_defs.append((field.name, nested_struct_name))
        else:
            scalar_type = _validate_supported_scalar_decl(field)
            field_defs.append((field.name, scalar_type))
    context.struct_defs[struct_name] = tuple(field_defs)


def _declare_struct_var(decl: c_ast.Decl, context: _LoweringContext, role: VariableRole) -> None:
    assert isinstance(decl.type, c_ast.TypeDecl)
    assert isinstance(decl.type.type, c_ast.Struct)
    struct_name = decl.type.type.name
    assert struct_name is not None
    context.declare_struct(decl.name, struct_name, role, decl)


def _declare_array(decl: c_ast.Decl, context: _LoweringContext, role: VariableRole) -> tuple[str, ...]:
    assert isinstance(decl.type, c_ast.ArrayDecl)
    dimensions = _extract_array_dimensions(decl)
    total_size = 1
    for d in dimensions:
        total_size *= d
    return context.declare_array(
        decl.name, total_size, role, decl,
        scalar_type=_array_decl_scalar_type(decl),
        dimensions=dimensions,
    )


def _extract_array_dimensions(decl: c_ast.Decl) -> tuple[int, ...]:
    """Extract all dimension sizes from a (possibly nested) ArrayDecl."""
    dims: list[int] = []
    inner = decl.type
    while isinstance(inner, c_ast.ArrayDecl):
        dim = inner.dim
        if not isinstance(dim, c_ast.Constant) or dim.type != "int":
            _raise_unsupported(decl, "array size must be an integer constant")
        size = int(dim.value, 0)
        if size < 0:
            _raise_validation(decl, "array size must be non-negative")
        dims.append(size)
        inner = inner.type
    return tuple(dims)


def _unwrap_array_ref(node: c_ast.ArrayRef) -> tuple[str, list[c_ast.Node]]:
    """Unwrap nested ArrayRef to get (array_name, [subscript0, subscript1, ...])."""
    indices: list[c_ast.Node] = []
    current: c_ast.Node = node
    while isinstance(current, c_ast.ArrayRef):
        indices.append(current.subscript)
        current = current.name
    if not isinstance(current, c_ast.ID):
        _raise_unsupported(node, "array references must target a named array")
    indices.reverse()  # outermost dimension first
    return current.name, indices


def _classify_array_ref(node: c_ast.ArrayRef, context: _LoweringContext) -> _ArrayRefInfo:
    source_name, indices = _unwrap_array_ref(node)
    if context.is_vla(source_name):
        return _ArrayRefInfo(kind="vla", source_name=source_name, indices=tuple(indices))
    if _is_constant_array_index(node):
        return _ArrayRefInfo(kind="static", source_name=source_name, indices=tuple(indices))
    return _ArrayRefInfo(kind="dynamic", source_name=source_name, indices=tuple(indices))


def _resolve_vla_array_ref(
    node: c_ast.ArrayRef,
    context: _LoweringContext,
) -> tuple[str, c_ast.Node]:
    info = _classify_array_ref(node, context)
    if info.kind != "vla":
        raise AssertionError(f"expected VLA array ref, got {info.kind}")
    if len(info.indices) != 1:
        _raise_unsupported(node, "variable-length arrays are only supported for 1-dimensional declarations")
    return context.resolve_vla(info.source_name, node), info.indices[0]


def _resolve_array_ref_name(node: c_ast.ArrayRef, context: _LoweringContext) -> str:
    array_name, indices = _unwrap_array_ref(node)
    for idx in indices:
        if not isinstance(idx, c_ast.Constant) or idx.type != "int":
            _raise_unsupported(node, "array indices must be integer constants")
    int_indices = [int(idx.value, 0) for idx in indices]
    flat_index = _compute_flat_index(array_name, int_indices, context, node)
    return context.resolve_array(array_name, flat_index, node)


def _array_ref_names(node: c_ast.ArrayRef, context: _LoweringContext) -> tuple[str, ...]:
    array_name, _ = _unwrap_array_ref(node)
    return context.resolve_array_names(array_name, node)


def _is_constant_array_index(node: c_ast.ArrayRef) -> bool:
    current: c_ast.Node = node
    while isinstance(current, c_ast.ArrayRef):
        if not (isinstance(current.subscript, c_ast.Constant) and current.subscript.type == "int"):
            return False
        current = current.name
    return True


def _row_major_strides(dims: tuple[int, ...]) -> list[int]:
    """Compute row-major strides for a multi-dimensional array."""
    strides: list[int] = []
    s = 1
    for d in reversed(dims):
        strides.append(s)
        s *= d
    strides.reverse()
    return strides


def _compute_flat_index(
    array_name: str,
    indices: list[int],
    context: _LoweringContext,
    node: c_ast.Node,
) -> int:
    """Convert multi-dimensional indices to a flat (row-major) index."""
    dims = context.array_dimensions.get(array_name)
    if dims is None:
        if len(indices) != 1:
            _raise_unsupported(node, f"array {array_name} is 1-dimensional but got {len(indices)} indices")
        return indices[0]
    if len(indices) != len(dims):
        _raise_unsupported(node, f"array {array_name} has {len(dims)} dimensions but got {len(indices)} indices")
    strides = _row_major_strides(dims)
    return sum(idx * stride for idx, stride in zip(indices, strides))


def _resolve_struct_base_name(node: c_ast.Node, context: _LoweringContext) -> str:
    """Resolve the base struct variable name from a possibly nested StructRef or ID."""
    if isinstance(node, c_ast.ID):
        return node.name
    if isinstance(node, c_ast.StructRef):
        # Recursive: resolve inner struct field, which may return __struct__:name
        resolved = _resolve_struct_ref_name(node, context)
        if resolved.startswith("__struct__:"):
            return resolved.removeprefix("__struct__:")
        _raise_unsupported(node, f"field '{node.field.name}' is not a struct type (cannot chain field access)")
    if isinstance(node, c_ast.ArrayRef):
        # a[i].field — resolve array element name, which is a struct var
        if _is_constant_array_index(node):
            return _resolve_array_ref_name(node, context)
        _raise_unsupported(node, "dynamic array index in struct array access is only supported in effect-aware lowering")
    if (
        isinstance(node, c_ast.UnaryOp)
        and node.op == "*"
        and isinstance(node.expr, c_ast.ID)
    ):
        target = context.resolve_pointer(node.expr.name, node)
        if isinstance(target, str) and target.startswith("__struct__:"):
            return target.removeprefix("__struct__:")
        _raise_validation(node, f"pointer does not reference a struct object: {node.expr.name}")
    _raise_unsupported(node, "struct field access must use a named variable, nested struct, array element, or (*pointer)")


def _resolve_struct_ref_name(node: c_ast.StructRef, context: _LoweringContext) -> str:
    if not isinstance(node.field, c_ast.ID):
        _raise_unsupported(node, "struct field access must use a named field")
    if node.type == ".":
        base_name = _resolve_struct_base_name(node.name, context)
        return context.resolve_struct_field(base_name, node.field.name, node)
    if node.type == "->":
        if not isinstance(node.name, c_ast.ID):
            _raise_unsupported(node, "struct pointer access must use a named pointer")
        target = context.resolve_pointer(node.name.name, node)
        if not isinstance(target, str) or not target.startswith("__struct__:"):
            _raise_validation(node, f"pointer does not reference a struct object: {node.name.name}")
        return context.resolve_struct_field(target.removeprefix("__struct__:"), node.field.name, node)
    _raise_unsupported(node, "unsupported struct access operator")


def _try_resolve_dynamic_address_of(
    node: c_ast.Node, context: _LoweringContext,
) -> tuple[tuple[str, ...], Expr] | None:
    """Check if node is &a[i] where i is a dynamic (non-constant) index.

    Returns (array_element_names, index_expr) or None if not applicable.
    """
    if not (isinstance(node, c_ast.UnaryOp) and node.op == "&"):
        return None
    inner = node.expr
    if not isinstance(inner, c_ast.ArrayRef):
        return None
    if not isinstance(inner.name, c_ast.ID):
        return None
    if _is_constant_array_index(inner):
        return None  # static index — handled by existing path
    names = context.resolve_array_names(inner.name.name, inner)
    index_expr = _lower_expr(inner.subscript, context)
    return (names, index_expr)


def _resolve_address_of_target(node: c_ast.Node, context: _LoweringContext) -> str:
    if isinstance(node, c_ast.UnaryOp) and node.op == "&":
        if isinstance(node.expr, c_ast.ID) and context.is_pointer(node.expr.name):
            return f"{_POINTER_REF_PREFIX}{node.expr.name}"
        if isinstance(node.expr, c_ast.ID) and context.is_struct_var(node.expr.name):
            return f"__struct__:{node.expr.name}"
        if isinstance(node.expr, c_ast.ArrayRef):
            info = _classify_array_ref(node.expr, context)
            if info.kind == "vla":
                _raise_unsupported(node, "taking the address of variable-length array elements is not supported")
        target_name = _resolve_lvalue_name(node.expr, context)
        if target_name is None:
            _raise_unsupported(node, "address-of target must be a supported lvalue")
        return target_name
    _raise_unsupported(node, "pointer assignments only support taking the address of a supported lvalue")


def _resolve_deref_target(node: c_ast.UnaryOp, context: _LoweringContext) -> str:
    if isinstance(node.expr, c_ast.ID):
        target = context.resolve_pointer(node.expr.name, node)
        if target.startswith(_POINTER_REF_PREFIX):
            _raise_unsupported(node, "pointer-to-pointer dereference is only supported as **p or in pointer assignment")
    elif isinstance(node.expr, c_ast.UnaryOp) and node.expr.op == "*":
        slot_name = _resolve_pointer_slot(node.expr, context)
        if slot_name is None:
            _raise_unsupported(node, "pointer dereference must target a named pointer or supported **pointer form")
        target = context.resolve_pointer(slot_name, node)
    elif (
        isinstance(node.expr, c_ast.BinaryOp)
        and node.expr.op in {"+", "-"}
        and isinstance(node.expr.left, c_ast.ID)
    ):
        right = node.expr.right
        if isinstance(right, c_ast.Constant) and right.type == "int":
            offset = int(right.value, 0)
        elif isinstance(right, c_ast.ID) and right.name in (context._const_values | context._tracked_values):
            offset = (context._const_values | context._tracked_values)[right.name]
        else:
            _raise_unsupported(node, "pointer dereference must target a named pointer or (pointer +/- constant)")
        if node.expr.op == "-":
            offset = -offset
        target = context.resolve_pointer_offset(node.expr.left.name, offset, node)
    else:
        _raise_unsupported(node, "pointer dereference must target a named pointer or (pointer +/- constant)")
    if target.startswith("__struct__:"):
        _raise_unsupported(node, "dereferencing a struct pointer requires field access")
    return target


def _resolve_pointer_slot(node: c_ast.Node, context: _LoweringContext) -> str | None:
    if isinstance(node, c_ast.ID) and context.is_pointer(node.name):
        return node.name
    if isinstance(node, c_ast.UnaryOp) and node.op == "*":
        inner_slot = _resolve_pointer_slot(node.expr, context)
        if inner_slot is None:
            return None
        binding = context.resolve_pointer_binding(inner_slot, node)
        if isinstance(binding, str) and binding.startswith(_POINTER_REF_PREFIX):
            return binding.removeprefix(_POINTER_REF_PREFIX)
    return None


def _resolve_lvalue_name(node: c_ast.Node, context: _LoweringContext) -> str | None:
    if isinstance(node, c_ast.ID):
        return context.resolve(node.name, node)
    if isinstance(node, c_ast.ArrayRef):
        info = _classify_array_ref(node, context)
        if info.kind == "vla":
            return None
        return _resolve_array_ref_name(node, context)
    if isinstance(node, c_ast.StructRef):
        return _resolve_struct_ref_name(node, context)
    if isinstance(node, c_ast.UnaryOp) and node.op == "*":
        return _resolve_deref_target(node, context)
    return None


def _parse_unsigned_constant(node: c_ast.Constant) -> int:
    if node.type not in {"unsigned int", "unsigned long int"}:
        _raise_unsupported(node, f"unsupported unsigned integer constant: {node.value}")
    value = node.value
    trimmed = value.rstrip("uUlL")
    if trimmed == value:
        _raise_unsupported(node, f"unsupported unsigned integer constant: {value}")
    try:
        return int(trimmed, 0)
    except ValueError:
        _raise_unsupported(node, f"unsupported unsigned integer constant: {value}")


def _raise_unsupported(node: c_ast.Node | None, message: str) -> None:
    raise UnsupportedSyntaxError(_with_coord(node, message))


def _raise_validation(node: c_ast.Node | None, message: str) -> None:
    raise ValidationError(_with_coord(node, message))


def _raise_and_return(node: c_ast.Node | None, message: str):
    _raise_unsupported(node, message)


def _with_coord(node: c_ast.Node | None, message: str) -> str:
    coord = _coord_str(node)
    if coord is None:
        return message
    return f"{coord}: {message}"


def _coord_str(node: c_ast.Node | None) -> str | None:
    coord = getattr(node, "coord", None)
    if coord is None:
        return None
    return str(coord)


def _c_int_div(left: int, right: int) -> int:
    if right == 0:
        raise ZeroDivisionError("integer division by zero")
    quotient = abs(left) // abs(right)
    return quotient if (left >= 0) == (right >= 0) else -quotient


def _c_int_mod(left: int, right: int) -> int:
    if right == 0:
        raise ZeroDivisionError("integer modulo by zero")
    return left - (_c_int_div(left, right) * right)
