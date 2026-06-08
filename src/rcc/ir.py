from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class AssignMode(str, Enum):
    SET = "set"
    UPDATE_ADD = "update_add"
    UPDATE_SUB = "update_sub"
    UPDATE_XOR = "update_xor"


class VariableRole(str, Enum):
    GLOBAL = "global"
    LOCAL = "local"
    BLOCK_LOCAL = "block_local"
    TEMP_EXPR = "temp_expr"
    TEMP_LOOP_COUNTER = "temp_loop_counter"


class ScalarType(str, Enum):
    INT = "int"
    UNSIGNED_INT = "unsigned_int"
    UNSIGNED_CHAR = "unsigned_char"
    UNSIGNED_SHORT = "unsigned_short"
    UNSIGNED_LONG = "unsigned_long"
    FLOAT = "float"
    DOUBLE = "double"
    CHAR = "char"
    SHORT = "short"
    LONG = "long"


@dataclass(frozen=True)
class VariableDecl:
    name: str
    role: VariableRole
    source_name: str
    scalar_type: ScalarType = ScalarType.INT
    initial_value: int | float | None = field(default=None, compare=False)
    coord: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Expr:
    pass


@dataclass(frozen=True)
class Var(Expr):
    name: str


@dataclass(frozen=True)
class ArrayRead(Expr):
    array_name: str
    index: Expr


@dataclass(frozen=True)
class HeapRead(Expr):
    heap_name: str
    index: Expr


@dataclass(frozen=True)
class IntConst(Expr):
    value: int


@dataclass(frozen=True)
class FloatConst(Expr):
    value: float


@dataclass(frozen=True)
class UnaryOp(Expr):
    op: str
    operand: Expr


@dataclass(frozen=True)
class TernaryOp(Expr):
    condition: Expr
    then_expr: Expr
    else_expr: Expr


@dataclass(frozen=True)
class BinOp(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Compare(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Stmt:
    pass


@dataclass(frozen=True)
class Block(Stmt):
    statements: tuple[Stmt, ...]


@dataclass(frozen=True)
class Assign(Stmt):
    target: str
    value: Expr
    mode: AssignMode = AssignMode.SET
    coord: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class ArrayDecl(Stmt):
    name: str
    size: Expr
    scalar_type: ScalarType = ScalarType.INT
    coord: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class ArrayAssign(Stmt):
    array_name: str
    index: Expr
    value: Expr
    mode: AssignMode = AssignMode.SET
    coord: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class HeapAlloc(Stmt):
    heap_name: str
    size: Expr
    coord: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class HeapWrite(Stmt):
    heap_name: str
    index: Expr
    value: Expr
    mode: AssignMode = AssignMode.SET
    coord: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class HeapFree(Stmt):
    heap_name: str
    coord: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class If(Stmt):
    condition: Expr
    then_block: Block
    else_block: Block
    coord: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class While(Stmt):
    condition: Expr
    body: Block
    coord: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class PrintInt(Stmt):
    value: Expr
    coord: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class PutChar(Stmt):
    value: Expr
    coord: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class PutsString(Stmt):
    value: str
    coord: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Require(Stmt):
    condition: Expr
    message: str
    coord: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class SaveValue(Stmt):
    target: str


@dataclass(frozen=True)
class SaveArrayValue(Stmt):
    array_name: str
    index: Expr


@dataclass(frozen=True)
class SaveHeapValue(Stmt):
    heap_name: str
    index: Expr


@dataclass(frozen=True)
class RestoreValue(Stmt):
    target: str


@dataclass(frozen=True)
class RestoreArrayValue(Stmt):
    array_name: str
    index: Expr


@dataclass(frozen=True)
class RestoreHeapValue(Stmt):
    heap_name: str
    index: Expr


@dataclass(frozen=True)
class PushBranch(Stmt):
    taken: bool


@dataclass(frozen=True)
class PushLoopCount(Stmt):
    count_expr: Expr


@dataclass(frozen=True)
class IfFromLog(Stmt):
    then_block: Block
    else_block: Block


@dataclass(frozen=True)
class WhileFromLog(Stmt):
    counter_name: str
    body: Block


@dataclass(frozen=True)
class Program:
    name: str
    variable_decls: tuple[VariableDecl, ...]
    body: Block

    @property
    def variables(self) -> tuple[str, ...]:
        return tuple(decl.name for decl in self.user_variable_decls)

    @property
    def state_variables(self) -> tuple[str, ...]:
        return tuple(decl.name for decl in self.variable_decls)

    @property
    def user_variable_decls(self) -> tuple[VariableDecl, ...]:
        return tuple(
            decl
            for decl in self.variable_decls
            if decl.role not in {VariableRole.TEMP_LOOP_COUNTER, VariableRole.TEMP_EXPR}
        )

    @property
    def initial_state(self) -> dict[str, int | float]:
        return {
            decl.name: (decl.initial_value if decl.initial_value is not None else 0)
            for decl in self.variable_decls
        }


@dataclass
class History:
    value_log: list[int | float] = field(default_factory=list)
    branch_log: list[bool] = field(default_factory=list)
    loop_log: list[int] = field(default_factory=list)

    def clone(self) -> "History":
        return History(
            value_log=list(self.value_log),
            branch_log=list(self.branch_log),
            loop_log=list(self.loop_log),
        )
