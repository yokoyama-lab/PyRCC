from __future__ import annotations

import math
from dataclasses import dataclass

from .ir import Assign, AssignMode, Block, If, Program, Stmt, While


@dataclass(frozen=True)
class HistoryShape:
    """Static history requirements computed from the original (pre-transform) IR.

    For loop-free programs all counts are exact upper bounds.  Programs that
    contain any While loop set has_loops=True and cannot be statically sized.
    """

    value_count: int   # max value_log entries on any execution path
    branch_count: int  # max branch_log entries on any execution path
    loop_count: int    # exact number of While statements (= PushLoopCount ops)
    has_loops: bool    # True iff any While exists anywhere in the body

    @property
    def is_static(self) -> bool:
        """True iff the history can be represented with fixed-size arrays."""
        return not self.has_loops

    @property
    def branch_words(self) -> int:
        """Number of uint32_t words needed to bit-pack all branch entries."""
        return max(1, math.ceil(self.branch_count / 32))


_ZERO = HistoryShape(value_count=0, branch_count=0, loop_count=0, has_loops=False)


def analyze_history_shape(program: Program) -> HistoryShape:
    """Compute the HistoryShape for *program* (the original, pre-transform IR).

    Counts are worst-case upper bounds over all possible execution paths:
    - Sequential statements contribute additively.
    - If-branches contribute 1 (for the branch entry itself) plus the max of
      the then/else sub-shapes, so the larger arm drives the allocation.
    - While loops set has_loops=True; the program cannot be statically sized.
    """
    return _analyze_block(program.body)


def _combine_seq(a: HistoryShape, b: HistoryShape) -> HistoryShape:
    """Merge two shapes that execute sequentially (both always run)."""
    return HistoryShape(
        value_count=a.value_count + b.value_count,
        branch_count=a.branch_count + b.branch_count,
        loop_count=a.loop_count + b.loop_count,
        has_loops=a.has_loops or b.has_loops,
    )


def _analyze_block(block: Block) -> HistoryShape:
    shape = _ZERO
    for stmt in block.statements:
        shape = _combine_seq(shape, _analyze_stmt(stmt))
    return shape


def _analyze_stmt(stmt: Stmt) -> HistoryShape:
    if isinstance(stmt, Assign):
        if stmt.mode is AssignMode.SET:
            return HistoryShape(value_count=1, branch_count=0, loop_count=0, has_loops=False)
        return _ZERO

    if isinstance(stmt, Block):
        return _analyze_block(stmt)

    if isinstance(stmt, If):
        then_shape = _analyze_block(stmt.then_block)
        else_shape = _analyze_block(stmt.else_block)
        # Exactly one branch executes: take the max for sub-tree costs.
        # The if-statement itself always produces exactly 1 branch log entry.
        return HistoryShape(
            value_count=max(then_shape.value_count, else_shape.value_count),
            branch_count=1 + max(then_shape.branch_count, else_shape.branch_count),
            loop_count=max(then_shape.loop_count, else_shape.loop_count),
            has_loops=then_shape.has_loops or else_shape.has_loops,
        )

    if isinstance(stmt, While):
        body_shape = _analyze_block(stmt.body)
        # Iteration count is unknown; mark as dynamic.
        return HistoryShape(
            value_count=body_shape.value_count,
            branch_count=body_shape.branch_count,
            loop_count=1 + body_shape.loop_count,
            has_loops=True,
        )

    # PrintInt, PutChar, PutsString, and any other leaf statements.
    return _ZERO
