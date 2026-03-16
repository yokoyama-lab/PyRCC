from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .ir import Assign, AssignMode, Block, If, Program, Stmt, While


@dataclass(frozen=True)
class HistorySite:
    site_id: int
    kind: Literal["value", "branch", "loop"]
    target: str
    coord: str | None


def enumerate_history_sites(program: Program) -> list[HistorySite]:
    """Enumerate history sites in the order transform.py's forward pass generates them."""
    sites: list[HistorySite] = []
    _enumerate_block(program.body, sites)
    return sites


def _enumerate_block(block: Block, sites: list[HistorySite]) -> None:
    for stmt in block.statements:
        _enumerate_stmt(stmt, sites)


def _enumerate_stmt(stmt: Stmt, sites: list[HistorySite]) -> None:
    if isinstance(stmt, Assign):
        if stmt.mode is AssignMode.SET:
            sites.append(HistorySite(
                site_id=len(sites),
                kind="value",
                target=stmt.target,
                coord=stmt.coord,
            ))
        return

    if isinstance(stmt, Block):
        _enumerate_block(stmt, sites)
        return

    if isinstance(stmt, If):
        sites.append(HistorySite(
            site_id=len(sites),
            kind="branch",
            target=stmt.coord or "",
            coord=stmt.coord,
        ))
        _enumerate_block(stmt.then_block, sites)
        _enumerate_block(stmt.else_block, sites)
        return

    if isinstance(stmt, While):
        sites.append(HistorySite(
            site_id=len(sites),
            kind="loop",
            target=stmt.coord or "",
            coord=stmt.coord,
        ))
        _enumerate_block(stmt.body, sites)
        return
