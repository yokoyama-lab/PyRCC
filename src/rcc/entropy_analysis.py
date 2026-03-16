from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass

from .history_sites import HistorySite, enumerate_history_sites
from .interpreter import execute_program
from .ir import Program, ScalarType
from .transform import build_forward_program


@dataclass(frozen=True)
class SiteEntropy:
    site: HistorySite
    actual_bits: float
    empirical_entropy: float
    min_observed: int | float
    max_observed: int | float
    unique_values: int


@dataclass(frozen=True)
class EntropyReport:
    sites: tuple[SiteEntropy, ...]
    total_actual_bits: float
    total_empirical_bits: float
    efficiency: float


def analyze_entropy(
    program: Program,
    *,
    trials: int = 100,
    seed: int = 0,
    init_min: int = -3,
    init_max: int = 5,
) -> EntropyReport:
    """Measure empirical entropy of each history site over random trials."""
    sites = enumerate_history_sites(program)
    if not sites:
        return EntropyReport(sites=(), total_actual_bits=0.0, total_empirical_bits=0.0, efficiency=0.0)

    forward = build_forward_program(program)
    rng = random.Random(seed)

    # Collect values per site across trials
    # site_values[site_id] -> list of observed values
    site_values: dict[int, list[int | float]] = {s.site_id: [] for s in sites}

    for _ in range(trials):
        initial_state = _generate_initial_state(program, rng, init_min, init_max)
        result = execute_program(forward, initial_state=initial_state)

        # Map history entries back to sites
        value_idx = 0
        branch_idx = 0
        loop_idx = 0
        for site in sites:
            if site.kind == "value":
                if value_idx < len(result.history.value_log):
                    site_values[site.site_id].append(result.history.value_log[value_idx])
                    value_idx += 1
            elif site.kind == "branch":
                if branch_idx < len(result.history.branch_log):
                    site_values[site.site_id].append(int(result.history.branch_log[branch_idx]))
                    branch_idx += 1
            elif site.kind == "loop":
                if loop_idx < len(result.history.loop_log):
                    site_values[site.site_id].append(result.history.loop_log[loop_idx])
                    loop_idx += 1

    # Compute entropy per site
    site_entropies: list[SiteEntropy] = []
    for site in sites:
        values = site_values[site.site_id]
        if not values:
            site_entropies.append(SiteEntropy(
                site=site, actual_bits=0.0, empirical_entropy=0.0,
                min_observed=0, max_observed=0, unique_values=0,
            ))
            continue

        entropy = _shannon_entropy(values)
        actual_bits = _actual_bits(site)
        min_val = min(values)
        max_val = max(values)
        unique = len(set(values))

        site_entropies.append(SiteEntropy(
            site=site,
            actual_bits=actual_bits,
            empirical_entropy=round(entropy, 4),
            min_observed=min_val,
            max_observed=max_val,
            unique_values=unique,
        ))

    total_actual = sum(se.actual_bits for se in site_entropies)
    total_empirical = sum(se.empirical_entropy for se in site_entropies)
    efficiency = total_empirical / total_actual if total_actual > 0 else 0.0

    return EntropyReport(
        sites=tuple(site_entropies),
        total_actual_bits=round(total_actual, 4),
        total_empirical_bits=round(total_empirical, 4),
        efficiency=round(efficiency, 4),
    )


def format_entropy_report(report: EntropyReport) -> str:
    lines = [
        f"total sites: {len(report.sites)}",
        f"total actual bits: {report.total_actual_bits}",
        f"total empirical bits: {report.total_empirical_bits}",
        f"efficiency: {report.efficiency:.2%}",
        "",
    ]
    for se in report.sites:
        lines.append(
            f"  [{se.site.site_id}] {se.site.kind} target={se.site.target} "
            f"actual={se.actual_bits:.1f}b empirical={se.empirical_entropy:.4f}b "
            f"unique={se.unique_values} range=[{se.min_observed}, {se.max_observed}]"
        )
    return "\n".join(lines)


def _shannon_entropy(values: list[int | float]) -> float:
    if not values:
        return 0.0
    counts = Counter(values)
    total = len(values)
    entropy = 0.0
    for count in counts.values():
        if count > 0:
            p = count / total
            entropy -= p * math.log2(p)
    return entropy


def _actual_bits(site: HistorySite) -> float:
    if site.kind == "branch":
        return 1.0
    if site.kind == "loop":
        return 32.0
    # value: assume 32-bit int
    return 32.0


def _generate_initial_state(
    program: Program,
    rng: random.Random,
    init_min: int,
    init_max: int,
) -> dict[str, int | float]:
    initial_state: dict[str, int | float] = {}
    for decl in program.user_variable_decls:
        if decl.scalar_type is ScalarType.FLOAT:
            initial_state[decl.name] = round(rng.uniform(init_min, init_max), 3)
        else:
            initial_state[decl.name] = rng.randint(init_min, init_max)
    return initial_state
