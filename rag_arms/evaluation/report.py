"""Rows in, one table out. Also the cost arithmetic and the per-stratum breakdown."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from rag_arms.evaluation.score import ArmSummary, ScoreRow, summarise

STRATA = ["single_hop", "two_hop", "three_hop", "aggregation", "out_of_scope"]


def estimate_cost(
    model: str,
    tokens_in: int,
    tokens_out: int,
    prices: Dict[str, Dict[str, float]],
) -> Optional[float]:
    """US dollars for one row, or None when the model has no price in config.yaml."""
    entry = prices.get(model)
    if not entry:
        return None
    input_price = float(entry.get("input_per_million", 0.0))
    output_price = float(entry.get("output_per_million", 0.0))
    cost = tokens_in / 1_000_000.0 * input_price
    cost += tokens_out / 1_000_000.0 * output_price
    return cost


def summarise_arm(
    arm_name: str,
    rows: Sequence[ScoreRow],
    model: str = "",
    prices: Optional[Dict[str, Dict[str, float]]] = None,
) -> ArmSummary:
    """One arm's row: counts, refusals, both latency halves, tokens and cost."""
    price_table = prices or {}

    retrieved = 0
    grounded = 0
    accepted = 0
    refusal_total = 0
    refusal_hit = 0
    refused_in_scope = 0
    errors = 0
    tokens_in = 0
    tokens_out = 0
    rewrite_tokens = 0
    cost_total = 0.0
    cost_known = True
    retrieval_times: List[float] = []
    answer_times: List[float] = []

    for row in rows:
        if row.retrieved_gold:
            retrieved += 1
        if row.grounded:
            grounded += 1
        if row.accepted:
            accepted += 1
        if row.refusal_expected:
            refusal_total += 1
            if row.refusal_correct:
                refusal_hit += 1
        elif row.refused:
            refused_in_scope += 1
        if row.error:
            errors += 1
        tokens_in += row.tokens_in
        tokens_out += row.tokens_out
        rewrite_tokens += row.rewrite_tokens
        row_cost = estimate_cost(model, row.tokens_in + row.rewrite_tokens, row.tokens_out, price_table)
        if row_cost is None:
            cost_known = False
        else:
            cost_total += row_cost
        retrieval_times.append(row.retrieval_ms)
        answer_times.append(row.answer_ms)

    retrieval = summarise(retrieval_times)
    answering = summarise(answer_times)
    cost: Optional[float] = None
    if cost_known and rows:
        cost = cost_total

    return ArmSummary(
        arm=arm_name,
        questions=len(rows),
        retrieved=retrieved,
        grounded=grounded,
        accepted=accepted,
        refusal_correct=refusal_hit,
        refusal_total=refusal_total,
        refused_in_scope=refused_in_scope,
        retrieval_p50=retrieval["p50"],
        retrieval_p95=retrieval["p95"],
        answer_p50=answering["p50"],
        answer_p95=answering["p95"],
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        rewrite_tokens=rewrite_tokens,
        cost_usd=cost,
        errors=errors,
    )


def percent(count: int, total: int) -> str:
    """A count as a percentage string, so the table reads at a glance."""
    if total == 0:
        return "0.0%"
    return f"{count / total * 100.0:.1f}%"


def format_cost(cost: Optional[float]) -> str:
    """Money, or unknown, never a fake zero."""
    if cost is None:
        return "unknown"
    return f"${cost:.4f}"


def build_markdown_table(summaries: Sequence[ArmSummary]) -> str:
    """The table that goes into the README and into the report file."""
    header = (
        "| arm | questions | retrieved | grounded | accepted | refusal correct | refused in scope "
        "| retrieval p50 | retrieval p95 | answer p50 | answer p95 | tokens in | tokens out | cost | errors |"
    )
    rule = "|" + "---|" * 15
    lines: List[str] = [header, rule]
    for summary in summaries:
        cells = [
            summary.arm,
            str(summary.questions),
            f"{summary.retrieved} ({percent(summary.retrieved, summary.questions)})",
            f"{summary.grounded} ({percent(summary.grounded, summary.questions)})",
            f"{summary.accepted} ({percent(summary.accepted, summary.questions)})",
            f"{summary.refusal_correct}/{summary.refusal_total}",
            str(summary.refused_in_scope),
            f"{summary.retrieval_p50:.0f} ms",
            f"{summary.retrieval_p95:.0f} ms",
            f"{summary.answer_p50:.0f} ms",
            f"{summary.answer_p95:.0f} ms",
            str(summary.tokens_in),
            str(summary.tokens_out),
            format_cost(summary.cost_usd),
            str(summary.errors),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_stratum_table(rows_by_arm: Dict[str, Sequence[ScoreRow]]) -> str:
    """Accepted per stratum, because the arms disagree by hop count."""
    header = "| arm | " + " | ".join(STRATA) + " |"
    rule = "|" + "---|" * (len(STRATA) + 1)
    lines: List[str] = [header, rule]
    for arm_name in rows_by_arm:
        rows = rows_by_arm[arm_name]
        cells = [arm_name]
        for stratum in STRATA:
            in_stratum = 0
            accepted = 0
            for row in rows:
                if row.stratum != stratum:
                    continue
                in_stratum += 1
                if row.accepted:
                    accepted += 1
            if in_stratum == 0:
                cells.append("-")
            else:
                cells.append(f"{accepted}/{in_stratum}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def print_table(summaries: Sequence[ArmSummary]) -> None:
    """The terminal view she reads first."""
    print("")
    print("arm                  q   retrieved  grounded  accepted  refusal   p50      p95     tokens    cost")
    for summary in summaries:
        print(
            f"{summary.arm:<18} {summary.questions:>3}   "
            f"{summary.retrieved:>3} {percent(summary.retrieved, summary.questions):>7}  "
            f"{summary.grounded:>3} {percent(summary.grounded, summary.questions):>7}  "
            f"{summary.accepted:>3} {percent(summary.accepted, summary.questions):>7}  "
            f"{summary.refusal_correct:>2}/{summary.refusal_total:<2}   "
            f"{summary.retrieval_p50:>6.0f}ms {summary.retrieval_p95:>6.0f}ms "
            f"{summary.tokens_in + summary.tokens_out:>8}  {format_cost(summary.cost_usd)}"
        )
    print("")


def write_report(
    summaries: Sequence[ArmSummary],
    markdown_path: Path,
    json_path: Path,
    stratum_table: str = "",
) -> None:
    """Write the same numbers twice: one file a person reads, one a program reads."""
    markdown_path = Path(markdown_path)
    json_path = Path(json_path)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)

    parts: List[str] = ["# rag_arms report", "", build_markdown_table(summaries), ""]
    if stratum_table:
        parts.extend(["## Accepted per stratum", "", stratum_table, ""])
    markdown_path.write_text("\n".join(parts), encoding="utf-8")

    rows: List[Dict[str, Any]] = []
    for summary in summaries:
        rows.append(asdict(summary))
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def winning_arm(summaries: Sequence[ArmSummary]) -> str:
    """The arm the serving layer runs: most accepted, then fewest tokens, then the earlier name."""
    if not summaries:
        return ""
    ordered = sorted(summaries, key=ranking_of, reverse=True)
    return ordered[0].arm


def ranking_of(summary: ArmSummary) -> Any:
    """Sort helper: accepted first, then fewer tokens, then the name as a stable tie-break."""
    return (summary.accepted, -(summary.tokens_in + summary.tokens_out), summary.arm)
