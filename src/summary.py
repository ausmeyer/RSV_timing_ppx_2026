"""Summarize the observed seasonal activity and modeled policy comparisons."""

from pathlib import Path

import pandas as pd


RESULTS = Path(__file__).parent.parent / "results"


def read_table(name):
    return pd.read_csv(RESULTS / "tables" / f"{name}.csv")


def main():
    lines = ["RSV activity outside October–March", ""]
    intervals = read_table("bootstrap_ci_summary")
    intervals = intervals[intervals.metric == "median_outside_fraction"]
    for source in ("nssp", "nhsn"):
        fractions = read_table(f"{source}_outside_fraction_by_state")
        for season, group in fractions.groupby("season"):
            values = group.outside_fraction.dropna()
            lo, hi = values.quantile([0.25, 0.75])
            ci = intervals[(intervals.datasource == source) & (intervals.season == season)].iloc[0]
            lines.append(
                f"{source.upper()} {season}  {len(values)} jurisdictions  "
                f"median {values.median():.1%}  IQR {lo:.1%} to {hi:.1%}  "
                f"bootstrap 95% CI {ci.ci_lower:.1%} to {ci.ci_upper:.1%}"
            )

    lines.extend(["", "Mean share of seasonal NSSP activity across jurisdictions", ""])
    for row in read_table("nssp_out_of_window_early_late_split").itertuples():
        lines.append(
            f"{row.season}  July–September {row.mean_early_out_of_window_pct:.1f}%  "
            f"April–June {row.mean_late_out_of_window_pct:.1f}%"
        )

    lines.extend(["", "Modeled activity-weighted protection at primary uptake",
                  "Median and IQR across jurisdiction-seasons", ""])
    protection = read_table("infant_ppx_stress_test_window_summary")
    for row in protection[protection.scenario_id == "reference_12mo"].itertuples():
        lines.append(
            f"{row.datasource.upper()}  {row.window_label:<18}  "
            f"{row.median_population_activity_weighted_protection:.1%}  "
            f"({row.q25_population_activity_weighted_protection:.1%} to "
            f"{row.q75_population_activity_weighted_protection:.1%})"
        )

    lines.extend(["", "Scenarios with greater modeled protection under September–March", ""])
    rankings = read_table("infant_ppx_stress_test_ranking")
    for source, rows in rankings.groupby("datasource"):
        for column, window in [("early_minus_baseline", "October–March"),
                               ("early_minus_late", "October–April"),
                               ("early_minus_year_round", "year-round")]:
            lines.append(f"{source.upper()}  versus {window:<14}  {(rows[column] > 0).sum()}/{len(rows)}")

    lines.extend(["", "Modeled RSV hospitalizations averted relative to October–March",
                  "Negative values indicate additional hospitalizations under the alternative window.",
                  "State estimates are summarized by the median and IQR.", ""])
    counts = read_table("infant_ppx_hospitalizations_averted_summary")
    def state_count(estimate):
        return f"{estimate:.1f}" if abs(estimate) >= 0.05 else "0.0"

    for scenario in ["reference_12mo", "uptake_50"]:
        uptake = protection.loc[protection.scenario_id == scenario, "uptake"].iloc[0]
        lines.append(f"{uptake * 100:g}% uptake")
        for row in counts[counts.scenario_id == scenario].sort_values("season", kind="stable").itertuples():
            lines.append(
                f"  {row.season}  {row.comparison_window_label:<15}  "
                f"national {row.total_hospitalizations_averted_vs_baseline:>6,.0f}  "
                f"state {state_count(row.median_state_hospitalizations_averted):>6} "
                f"({state_count(row.q25_state_hospitalizations_averted)} to "
                f"{state_count(row.q75_state_hospitalizations_averted)})"
            )
        lines.append("")

    (RESULTS / "summary.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
