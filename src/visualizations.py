"""Publication-grade Matplotlib visualizations for academic and attendance analytics."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    ATTENDANCE_BAND_COLORS,
    ATTENDANCE_BAND_ORDER,
    GRADE_COLORS,
    GRADE_ORDER,
    PALETTE,
    STANDING_COLORS,
)


def _style_axes(
    ax: plt.Axes,
    title: str,
    xlabel: str = "",
    ylabel: str = "",
    grid_axis: str = "y",
) -> None:
    """Apply clean visual styling to a Matplotlib Axes object."""
    ax.set_facecolor(PALETTE["bg_card"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.8, color=PALETTE["grid"], alpha=0.85)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=11.5, fontweight="bold", color=PALETTE["slate"], pad=12, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.5, color=PALETTE["muted"], labelpad=6)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5, color=PALETTE["muted"], labelpad=6)
    ax.tick_params(colors="#334155", labelsize=9)


def plot_grade_and_cohort_overview(enriched_df: pd.DataFrame) -> plt.Figure:
    """Plot cohort grade distribution (left) and class-level average vs attendance (right)."""
    fig, (ax_grade, ax_class) = plt.subplots(1, 2, figsize=(13.0, 4.6), dpi=130)
    fig.patch.set_facecolor(PALETTE["bg_card"])

    # Panel 1: Grade distribution across A+ to F
    grade_counts = enriched_df["Grade"].value_counts()
    counts = [int(grade_counts.get(grade, 0)) for grade in GRADE_ORDER]
    total = max(len(enriched_df), 1)
    bar_colors = [GRADE_COLORS[grade] for grade in GRADE_ORDER]

    bars = ax_grade.bar(GRADE_ORDER, counts, color=bar_colors, width=0.6, edgecolor="none")
    _style_axes(ax_grade, "Grade Distribution (A+ to F)", xlabel="Letter Grade", ylabel="Students")
    max_count = max(counts) if counts else 1
    ax_grade.set_ylim(0, max(max_count * 1.25, 2))

    for bar, cnt in zip(bars, counts):
        pct = cnt / total * 100.0
        ax_grade.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_count * 0.03,
            f"{cnt}\n({pct:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=PALETTE["slate"],
        )

    # Panel 2: Class-level Average Score vs Mean Attendance
    class_stats = (
        enriched_df.groupby("Class", as_index=False)
        .agg(
            Mean_Score=("Average_Score", "mean"),
            Mean_Attendance=("Attendance", "mean"),
            Students=("Student_ID", "count"),
        )
        .sort_values(by="Mean_Score", ascending=False)
    )
    x_pos = np.arange(len(class_stats))
    bar_w = 0.36
    score_bars = ax_class.bar(
        x_pos - bar_w / 2,
        class_stats["Mean_Score"],
        width=bar_w,
        color=PALETTE["primary"],
        label="Mean Academic Score (%)",
    )
    att_bars = ax_class.bar(
        x_pos + bar_w / 2,
        class_stats["Mean_Attendance"],
        width=bar_w,
        color=PALETTE["secondary"],
        label="Mean Attendance (%)",
    )

    _style_axes(ax_class, "Performance & Attendance by Class", ylabel="Percentage (%)")
    ax_class.set_xticks(x_pos)
    ax_class.set_xticklabels(
        [f"{row['Class']}\n(n={int(row['Students'])})" for _, row in class_stats.iterrows()],
        fontsize=8.5,
    )
    ax_class.set_ylim(0, 112)
    ax_class.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)

    for bar in [*score_bars, *att_bars]:
        val = bar.get_height()
        ax_class.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.5,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color=PALETTE["slate"],
        )

    fig.tight_layout(pad=2.0)
    return fig


def plot_subject_performance(
    subject_summary_df: pd.DataFrame,
    enriched_df: pd.DataFrame,
    subjects: list[str],
    weak_threshold: float,
) -> plt.Figure:
    """Plot subject-wise mean & weak rate bars (left) and score distribution boxplot (right)."""
    fig, (ax_bar, ax_box) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=130)
    fig.patch.set_facecolor(PALETTE["bg_card"])

    # Panel 1: Horizontal bars sorted weakest-first at top
    ordered_summary = subject_summary_df.sort_values(by="Mean_Score", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(ordered_summary))
    means = ordered_summary["Mean_Score"].to_numpy(dtype=float)
    weak_rates = ordered_summary["Weak_Rate_%"].to_numpy(dtype=float)

    bar_colors = [
        PALETTE["danger"]
        if m < weak_threshold
        else (PALETTE["warning"] if m < weak_threshold + 10.0 else PALETTE["primary"])
        for m in means
    ]
    bars = ax_bar.barh(y_pos, means, color=bar_colors, height=0.58)
    ax_bar.axvline(
        weak_threshold,
        color=PALETTE["danger"],
        linestyle="--",
        linewidth=1.3,
        label=f"Weak Threshold ({weak_threshold:.0f}%)",
    )
    _style_axes(
        ax_bar,
        "Subject Mean Score & Weak Student Rate",
        xlabel="Mean Score (%)",
        grid_axis="x",
    )
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(ordered_summary["Subject"], fontsize=9.2, fontweight="bold")
    ax_bar.set_xlim(0, 118)
    ax_bar.invert_yaxis()
    ax_bar.legend(frameon=False, fontsize=8.5, loc="lower right")

    for bar, mean_val, weak_rate in zip(bars, means, weak_rates):
        ax_bar.text(
            min(mean_val + 1.5, 102.0),
            bar.get_y() + bar.get_height() / 2.0,
            f"{mean_val:.1f}%  ({weak_rate:.0f}% weak)",
            va="center",
            ha="left",
            fontsize=8.2,
            color=PALETTE["slate"],
            fontweight="semibold",
        )

    # Panel 2: Score spread boxplot with deterministic jittered student points
    subj_order = ordered_summary["Subject"].tolist() if not ordered_summary.empty else subjects
    score_arrays = [
        pd.to_numeric(enriched_df[subj], errors="coerce").dropna().to_numpy(dtype=float)
        for subj in subj_order
    ]

    box = ax_box.boxplot(
        score_arrays,
        patch_artist=True,
        widths=0.45,
        medianprops={"color": PALETTE["slate"], "linewidth": 1.8},
        whiskerprops={"color": "#64748B", "linewidth": 1.1},
        capprops={"color": "#64748B", "linewidth": 1.1},
        flierprops={"marker": ""},
    )
    for patch in box["boxes"]:
        patch.set_facecolor("#EEF2FF")
        patch.set_edgecolor(PALETTE["primary"])
        patch.set_linewidth(1.2)

    rng = np.random.default_rng(42)
    for idx, scores in enumerate(score_arrays, start=1):
        if len(scores) == 0:
            continue
        jitter = rng.uniform(-0.14, 0.14, size=len(scores))
        point_colors = np.where(scores < weak_threshold, PALETTE["danger"], PALETTE["secondary"])
        ax_box.scatter(
            np.full(len(scores), idx) + jitter,
            scores,
            c=point_colors,
            alpha=0.72,
            s=22,
            edgecolors="white",
            linewidths=0.4,
            zorder=3,
        )

    ax_box.axhline(
        weak_threshold,
        color=PALETTE["danger"],
        linestyle="--",
        linewidth=1.2,
        alpha=0.9,
    )
    _style_axes(
        ax_box,
        "Score Distribution & Spread by Subject",
        ylabel="Score (%)",
        grid_axis="y",
    )
    ax_box.set_xticks(range(1, len(subj_order) + 1))
    ax_box.set_xticklabels(subj_order, rotation=22, ha="right", fontsize=8.5)
    ax_box.set_ylim(0, 106)

    fig.tight_layout(pad=2.0)
    return fig


def plot_attendance_analysis(
    enriched_df: pd.DataFrame,
    attendance_summary_df: pd.DataFrame,
    attendance_threshold: float,
    weak_threshold: float,
) -> plt.Figure:
    """Plot Attendance vs Academic Score scatter (left) and Band summary chart (right)."""
    fig, (ax_scat, ax_band) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=130)
    fig.patch.set_facecolor(PALETTE["bg_card"])

    # Panel 1: Attendance vs Average Score scatter with high-risk quadrant & trend line
    risk_rect = mpatches.Rectangle(
        (0, 0),
        attendance_threshold,
        weak_threshold,
        facecolor="#FEE2E2",
        alpha=0.45,
        zorder=0,
    )
    ax_scat.add_patch(risk_rect)
    ax_scat.text(
        max(attendance_threshold * 0.08, 2.0),
        5.0,
        "High-Risk Zone",
        fontsize=8,
        color="#B91C1C",
        fontweight="bold",
        alpha=0.85,
    )

    for standing, color in STANDING_COLORS.items():
        subset = enriched_df.loc[enriched_df["Academic_Standing"] == standing]
        if subset.empty:
            continue
        ax_scat.scatter(
            subset["Attendance"],
            subset["Average_Score"],
            c=color,
            label=f"{standing} ({len(subset)})",
            s=52,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.7,
            zorder=3,
        )

    ax_scat.axvline(attendance_threshold, color=PALETTE["warning"], linestyle="--", linewidth=1.2)
    ax_scat.axhline(weak_threshold, color=PALETTE["danger"], linestyle="--", linewidth=1.2)

    att_vals = pd.to_numeric(enriched_df["Attendance"], errors="coerce").to_numpy(dtype=float)
    avg_vals = pd.to_numeric(enriched_df["Average_Score"], errors="coerce").to_numpy(dtype=float)
    if len(enriched_df) >= 2 and np.std(att_vals) > 0 and np.std(avg_vals) > 0:
        slope, intercept = np.polyfit(att_vals, avg_vals, 1)
        x_line = np.linspace(max(0.0, att_vals.min() - 3.0), min(100.0, att_vals.max() + 2.0), 50)
        y_line = np.clip(slope * x_line + intercept, 0.0, 100.0)
        corr = float(np.corrcoef(att_vals, avg_vals)[0, 1])
        ax_scat.plot(
            x_line,
            y_line,
            color=PALETTE["slate"],
            linestyle="-.",
            linewidth=1.4,
            label=f"Trend (r = {corr:.2f})",
            zorder=2,
        )

    _style_axes(
        ax_scat,
        "Attendance % vs. Academic Average",
        xlabel="Attendance (%)",
        ylabel="Average Academic Score (%)",
        grid_axis="both",
    )
    x_min = max(0.0, min(40.0, float(att_vals.min()) - 8.0)) if len(att_vals) else 0.0
    ax_scat.set_xlim(x_min, 102)
    ax_scat.set_ylim(0, 105)
    ax_scat.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.8, loc="upper left")

    # Panel 2: Attendance band student count bars + Mean Academic Score line on twin axis
    ordered_bands = attendance_summary_df.set_index("Attendance_Band").reindex(
        ATTENDANCE_BAND_ORDER
    ).reset_index()
    counts = ordered_bands["Student_Count"].fillna(0).to_numpy(dtype=int)
    mean_scores = ordered_bands["Mean_Academic_Score"].fillna(0.0).to_numpy(dtype=float)
    x_pos = np.arange(len(ATTENDANCE_BAND_ORDER))
    band_colors = [ATTENDANCE_BAND_COLORS[b] for b in ATTENDANCE_BAND_ORDER]

    bars = ax_band.bar(x_pos, counts, color=band_colors, width=0.52, alpha=0.88)
    _style_axes(
        ax_band,
        "Cohort Distribution & Score by Attendance Band",
        xlabel="Attendance Band",
        ylabel="Number of Students",
        grid_axis="y",
    )
    ax_band.set_xticks(x_pos)
    ax_band.set_xticklabels(ATTENDANCE_BAND_ORDER, fontsize=9)
    max_cnt = max(counts) if counts.size else 1
    ax_band.set_ylim(0, max(max_cnt * 1.32, 3))

    for bar, cnt in zip(bars, counts):
        ax_band.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(max_cnt, 1) * 0.03,
            f"{cnt}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=PALETTE["slate"],
        )

    ax_score = ax_band.twinx()
    ax_score.spines["top"].set_visible(False)
    ax_score.spines["left"].set_visible(False)
    ax_score.spines["right"].set_color("#CBD5E1")
    non_empty_mask = counts > 0
    if non_empty_mask.any():
        ax_score.plot(
            x_pos[non_empty_mask],
            mean_scores[non_empty_mask],
            color=PALETTE["slate"],
            marker="o",
            markersize=7,
            linewidth=2.2,
            label="Mean Score (%)",
        )
        for xi, score_val in zip(x_pos[non_empty_mask], mean_scores[non_empty_mask]):
            ax_score.annotate(
                f"{score_val:.1f}%",
                (xi, score_val),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8.2,
                fontweight="bold",
                color=PALETTE["slate"],
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#CBD5E1", "alpha": 0.9},
            )
    ax_score.set_ylabel("Mean Academic Score (%)", fontsize=9.5, color=PALETTE["slate"])
    ax_score.set_ylim(0, 112)
    ax_score.tick_params(colors=PALETTE["slate"], labelsize=8.8)

    fig.tight_layout(pad=2.0)
    return fig


def plot_student_subject_comparison(
    subject_breakdown_df: pd.DataFrame,
    student_name: str,
    weak_threshold: float,
) -> plt.Figure:
    """Plot an individual student's scores against the active cohort mean per subject."""
    fig, ax = plt.subplots(figsize=(10.5, 4.3), dpi=130)
    fig.patch.set_facecolor(PALETTE["bg_card"])

    x_pos = np.arange(len(subject_breakdown_df))
    bar_w = 0.36
    student_scores = subject_breakdown_df["Student_Score"].to_numpy(dtype=float)
    cohort_means = subject_breakdown_df["Cohort_Mean"].to_numpy(dtype=float)

    student_colors = [
        PALETTE["danger"] if s < weak_threshold else PALETTE["primary"]
        for s in student_scores
    ]

    stu_bars = ax.bar(
        x_pos - bar_w / 2,
        student_scores,
        width=bar_w,
        color=student_colors,
        label=f"{student_name} Score",
    )
    coh_bars = ax.bar(
        x_pos + bar_w / 2,
        cohort_means,
        width=bar_w,
        color="#94A3B8",
        label="Cohort Mean",
    )

    ax.axhline(
        weak_threshold,
        color=PALETTE["danger"],
        linestyle="--",
        linewidth=1.2,
        label=f"Weak Threshold ({weak_threshold:.0f}%)",
    )

    _style_axes(
        ax,
        f"{student_name}: Subject Performance vs. Cohort Average",
        ylabel="Score (%)",
        grid_axis="y",
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(subject_breakdown_df["Subject"], rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0, 114)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=3)

    for bar in [*stu_bars, *coh_bars]:
        val = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.5,
            f"{val:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="semibold",
            color=PALETTE["slate"],
        )

    fig.tight_layout(pad=1.8)
    return fig
