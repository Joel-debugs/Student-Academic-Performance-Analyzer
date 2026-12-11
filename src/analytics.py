"""Academic performance, attendance, weak-subject, and student report analytics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ATTENDANCE_BAND_ORDER,
    DEFAULT_ATTENDANCE_THRESHOLD,
    DEFAULT_PASS_THRESHOLD,
    DEFAULT_WEAK_THRESHOLD,
    GRADE_SCALE,
    META_COLUMNS,
)

ENRICHED_METRIC_COLUMNS: list[str] = [
    "Total_Marks",
    "Max_Marks",
    "Average_Score",
    "Grade",
    "GPA",
    "Attendance_Status",
    "Weak_Subject_Count",
    "Weak_Subjects",
    "Strongest_Subject",
    "Weakest_Subject",
    "Result",
    "Academic_Standing",
    "Needs_Intervention",
    "Rank",
]


def assign_grade(score: float) -> str:
    """Map a numeric score (0-100) to its letter grade."""
    for min_score, letter, _, _ in GRADE_SCALE:
        if score >= min_score:
            return letter
    return "F"


def assign_gpa(score: float) -> float:
    """Map a numeric score (0-100) to its 4.0-scale GPA points."""
    for min_score, _, gpa, _ in GRADE_SCALE:
        if score >= min_score:
            return gpa
    return 0.0


def classify_attendance(
    attendance: float,
    threshold: float = DEFAULT_ATTENDANCE_THRESHOLD,
) -> str:
    """Classify an attendance percentage into Excellent, Satisfactory, Low, or Critical."""
    critical_cutoff = max(threshold - 15.0, 50.0)
    if attendance >= 90.0:
        return "Excellent"
    if attendance >= threshold:
        return "Satisfactory"
    if attendance >= critical_cutoff:
        return "Low"
    return "Critical"


def enrich_student_data(
    df: pd.DataFrame,
    subjects: list[str],
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    weak_threshold: float = DEFAULT_WEAK_THRESHOLD,
    attendance_threshold: float = DEFAULT_ATTENDANCE_THRESHOLD,
) -> pd.DataFrame:
    """Compute totals, averages, grades, GPA, weak subjects, standing, and rank."""
    if df.empty:
        empty_cols = [*META_COLUMNS, *subjects, *ENRICHED_METRIC_COLUMNS]
        return pd.DataFrame(columns=empty_cols)

    enriched = df.copy()
    score_matrix = enriched[subjects].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    total_marks = score_matrix.sum(axis=1).round(2)
    avg_scores = score_matrix.mean(axis=1).round(2)
    max_marks = round(100.0 * len(subjects), 2)

    weak_mask = score_matrix < weak_threshold
    weak_counts = weak_mask.sum(axis=1).astype(int)
    weak_subjects = [
        ", ".join(subj for subj in subjects if bool(row_mask[subj])) or "None"
        for _, row_mask in weak_mask.iterrows()
    ]

    attendance_vals = pd.to_numeric(enriched["Attendance"], errors="coerce").fillna(0.0)
    attendance_status = [
        classify_attendance(float(val), attendance_threshold) for val in attendance_vals
    ]

    results = np.where(avg_scores >= pass_threshold, "Pass", "Fail")

    standings: list[str] = []
    for avg_val, att_val, weak_cnt in zip(avg_scores, attendance_vals, weak_counts):
        if avg_val < pass_threshold:
            standings.append("Fail")
        elif att_val < attendance_threshold or weak_cnt > 0:
            standings.append("At Risk")
        elif avg_val >= 85.0 and att_val >= attendance_threshold and weak_cnt == 0:
            standings.append("Honors")
        else:
            standings.append("Good Standing")

    # Tie-break rank smoothly using Average_Score primary and Attendance secondary.
    composite_score = avg_scores * 1000.0 + attendance_vals
    ranks = composite_score.rank(method="min", ascending=False).astype(int)

    enriched["Total_Marks"] = total_marks
    enriched["Max_Marks"] = max_marks
    enriched["Average_Score"] = avg_scores
    enriched["Grade"] = [assign_grade(float(val)) for val in avg_scores]
    enriched["GPA"] = [assign_gpa(float(val)) for val in avg_scores]
    enriched["Attendance_Status"] = attendance_status
    enriched["Weak_Subject_Count"] = weak_counts
    enriched["Weak_Subjects"] = weak_subjects
    enriched["Strongest_Subject"] = score_matrix.idxmax(axis=1).astype(str)
    enriched["Weakest_Subject"] = score_matrix.idxmin(axis=1).astype(str)
    enriched["Result"] = results
    enriched["Academic_Standing"] = standings
    enriched["Needs_Intervention"] = enriched["Academic_Standing"].isin(["Fail", "At Risk"])
    enriched["Rank"] = ranks

    return enriched.sort_values(by=["Rank", "Name"], ascending=[True, True]).reset_index(drop=True)


def compute_subject_summary(
    enriched_df: pd.DataFrame,
    subjects: list[str],
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    weak_threshold: float = DEFAULT_WEAK_THRESHOLD,
) -> pd.DataFrame:
    """Summarize each subject's cohort mean, spread, pass rate, and weak-student rate."""
    columns = [
        "Subject",
        "Mean_Score",
        "Median_Score",
        "Std_Dev",
        "Min_Score",
        "Max_Score",
        "Pass_Rate_%",
        "Weak_Count",
        "Weak_Rate_%",
        "Top_Scorer",
        "Status",
    ]
    if enriched_df.empty or not subjects:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    n_students = len(enriched_df)
    for subj in subjects:
        scores = pd.to_numeric(enriched_df[subj], errors="coerce").fillna(0.0)
        mean_val = round(float(scores.mean()), 2)
        median_val = round(float(scores.median()), 2)
        std_val = round(float(scores.std(ddof=0 if n_students == 1 else 1)), 2)
        min_val = round(float(scores.min()), 2)
        max_val = round(float(scores.max()), 2)
        pass_rate = round(float((scores >= pass_threshold).mean() * 100.0), 1)
        weak_count = int((scores < weak_threshold).sum())
        weak_rate = round(float(weak_count / n_students * 100.0), 1)

        top_idx = scores.idxmax()
        top_scorer = str(enriched_df.loc[top_idx, "Name"])

        if mean_val < weak_threshold or weak_rate >= 35.0:
            status = "Critical Focus"
        elif weak_rate >= 15.0 or mean_val < weak_threshold + 10.0:
            status = "Moderate Watch"
        else:
            status = "Strong"

        rows.append(
            {
                "Subject": subj,
                "Mean_Score": mean_val,
                "Median_Score": median_val,
                "Std_Dev": std_val,
                "Min_Score": min_val,
                "Max_Score": max_val,
                "Pass_Rate_%": pass_rate,
                "Weak_Count": weak_count,
                "Weak_Rate_%": weak_rate,
                "Top_Scorer": top_scorer,
                "Status": status,
            }
        )

    summary_df = pd.DataFrame(rows, columns=columns)
    return summary_df.sort_values(by=["Mean_Score", "Weak_Rate_%"], ascending=[True, False]).reset_index(drop=True)


def compute_attendance_summary(enriched_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate student count, share, mean score, and pass rate per attendance band."""
    columns = [
        "Attendance_Band",
        "Student_Count",
        "Share_%",
        "Mean_Academic_Score",
        "Pass_Rate_%",
    ]
    if enriched_df.empty:
        return pd.DataFrame(columns=columns)

    total = len(enriched_df)
    rows: list[dict[str, Any]] = []
    for band in ATTENDANCE_BAND_ORDER:
        subset = enriched_df.loc[enriched_df["Attendance_Status"] == band]
        count = len(subset)
        share = round(count / total * 100.0, 1) if total > 0 else 0.0
        mean_score = round(float(subset["Average_Score"].mean()), 2) if count > 0 else 0.0
        pass_rate = (
            round(float((subset["Result"] == "Pass").mean() * 100.0), 1) if count > 0 else 0.0
        )
        rows.append(
            {
                "Attendance_Band": band,
                "Student_Count": count,
                "Share_%": share,
                "Mean_Academic_Score": mean_score,
                "Pass_Rate_%": pass_rate,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def compute_cohort_kpis(
    enriched_df: pd.DataFrame,
    subjects: list[str],
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    weak_threshold: float = DEFAULT_WEAK_THRESHOLD,
    attendance_threshold: float = DEFAULT_ATTENDANCE_THRESHOLD,
) -> dict[str, Any]:
    """Compute headline KPI metrics for the active filtered cohort."""
    if enriched_df.empty:
        return {
            "total_students": 0,
            "mean_score": 0.0,
            "median_score": 0.0,
            "mean_gpa": 0.0,
            "pass_rate": 0.0,
            "honors_count": 0,
            "intervention_count": 0,
            "mean_attendance": 0.0,
            "attendance_compliance_rate": 0.0,
            "low_attendance_count": 0,
            "attendance_score_corr": None,
            "top_student_name": "N/A",
            "top_student_score": 0.0,
            "weakest_subject_name": "N/A",
            "weakest_subject_mean": 0.0,
            "weakest_subject_weak_rate": 0.0,
            "strongest_subject_name": "N/A",
            "strongest_subject_mean": 0.0,
        }

    subject_summary = compute_subject_summary(
        enriched_df, subjects, pass_threshold=pass_threshold, weak_threshold=weak_threshold
    )
    weakest_row = subject_summary.iloc[0]
    strongest_row = subject_summary.iloc[-1]

    att = pd.to_numeric(enriched_df["Attendance"], errors="coerce")
    avg = pd.to_numeric(enriched_df["Average_Score"], errors="coerce")
    corr: float | None = None
    if len(enriched_df) >= 2 and float(att.std()) > 0.0 and float(avg.std()) > 0.0:
        corr = round(float(att.corr(avg)), 3)

    top_row = enriched_df.iloc[0]
    low_att_count = int((att < attendance_threshold).sum())
    total_students = len(enriched_df)

    return {
        "total_students": total_students,
        "mean_score": round(float(avg.mean()), 2),
        "median_score": round(float(avg.median()), 2),
        "mean_gpa": round(float(enriched_df["GPA"].mean()), 2),
        "pass_rate": round(float((enriched_df["Result"] == "Pass").mean() * 100.0), 1),
        "honors_count": int((enriched_df["Academic_Standing"] == "Honors").sum()),
        "intervention_count": int(enriched_df["Needs_Intervention"].sum()),
        "mean_attendance": round(float(att.mean()), 2),
        "attendance_compliance_rate": round(float((att >= attendance_threshold).mean() * 100.0), 1),
        "low_attendance_count": low_att_count,
        "attendance_score_corr": corr,
        "top_student_name": str(top_row["Name"]),
        "top_student_score": float(top_row["Average_Score"]),
        "weakest_subject_name": str(weakest_row["Subject"]),
        "weakest_subject_mean": float(weakest_row["Mean_Score"]),
        "weakest_subject_weak_rate": float(weakest_row["Weak_Rate_%"]),
        "strongest_subject_name": str(strongest_row["Subject"]),
        "strongest_subject_mean": float(strongest_row["Mean_Score"]),
    }


def generate_student_report(
    enriched_df: pd.DataFrame,
    student_id: str,
    subjects: list[str],
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    weak_threshold: float = DEFAULT_WEAK_THRESHOLD,
    attendance_threshold: float = DEFAULT_ATTENDANCE_THRESHOLD,
) -> dict[str, Any]:
    """Generate a structured diagnostic report and printable Markdown card for one student."""
    matches = enriched_df.loc[enriched_df["Student_ID"] == student_id]
    if matches.empty:
        raise KeyError(f"Student_ID '{student_id}' was not found in the active dataset.")

    student = matches.iloc[0]
    cohort_size = len(enriched_df)

    breakdown_rows: list[dict[str, Any]] = []
    weak_details: list[tuple[str, float, float]] = []
    strength_details: list[tuple[str, float]] = []

    for subj in subjects:
        score = float(student[subj])
        cohort_scores = pd.to_numeric(enriched_df[subj], errors="coerce").fillna(0.0)
        cohort_mean = round(float(cohort_scores.mean()), 2)
        delta = round(score - cohort_mean, 2)
        percentile = round(float((cohort_scores <= score).mean() * 100.0), 1)
        subj_grade = assign_grade(score)

        if score < weak_threshold:
            diagnostic = "Weak - Priority Focus"
            weak_details.append((subj, score, round(weak_threshold - score, 1)))
        elif score >= 85.0:
            diagnostic = "Strength"
            strength_details.append((subj, score))
        else:
            diagnostic = "On Track"

        breakdown_rows.append(
            {
                "Subject": subj,
                "Student_Score": round(score, 2),
                "Cohort_Mean": cohort_mean,
                "Delta_vs_Cohort": delta,
                "Subject_Grade": subj_grade,
                "Cohort_Percentile": percentile,
                "Diagnostic": diagnostic,
            }
        )

    breakdown_df = pd.DataFrame(breakdown_rows).sort_values(
        by="Student_Score", ascending=True
    ).reset_index(drop=True)

    recommendations: list[str] = []
    attendance_val = float(student["Attendance"])
    avg_val = float(student["Average_Score"])

    if weak_details:
        weak_str = ", ".join(
            f"{subj} ({score:.1f}%, {gap:.1f} pts below threshold)"
            for subj, score, gap in sorted(weak_details, key=lambda x: x[1])
        )
        recommendations.append(
            f"**Targeted Tutoring Needed:** Prioritize structured revision and practice assessments in {weak_str}."
        )
    else:
        recommendations.append(
            f"**No Weak Subjects Detected:** All {len(subjects)} subjects meet or exceed the {weak_threshold:.0f}% mastery threshold."
        )

    if attendance_val < attendance_threshold:
        att_gap = round(attendance_threshold - attendance_val, 1)
        recommendations.append(
            f"**Attendance Intervention:** Current attendance ({attendance_val:.1f}%) is {att_gap:.1f} percentage points below the {attendance_threshold:.0f}% policy minimum; schedule an advisor check-in."
        )
    elif attendance_val >= 90.0:
        recommendations.append(
            f"**Exemplary Attendance:** Consistent participation ({attendance_val:.1f}%) strongly supports academic stability."
        )
    else:
        recommendations.append(
            f"**Satisfactory Attendance:** Attendance ({attendance_val:.1f}%) meets policy requirements; aiming for 90%+ can boost exam readiness."
        )

    if avg_val < pass_threshold:
        recommendations.append(
            f"**Academic Recovery Plan:** Overall average ({avg_val:.1f}%) is below the {pass_threshold:.0f}% passing benchmark; establish weekly milestone goals."
        )
    elif strength_details:
        top_subj, top_score = max(strength_details, key=lambda x: x[1])
        recommendations.append(
            f"**Leverage Core Strengths:** Excellent mastery in {top_subj} ({top_score:.1f}%) provides strong momentum for peer mentoring or advanced coursework."
        )
    else:
        recommendations.append(
            f"**Steady Progression:** Focus on lifting {student['Weakest_Subject']} to close the gap toward the next grade tier."
        )

    md_lines = [
        f"# Student Academic Performance Report: {student['Name']} ({student['Student_ID']})",
        "",
        f"- **Class / Section:** {student['Class']} | **Term:** {student['Term']}",
        f"- **Cohort Rank:** #{int(student['Rank'])} of {cohort_size}",
        f"- **Total Marks:** {float(student['Total_Marks']):.1f} / {float(student['Max_Marks']):.0f}",
        f"- **Overall Average:** {avg_val:.2f}% | **Grade:** {student['Grade']} | **GPA:** {float(student['GPA']):.2f}",
        f"- **Attendance:** {attendance_val:.1f}% ({student['Attendance_Status']})",
        f"- **Academic Standing:** {student['Academic_Standing']} ({student['Result']})",
        f"- **Strongest Subject:** {student['Strongest_Subject']} | **Weakest Subject:** {student['Weakest_Subject']}",
        f"- **Weak Subjects (< {weak_threshold:.0f}%):** {student['Weak_Subjects']}",
        "",
        "## Subject Breakdown",
        "",
        "| Subject | Score | Cohort Mean | Delta | Grade | Percentile | Diagnostic |",
        "| --- | ---: | ---: | ---: | :---: | ---: | --- |",
    ]
    for _, row in breakdown_df.iterrows():
        md_lines.append(
            f"| {row['Subject']} | {row['Student_Score']:.1f} | {row['Cohort_Mean']:.1f} | "
            f"{row['Delta_vs_Cohort']:+.1f} | {row['Subject_Grade']} | {row['Cohort_Percentile']:.0f}% | {row['Diagnostic']} |"
        )
    md_lines.extend(["", "## Advisor Recommendations", ""])
    for rec in recommendations:
        md_lines.append(f"- {rec.replace('**', '')}")

    return {
        "student_id": str(student["Student_ID"]),
        "name": str(student["Name"]),
        "class_name": str(student["Class"]),
        "term": str(student["Term"]),
        "rank": int(student["Rank"]),
        "cohort_size": cohort_size,
        "total_marks": float(student["Total_Marks"]),
        "max_marks": float(student["Max_Marks"]),
        "average_score": avg_val,
        "grade": str(student["Grade"]),
        "gpa": float(student["GPA"]),
        "attendance": attendance_val,
        "attendance_status": str(student["Attendance_Status"]),
        "result": str(student["Result"]),
        "standing": str(student["Academic_Standing"]),
        "strongest_subject": str(student["Strongest_Subject"]),
        "weakest_subject": str(student["Weakest_Subject"]),
        "weak_subjects": str(student["Weak_Subjects"]),
        "weak_subject_count": int(student["Weak_Subject_Count"]),
        "subject_breakdown": breakdown_df,
        "recommendations": recommendations,
        "markdown_report": "\n".join(md_lines),
    }
