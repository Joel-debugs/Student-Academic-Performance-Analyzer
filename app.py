"""Student Academic Performance Analyzer — Interactive Streamlit Dashboard."""

from __future__ import annotations

import hashlib

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.analytics import (
    compute_attendance_summary,
    compute_cohort_kpis,
    compute_subject_summary,
    enrich_student_data,
    generate_student_report,
)
from src.config import (
    DEFAULT_ATTENDANCE_THRESHOLD,
    DEFAULT_PASS_THRESHOLD,
    DEFAULT_WEAK_THRESHOLD,
    GRADE_ORDER,
)
from src.data_manager import (
    add_or_update_student,
    detect_and_normalize_schema,
    generate_template_csv,
    load_sample_data,
    next_student_id,
    parse_uploaded_csv,
)
from src.styles import (
    inject_custom_css,
    render_hero_header,
    render_insight_callout,
    render_student_report_card_header,
)
from src.visualizations import (
    plot_attendance_analysis,
    plot_grade_and_cohort_overview,
    plot_student_subject_comparison,
    plot_subject_performance,
)

st.set_page_config(
    page_title="Student Academic Performance Analyzer",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state() -> None:
    """Initialize sample dataset and metadata in Streamlit session_state."""
    if "raw_students_df" not in st.session_state:
        sample_df, sample_subjects = load_sample_data()
        st.session_state["raw_students_df"] = sample_df
        st.session_state["subjects"] = sample_subjects
        st.session_state["dataset_source"] = "Sample Academic Dataset"
        st.session_state["last_uploaded_sig"] = None
        st.session_state["upload_warnings"] = []


def _render_sidebar(raw_df: pd.DataFrame, subjects: list[str]) -> dict:
    """Render sidebar controls for data upload, evaluation thresholds, and filters."""
    with st.sidebar:
        st.header("⚙️ Analyzer Controls")

        with st.expander("📁 Dataset & CSV Upload", expanded=True):
            uploaded_file = st.file_uploader(
                "Upload Student CSV",
                type=["csv"],
                help="CSV should include student metadata and numeric subject score columns (0-100).",
            )
            if uploaded_file is not None:
                raw_bytes = uploaded_file.getvalue()
                sig = (
                    uploaded_file.name,
                    len(raw_bytes),
                    hashlib.md5(raw_bytes).hexdigest(),
                )
                if sig != st.session_state.get("last_uploaded_sig"):
                    try:
                        parsed_df, parsed_subjects, warnings = parse_uploaded_csv(uploaded_file)
                        st.session_state["raw_students_df"] = parsed_df
                        st.session_state["subjects"] = parsed_subjects
                        st.session_state["dataset_source"] = f"Uploaded: {uploaded_file.name}"
                        st.session_state["last_uploaded_sig"] = sig
                        st.session_state["upload_warnings"] = warnings
                        st.toast(
                            f"Loaded {len(parsed_df)} students across {len(parsed_subjects)} subjects.",
                            icon="✅",
                        )
                        st.rerun()
                    except ValueError as exc:
                        st.error(f"Upload failed: {exc}")

            for warn_msg in st.session_state.get("upload_warnings", []):
                st.warning(warn_msg)

            st.download_button(
                label="📥 Download CSV Template",
                data=generate_template_csv(subjects),
                file_name="student_academic_template.csv",
                mime="text/csv",
                width="stretch",
            )
            if st.button("🔄 Reset to Sample Dataset", width="stretch"):
                sample_df, sample_subjects = load_sample_data()
                st.session_state["raw_students_df"] = sample_df
                st.session_state["subjects"] = sample_subjects
                st.session_state["dataset_source"] = "Sample Academic Dataset"
                st.session_state["last_uploaded_sig"] = None
                st.session_state["upload_warnings"] = []
                st.toast("Restored built-in 32-student sample dataset.", icon="🔄")
                st.rerun()

        with st.expander("🎯 Evaluation Thresholds", expanded=False):
            pass_threshold = float(
                st.slider(
                    "Passing Average Threshold (%)",
                    min_value=35,
                    max_value=70,
                    value=int(DEFAULT_PASS_THRESHOLD),
                    step=1,
                )
            )
            weak_threshold = float(
                st.slider(
                    "Weak Subject Threshold (%)",
                    min_value=40,
                    max_value=80,
                    value=int(DEFAULT_WEAK_THRESHOLD),
                    step=1,
                )
            )
            attendance_threshold = float(
                st.slider(
                    "Minimum Attendance Policy (%)",
                    min_value=50,
                    max_value=95,
                    value=int(DEFAULT_ATTENDANCE_THRESHOLD),
                    step=1,
                )
            )

        # Compute full cohort enrichment to populate filter bounds & choices accurately.
        full_enriched = enrich_student_data(
            raw_df,
            subjects,
            pass_threshold=pass_threshold,
            weak_threshold=weak_threshold,
            attendance_threshold=attendance_threshold,
        )

        st.subheader("🔍 Cohort Filters")
        search_query = st.text_input(
            "Search Name or Student ID",
            placeholder="e.g. Aarav or STU-1004",
        )

        class_options = sorted(full_enriched["Class"].dropna().astype(str).unique().tolist())
        selected_classes = st.multiselect(
            "Class / Section",
            options=class_options,
            default=class_options,
        )

        term_options = sorted(full_enriched["Term"].dropna().astype(str).unique().tolist())
        selected_terms = st.multiselect(
            "Term / Exam Period",
            options=term_options,
            default=term_options,
        )

        available_grades = [
            grade for grade in GRADE_ORDER if grade in set(full_enriched["Grade"].tolist())
        ]
        selected_grades = st.multiselect(
            "Letter Grade",
            options=available_grades,
            default=available_grades,
        )

        score_range = st.slider(
            "Average Score Range (%)",
            min_value=0.0,
            max_value=100.0,
            value=(0.0, 100.0),
            step=1.0,
        )
        attendance_range = st.slider(
            "Attendance Range (%)",
            min_value=0.0,
            max_value=100.0,
            value=(0.0, 100.0),
            step=1.0,
        )
        intervention_only = st.checkbox(
            "Show only At-Risk / Intervention Students",
            value=False,
        )

    return {
        "pass_threshold": pass_threshold,
        "weak_threshold": weak_threshold,
        "attendance_threshold": attendance_threshold,
        "full_enriched": full_enriched,
        "search_query": search_query.strip(),
        "selected_classes": selected_classes,
        "selected_terms": selected_terms,
        "selected_grades": selected_grades,
        "score_range": score_range,
        "attendance_range": attendance_range,
        "intervention_only": intervention_only,
    }


def _apply_filters(full_enriched: pd.DataFrame, raw_df: pd.DataFrame, subjects: list[str], cfg: dict) -> pd.DataFrame:
    """Filter cohort rows and recompute cohort ranks & metrics on the active subset."""
    if full_enriched.empty:
        return full_enriched

    mask = pd.Series(True, index=full_enriched.index)
    if cfg["search_query"]:
        q = cfg["search_query"]
        mask &= (
            full_enriched["Name"].astype(str).str.contains(q, case=False, na=False, regex=False)
            | full_enriched["Student_ID"].astype(str).str.contains(q, case=False, na=False, regex=False)
        )

    if cfg["selected_classes"]:
        mask &= full_enriched["Class"].astype(str).isin(cfg["selected_classes"])
    else:
        mask &= False

    if cfg["selected_terms"]:
        mask &= full_enriched["Term"].astype(str).isin(cfg["selected_terms"])
    else:
        mask &= False

    if cfg["selected_grades"]:
        mask &= full_enriched["Grade"].astype(str).isin(cfg["selected_grades"])
    else:
        mask &= False

    min_score, max_score = cfg["score_range"]
    mask &= full_enriched["Average_Score"].between(min_score, max_score)

    min_att, max_att = cfg["attendance_range"]
    mask &= full_enriched["Attendance"].between(min_att, max_att)

    if cfg["intervention_only"]:
        mask &= full_enriched["Needs_Intervention"]

    matched_ids = set(full_enriched.loc[mask, "Student_ID"].tolist())
    filtered_raw = raw_df.loc[raw_df["Student_ID"].isin(matched_ids)].copy()

    return enrich_student_data(
        filtered_raw,
        subjects,
        pass_threshold=cfg["pass_threshold"],
        weak_threshold=cfg["weak_threshold"],
        attendance_threshold=cfg["attendance_threshold"],
    )


def _render_kpi_strip(kpis: dict, full_count: int, attendance_threshold: float) -> None:
    """Render top-level cohort KPI metric cards."""
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Students Analyzed",
        f"{kpis['total_students']}",
        delta=f"of {full_count} total",
        delta_color="off",
        border=True,
    )
    c2.metric(
        "Cohort Average",
        f"{kpis['mean_score']:.1f}%",
        delta=f"GPA {kpis['mean_gpa']:.2f} | Med {kpis['median_score']:.1f}%",
        delta_color="off",
        border=True,
    )
    c3.metric(
        "Pass Rate",
        f"{kpis['pass_rate']:.1f}%",
        delta=f"{kpis['intervention_count']} need focus",
        delta_color="inverse" if kpis["intervention_count"] > 0 else "normal",
        border=True,
    )
    c4.metric(
        "Mean Attendance",
        f"{kpis['mean_attendance']:.1f}%",
        delta=f"{kpis['attendance_compliance_rate']:.0f}% >= {attendance_threshold:.0f}%",
        delta_color="normal",
        border=True,
    )
    c5.metric(
        "Weakest Subject",
        kpis["weakest_subject_name"],
        delta=f"Avg {kpis['weakest_subject_mean']:.1f}% ({kpis['weakest_subject_weak_rate']:.0f}% weak)",
        delta_color="off",
        border=True,
    )


def _render_overview_tab(filtered_df: pd.DataFrame, subjects: list[str]) -> None:
    """Render Executive Overview tab with charts, watchlists, and full student table."""
    fig = plot_grade_and_cohort_overview(filtered_df)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    col_top, col_risk = st.columns(2)
    with col_top:
        with st.container(border=True):
            st.subheader("🏆 Top Performers")
            top_df = filtered_df.head(5)[
                ["Rank", "Student_ID", "Name", "Class", "Average_Score", "Grade", "Attendance"]
            ]
            st.dataframe(
                top_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Average_Score": st.column_config.NumberColumn("Avg (%)", format="%.1f%%"),
                    "Attendance": st.column_config.NumberColumn("Attendance", format="%.1f%%"),
                },
            )

    with col_risk:
        with st.container(border=True):
            st.subheader("🚨 Early Warning Watchlist")
            risk_df = filtered_df.loc[filtered_df["Needs_Intervention"]].sort_values(
                by=["Average_Score", "Attendance"], ascending=[True, True]
            )
            if risk_df.empty:
                st.success("All students in the current filter are in Good Standing or Honors.")
            else:
                st.dataframe(
                    risk_df[
                        [
                            "Student_ID",
                            "Name",
                            "Average_Score",
                            "Attendance",
                            "Weak_Subjects",
                            "Academic_Standing",
                        ]
                    ],
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Average_Score": st.column_config.NumberColumn("Avg (%)", format="%.1f%%"),
                        "Attendance": st.column_config.NumberColumn("Attendance", format="%.1f%%"),
                    },
                )

    st.subheader("📋 Complete Student Performance Roster")
    display_cols = [
        "Rank",
        "Student_ID",
        "Name",
        "Class",
        "Term",
        *subjects,
        "Total_Marks",
        "Average_Score",
        "Grade",
        "GPA",
        "Attendance",
        "Attendance_Status",
        "Weak_Subjects",
        "Academic_Standing",
    ]
    st.dataframe(
        filtered_df[display_cols],
        hide_index=True,
        width="stretch",
        column_config={
            "Average_Score": st.column_config.ProgressColumn(
                "Average Score",
                min_value=0.0,
                max_value=100.0,
                format="%.1f%%",
            ),
            "Attendance": st.column_config.ProgressColumn(
                "Attendance %",
                min_value=0.0,
                max_value=100.0,
                format="%.1f%%",
            ),
            "Total_Marks": st.column_config.NumberColumn("Total", format="%.1f"),
            "GPA": st.column_config.NumberColumn("GPA", format="%.2f"),
        },
    )
    st.download_button(
        label="⬇️ Export Filtered Cohort Performance (CSV)",
        data=filtered_df[display_cols].to_csv(index=False),
        file_name="filtered_student_performance.csv",
        mime="text/csv",
    )


def _render_subject_tab(
    filtered_df: pd.DataFrame,
    subject_summary_df: pd.DataFrame,
    subjects: list[str],
    kpis: dict,
    weak_threshold: float,
) -> None:
    """Render Subject & Weak-Area Analysis tab."""
    weak_name = kpis["weakest_subject_name"]
    weak_mean = kpis["weakest_subject_mean"]
    weak_rate = kpis["weakest_subject_weak_rate"]
    strong_name = kpis["strongest_subject_name"]
    strong_mean = kpis["strongest_subject_mean"]

    variant = "danger" if weak_rate >= 35.0 or weak_mean < weak_threshold else "info"
    render_insight_callout(
        title="Subject Diagnostic Summary",
        message=(
            f"{weak_name} is currently the most challenging subject with a cohort mean of "
            f"{weak_mean:.1f}% ({weak_rate:.1f}% of students below {weak_threshold:.0f}%). "
            f"By contrast, {strong_name} leads with a cohort mean of {strong_mean:.1f}%."
        ),
        variant=variant,
    )

    fig = plot_subject_performance(subject_summary_df, filtered_df, subjects, weak_threshold)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    st.subheader("📊 Subject-Wise Statistical Summary")
    st.dataframe(
        subject_summary_df,
        hide_index=True,
        width="stretch",
        column_config={
            "Mean_Score": st.column_config.ProgressColumn(
                "Mean Score", min_value=0.0, max_value=100.0, format="%.1f%%"
            ),
            "Weak_Rate_%": st.column_config.ProgressColumn(
                "Weak Rate (%)", min_value=0.0, max_value=100.0, format="%.1f%%"
            ),
            "Pass_Rate_%": st.column_config.NumberColumn("Pass Rate", format="%.1f%%"),
        },
    )

    st.subheader("🔎 Subject Weak-Student Drill-Down")
    default_subj = weak_name if weak_name in subjects else subjects[0]
    selected_subj = st.selectbox(
        "Inspect students scoring below weak threshold in:",
        options=subjects,
        index=subjects.index(default_subj),
    )
    struggling_df = filtered_df.loc[filtered_df[selected_subj] < weak_threshold].sort_values(
        by=selected_subj, ascending=True
    )

    if struggling_df.empty:
        st.success(
            f"Zero students in the active cohort scored below {weak_threshold:.0f}% in {selected_subj}."
        )
    else:
        st.warning(
            f"{len(struggling_df)} of {len(filtered_df)} students scored below "
            f"{weak_threshold:.0f}% in {selected_subj}."
        )
        drill_cols = [
            "Student_ID",
            "Name",
            "Class",
            selected_subj,
            "Average_Score",
            "Attendance",
            "Academic_Standing",
        ]
        st.dataframe(
            struggling_df[drill_cols],
            hide_index=True,
            width="stretch",
            column_config={
                selected_subj: st.column_config.NumberColumn(f"{selected_subj} Score", format="%.1f"),
                "Average_Score": st.column_config.NumberColumn("Overall Avg", format="%.1f%%"),
                "Attendance": st.column_config.NumberColumn("Attendance", format="%.1f%%"),
            },
        )
        st.download_button(
            label=f"⬇️ Export {selected_subj} Weak-Student Roster (CSV)",
            data=struggling_df[drill_cols].to_csv(index=False),
            file_name=f"weak_students_{selected_subj.lower().replace(' ', '_')}.csv",
            mime="text/csv",
        )


def _render_attendance_tab(
    filtered_df: pd.DataFrame,
    attendance_summary_df: pd.DataFrame,
    kpis: dict,
    attendance_threshold: float,
    weak_threshold: float,
) -> None:
    """Render Attendance Analytics tab."""
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean Attendance", f"{kpis['mean_attendance']:.1f}%", border=True)
    c2.metric(
        f"Meeting {attendance_threshold:.0f}% Policy",
        f"{kpis['attendance_compliance_rate']:.1f}%",
        border=True,
    )
    c3.metric(
        "Below Policy Threshold",
        f"{kpis['low_attendance_count']} students",
        delta_color="inverse" if kpis["low_attendance_count"] > 0 else "normal",
        border=True,
    )
    corr_val = kpis["attendance_score_corr"]
    corr_display = f"{corr_val:+.3f}" if corr_val is not None else "N/A"
    c4.metric("Attendance-Score Correlation (r)", corr_display, border=True)

    if corr_val is not None:
        strength = (
            "strong positive"
            if corr_val >= 0.65
            else ("moderate positive" if corr_val >= 0.35 else "mild")
        )
        render_insight_callout(
            title="Attendance Impact Insight",
            message=(
                f"Pearson correlation between Attendance % and Average Score is r = {corr_val:+.3f} "
                f"({strength} relationship). {kpis['low_attendance_count']} student(s) currently fall "
                f"below the {attendance_threshold:.0f}% attendance requirement."
            ),
            variant="warning" if kpis["low_attendance_count"] > 0 else "success",
        )

    fig = plot_attendance_analysis(
        filtered_df, attendance_summary_df, attendance_threshold, weak_threshold
    )
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    col_band, col_low = st.columns(2)
    with col_band:
        with st.container(border=True):
            st.subheader("📈 Performance by Attendance Band")
            st.dataframe(
                attendance_summary_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Share_%": st.column_config.NumberColumn("Cohort Share", format="%.1f%%"),
                    "Mean_Academic_Score": st.column_config.NumberColumn("Mean Score", format="%.1f%%"),
                    "Pass_Rate_%": st.column_config.NumberColumn("Pass Rate", format="%.1f%%"),
                },
            )

    with col_low:
        with st.container(border=True):
            st.subheader(f"⚠️ Attendance Below {attendance_threshold:.0f}%")
            low_att_df = filtered_df.loc[filtered_df["Attendance"] < attendance_threshold].sort_values(
                by="Attendance", ascending=True
            )
            if low_att_df.empty:
                st.success(f"All students meet the {attendance_threshold:.0f}% attendance policy.")
            else:
                low_cols = [
                    "Student_ID",
                    "Name",
                    "Class",
                    "Attendance",
                    "Attendance_Status",
                    "Average_Score",
                    "Grade",
                ]
                st.dataframe(
                    low_att_df[low_cols],
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Attendance": st.column_config.NumberColumn("Attendance", format="%.1f%%"),
                        "Average_Score": st.column_config.NumberColumn("Avg Score", format="%.1f%%"),
                    },
                )
                st.download_button(
                    label="⬇️ Export Low-Attendance Roster (CSV)",
                    data=low_att_df[low_cols].to_csv(index=False),
                    file_name="low_attendance_students.csv",
                    mime="text/csv",
                )


def _render_student_report_tab(
    filtered_df: pd.DataFrame,
    subjects: list[str],
    pass_threshold: float,
    weak_threshold: float,
    attendance_threshold: float,
) -> None:
    """Render individual student diagnostic report card and exports."""
    sorted_students = filtered_df.sort_values(by=["Rank", "Name"]).reset_index(drop=True)
    student_ids = sorted_students["Student_ID"].tolist()
    label_map = {
        row["Student_ID"]: (
            f"{row['Student_ID']} — {row['Name']} "
            f"({row['Class']} | Avg: {row['Average_Score']:.1f}% | Grade: {row['Grade']})"
        )
        for _, row in sorted_students.iterrows()
    }

    selected_id = st.selectbox(
        "Select a student for detailed performance diagnostics:",
        options=student_ids,
        format_func=lambda sid: label_map[sid],
    )

    report = generate_student_report(
        filtered_df,
        selected_id,
        subjects,
        pass_threshold=pass_threshold,
        weak_threshold=weak_threshold,
        attendance_threshold=attendance_threshold,
    )

    render_student_report_card_header(report)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cohort Rank", f"#{report['rank']} / {report['cohort_size']}", border=True)
    m2.metric("Strongest Subject", report["strongest_subject"], border=True)
    m3.metric("Weakest Subject", report["weakest_subject"], border=True)
    m4.metric(
        "Weak Subjects",
        f"{report['weak_subject_count']} of {len(subjects)}",
        delta=report["weak_subjects"] if report["weak_subject_count"] > 0 else "All above threshold",
        delta_color="inverse" if report["weak_subject_count"] > 0 else "normal",
        border=True,
    )

    fig = plot_student_subject_comparison(report["subject_breakdown"], report["name"], weak_threshold)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    col_table, col_rec = st.columns([3, 2])
    with col_table:
        st.subheader("📑 Subject-by-Subject Diagnostic")
        st.dataframe(
            report["subject_breakdown"],
            hide_index=True,
            width="stretch",
            column_config={
                "Student_Score": st.column_config.ProgressColumn(
                    "Score", min_value=0.0, max_value=100.0, format="%.1f%%"
                ),
                "Cohort_Mean": st.column_config.NumberColumn("Cohort Mean", format="%.1f"),
                "Delta_vs_Cohort": st.column_config.NumberColumn("Delta", format="%+.1f"),
                "Cohort_Percentile": st.column_config.NumberColumn("Percentile", format="%.0f%%"),
            },
        )

    with col_rec:
        with st.container(border=True):
            st.subheader("💡 Advisor Recommendations")
            for rec in report["recommendations"]:
                st.markdown(f"- {rec}")

            st.divider()
            st.download_button(
                label="⬇️ Export Student Subject CSV",
                data=report["subject_breakdown"].to_csv(index=False),
                file_name=f"{report['student_id']}_subject_report.csv",
                mime="text/csv",
                width="stretch",
            )
            st.download_button(
                label="📄 Download Report Card (.md)",
                data=report["markdown_report"],
                file_name=f"{report['student_id']}_report_card.md",
                mime="text/markdown",
                width="stretch",
            )


def _render_data_hub_tab(
    raw_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    subject_summary_df: pd.DataFrame,
    subjects: list[str],
) -> None:
    """Render Data Entry form, inline st.data_editor, and Bulk CSV Export center."""
    st.subheader("➕ Add or Update a Student Record")
    st.caption(
        "Enter a new Student ID to append a record, or reuse an existing Student ID (e.g., STU-1001) to update it."
    )

    default_id = next_student_id(raw_df)
    default_class = (
        str(raw_df["Class"].iloc[0])
        if not raw_df.empty and "Class" in raw_df.columns
        else "Grade 10 - A"
    )

    with st.form("student_entry_form", clear_on_submit=False):
        c_id, c_name, c_class, c_term, c_att = st.columns([1.1, 1.8, 1.3, 1.0, 1.0])
        student_id = c_id.text_input("Student ID", value=default_id)
        name = c_name.text_input("Student Name", placeholder="e.g. Riya Verma")
        class_name = c_class.text_input("Class / Section", value=default_class)
        term_name = c_term.selectbox("Term", options=["Term 1", "Term 2", "Final"])
        attendance = c_att.number_input(
            "Attendance (%)", min_value=0.0, max_value=100.0, value=88.0, step=0.5
        )

        st.markdown("**Subject Marks (0 - 100)**")
        subject_scores: dict[str, float] = {}
        num_cols = min(3, max(len(subjects), 1))
        grid_cols = st.columns(num_cols)
        for idx, subj in enumerate(subjects):
            with grid_cols[idx % num_cols]:
                subject_scores[subj] = float(
                    st.number_input(
                        subj,
                        min_value=0.0,
                        max_value=100.0,
                        value=75.0,
                        step=1.0,
                        key=f"entry_score_{subj}",
                    )
                )

        submitted = st.form_submit_button("Save Student Record", type="primary")
        if submitted:
            if not name.strip():
                st.error("Please enter a Student Name before saving.")
            else:
                record = {
                    "Student_ID": student_id,
                    "Name": name,
                    "Class": class_name,
                    "Term": term_name,
                    "Attendance": attendance,
                    **subject_scores,
                }
                updated_df, action = add_or_update_student(raw_df, record, subjects)
                st.session_state["raw_students_df"] = updated_df
                st.toast(f"Student {name.strip()} ({student_id.strip()}) {action}.", icon="✅")
                st.rerun()

    st.divider()
    st.subheader("📝 Interactive Spreadsheet Editor")
    st.caption(
        "Edit any cell directly, add rows at the bottom, or select and delete rows, then click Apply."
    )

    editor_col_config = {
        "Attendance": st.column_config.NumberColumn("Attendance (%)", min_value=0.0, max_value=100.0, step=0.5),
        **{
            subj: st.column_config.NumberColumn(subj, min_value=0.0, max_value=100.0, step=1.0)
            for subj in subjects
        },
    }
    edited_df = st.data_editor(
        raw_df,
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        column_config=editor_col_config,
        key="inline_student_editor",
    )

    if st.button("💾 Apply Spreadsheet Edits", type="secondary"):
        try:
            clean_df, clean_subjects, warnings = detect_and_normalize_schema(edited_df)
            st.session_state["raw_students_df"] = clean_df
            st.session_state["subjects"] = clean_subjects
            for w in warnings:
                st.toast(w, icon="⚠️")
            st.toast(f"Saved {len(clean_df)} student records.", icon="💾")
            st.rerun()
        except ValueError as exc:
            st.error(f"Could not apply edits: {exc}")

    st.divider()
    st.subheader("📦 Bulk CSV Export Center")
    e1, e2, e3 = st.columns(3)

    with e1:
        with st.container(border=True):
            st.markdown("**Enriched Cohort Data**")
            st.caption("Includes marks, averages, grades, GPA, ranks, and weak-subject tags.")
            st.download_button(
                label="⬇️ Download Cohort CSV",
                data=filtered_df.to_csv(index=False) if not filtered_df.empty else "",
                file_name="cohort_academic_analytics.csv",
                mime="text/csv",
                disabled=filtered_df.empty,
                width="stretch",
            )

    with e2:
        with st.container(border=True):
            st.markdown("**Subject Summary Report**")
            st.caption("Subject means, medians, spread, pass rates, and weak-student rates.")
            st.download_button(
                label="⬇️ Download Subject Summary CSV",
                data=subject_summary_df.to_csv(index=False) if not subject_summary_df.empty else "",
                file_name="subject_summary_analytics.csv",
                mime="text/csv",
                disabled=subject_summary_df.empty,
                width="stretch",
            )

    with e3:
        with st.container(border=True):
            st.markdown("**Intervention Watchlist**")
            st.caption("Filtered roster of At-Risk and Fail students needing follow-up.")
            watchlist_df = (
                filtered_df.loc[filtered_df["Needs_Intervention"]]
                if not filtered_df.empty
                else pd.DataFrame()
            )
            st.download_button(
                label="⬇️ Download Watchlist CSV",
                data=watchlist_df.to_csv(index=False) if not watchlist_df.empty else "",
                file_name="intervention_watchlist.csv",
                mime="text/csv",
                disabled=watchlist_df.empty,
                width="stretch",
            )


def main() -> None:
    """Entrypoint for the Student Academic Performance Analyzer Streamlit app."""
    inject_custom_css()
    _init_session_state()

    raw_df: pd.DataFrame = st.session_state["raw_students_df"]
    subjects: list[str] = st.session_state["subjects"]

    cfg = _render_sidebar(raw_df, subjects)
    filtered_df = _apply_filters(cfg["full_enriched"], raw_df, subjects, cfg)

    render_hero_header(
        source_name=st.session_state.get("dataset_source", "Sample Academic Dataset"),
        total_records=len(cfg["full_enriched"]),
        filtered_records=len(filtered_df),
        num_subjects=len(subjects),
    )

    kpis = compute_cohort_kpis(
        filtered_df,
        subjects,
        pass_threshold=cfg["pass_threshold"],
        weak_threshold=cfg["weak_threshold"],
        attendance_threshold=cfg["attendance_threshold"],
    )
    subject_summary_df = compute_subject_summary(
        filtered_df,
        subjects,
        pass_threshold=cfg["pass_threshold"],
        weak_threshold=cfg["weak_threshold"],
    )
    attendance_summary_df = compute_attendance_summary(filtered_df)

    if not filtered_df.empty:
        _render_kpi_strip(kpis, len(cfg["full_enriched"]), cfg["attendance_threshold"])
    else:
        st.warning(
            "No student records match the current sidebar filters. Broaden your filter selection "
            "or add/upload students in the Data Entry & Export Hub tab."
        )

    tabs = st.tabs(
        [
            "📊 Executive Overview",
            "📚 Subject & Weak-Area Analysis",
            "📅 Attendance Analytics",
            "🧑‍🎓 Student-Wise Report",
            "➕ Data Entry & Export Hub",
        ]
    )

    with tabs[0]:
        if filtered_df.empty:
            st.info("Adjust sidebar filters to display cohort overview analytics.")
        else:
            _render_overview_tab(filtered_df, subjects)

    with tabs[1]:
        if filtered_df.empty:
            st.info("Adjust sidebar filters to display subject-wise analytics.")
        else:
            _render_subject_tab(
                filtered_df,
                subject_summary_df,
                subjects,
                kpis,
                cfg["weak_threshold"],
            )

    with tabs[2]:
        if filtered_df.empty:
            st.info("Adjust sidebar filters to display attendance analytics.")
        else:
            _render_attendance_tab(
                filtered_df,
                attendance_summary_df,
                kpis,
                cfg["attendance_threshold"],
                cfg["weak_threshold"],
            )

    with tabs[3]:
        if filtered_df.empty:
            st.info("Adjust sidebar filters to select a student and view their report.")
        else:
            _render_student_report_tab(
                filtered_df,
                subjects,
                cfg["pass_threshold"],
                cfg["weak_threshold"],
                cfg["attendance_threshold"],
            )

    with tabs[4]:
        _render_data_hub_tab(raw_df, filtered_df, subject_summary_df, subjects)


if __name__ == "__main__":
    main()
