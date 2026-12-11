"""Unit and headless Streamlit AppTest integration tests for the Academic Performance Analyzer."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

import matplotlib.figure
import matplotlib.pyplot as plt
import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import (
    assign_gpa,
    assign_grade,
    classify_attendance,
    compute_attendance_summary,
    compute_cohort_kpis,
    compute_subject_summary,
    enrich_student_data,
    generate_student_report,
)
from src.data_manager import (
    add_or_update_student,
    detect_and_normalize_schema,
    generate_template_csv,
    load_sample_data,
    next_student_id,
    parse_uploaded_csv,
)
from src.visualizations import (
    plot_attendance_analysis,
    plot_grade_and_cohort_overview,
    plot_student_subject_comparison,
    plot_subject_performance,
)


class TestDataManager(unittest.TestCase):
    """Tests for sample loading, CSV normalization, templates, and CRUD."""

    def test_load_sample_data_shape_and_bounds(self) -> None:
        df, subjects = load_sample_data()
        self.assertEqual(len(df), 32)
        self.assertEqual(
            subjects,
            ["Mathematics", "Physics", "Chemistry", "Computer Science", "English", "History"],
        )
        self.assertTrue((df["Attendance"].between(0.0, 100.0)).all())
        for subj in subjects:
            self.assertTrue((df[subj].between(0.0, 100.0)).all())

    def test_detect_and_normalize_aliases_clamping_and_calculated_cols(self) -> None:
        raw_df = pd.DataFrame(
            {
                "roll_no": ["R-01", "R-02"],
                "student_name": ["Alice", "Bob"],
                "attendance_%": [105.0, -4.0],
                "Mathematics": [95, 45],
                "English": [88, 120],
                "Average_Score": [91.5, 82.5],  # Exported computed column should be ignored
                "Grade": ["A+", "A"],
            }
        )
        clean_df, subjects, warnings = detect_and_normalize_schema(raw_df)
        self.assertEqual(subjects, ["Mathematics", "English"])
        self.assertListEqual(clean_df["Student_ID"].tolist(), ["R-01", "R-02"])
        self.assertListEqual(clean_df["Name"].tolist(), ["Alice", "Bob"])
        self.assertEqual(clean_df["Attendance"].tolist(), [100.0, 0.0])
        self.assertEqual(clean_df["English"].tolist(), [88.0, 100.0])
        self.assertTrue(any("computed export columns" in w for w in warnings))
        self.assertTrue(any("clamped" in w for w in warnings))

    def test_parse_uploaded_csv_and_template(self) -> None:
        template_csv = generate_template_csv(["Math", "Science"])
        fake_upload = io.BytesIO(template_csv.encode("utf-8"))
        parsed_df, subjects, _ = parse_uploaded_csv(fake_upload)
        self.assertEqual(len(parsed_df), 3)
        self.assertEqual(subjects, ["Math", "Science"])

    def test_add_and_update_student(self) -> None:
        df, subjects = load_sample_data()
        new_id = next_student_id(df)
        self.assertEqual(new_id, "STU-1033")

        new_record = {
            "Student_ID": new_id,
            "Name": "Riya Verma",
            "Class": "Grade 10 - A",
            "Term": "Term 1",
            "Attendance": 93.0,
            **{s: 88.0 for s in subjects},
        }
        added_df, action_add = add_or_update_student(df, new_record, subjects)
        self.assertEqual(action_add, "added")
        self.assertEqual(len(added_df), 33)

        update_record = {**new_record, "Attendance": 97.5, "Mathematics": 96.0}
        updated_df, action_upd = add_or_update_student(added_df, update_record, subjects)
        self.assertEqual(action_upd, "updated")
        self.assertEqual(len(updated_df), 33)
        row = updated_df.loc[updated_df["Student_ID"] == new_id].iloc[0]
        self.assertEqual(float(row["Mathematics"]), 96.0)
        self.assertEqual(float(row["Attendance"]), 97.5)


class TestAnalytics(unittest.TestCase):
    """Tests for grading, attendance classification, KPIs, and student reports."""

    def test_grade_gpa_and_attendance_helpers(self) -> None:
        self.assertEqual(assign_grade(92.0), "A+")
        self.assertEqual(assign_gpa(92.0), 4.0)
        self.assertEqual(assign_grade(74.0), "B")
        self.assertEqual(assign_grade(49.9), "F")
        self.assertEqual(classify_attendance(91.0, 75.0), "Excellent")
        self.assertEqual(classify_attendance(78.0, 75.0), "Satisfactory")
        self.assertEqual(classify_attendance(65.0, 75.0), "Low")
        self.assertEqual(classify_attendance(55.0, 75.0), "Critical")

    def test_enrich_kpis_summary_and_report(self) -> None:
        df, subjects = load_sample_data()
        enriched = enrich_student_data(df, subjects, pass_threshold=50.0, weak_threshold=60.0, attendance_threshold=75.0)
        self.assertEqual(len(enriched), 32)
        self.assertEqual(int(enriched["Rank"].min()), 1)
        self.assertTrue((enriched["Average_Score"] >= 0.0).all())

        # Sophia Patel (STU-1004) has strong English/History but <60 in Math & Physics
        sophia = enriched.loc[enriched["Student_ID"] == "STU-1004"].iloc[0]
        self.assertIn("Mathematics", sophia["Weak_Subjects"])
        self.assertIn("Physics", sophia["Weak_Subjects"])
        self.assertEqual(sophia["Academic_Standing"], "At Risk")

        kpis = compute_cohort_kpis(enriched, subjects)
        self.assertEqual(kpis["total_students"], 32)
        self.assertIsNotNone(kpis["attendance_score_corr"])
        self.assertGreater(kpis["attendance_score_corr"], 0.7)

        subj_summary = compute_subject_summary(enriched, subjects)
        self.assertEqual(len(subj_summary), len(subjects))
        self.assertTrue(subj_summary["Mean_Score"].is_monotonic_increasing)

        att_summary = compute_attendance_summary(enriched)
        self.assertEqual(int(att_summary["Student_Count"].sum()), 32)

        report = generate_student_report(enriched, "STU-1004", subjects)
        self.assertEqual(report["student_id"], "STU-1004")
        self.assertEqual(len(report["subject_breakdown"]), len(subjects))
        self.assertGreaterEqual(len(report["recommendations"]), 3)
        self.assertIn("Student Academic Performance Report", report["markdown_report"])

    def test_empty_and_single_row_edge_cases(self) -> None:
        df, subjects = load_sample_data()
        empty_enriched = enrich_student_data(df.iloc[0:0], subjects)
        self.assertTrue(empty_enriched.empty)
        empty_kpis = compute_cohort_kpis(empty_enriched, subjects)
        self.assertEqual(empty_kpis["total_students"], 0)
        self.assertIsNone(empty_kpis["attendance_score_corr"])

        single_enriched = enrich_student_data(df.iloc[0:1], subjects)
        single_kpis = compute_cohort_kpis(single_enriched, subjects)
        self.assertEqual(single_kpis["total_students"], 1)
        self.assertIsNone(single_kpis["attendance_score_corr"])
        single_subj = compute_subject_summary(single_enriched, subjects)
        self.assertTrue((single_subj["Std_Dev"] == 0.0).all())


class TestVisualizations(unittest.TestCase):
    """Verify all Matplotlib chart builders produce valid Figures cleanly."""

    def test_all_charts_render_without_error(self) -> None:
        df, subjects = load_sample_data()
        enriched = enrich_student_data(df, subjects)
        subj_summary = compute_subject_summary(enriched, subjects)
        att_summary = compute_attendance_summary(enriched)
        report = generate_student_report(enriched, "STU-1004", subjects)

        figs = [
            plot_grade_and_cohort_overview(enriched),
            plot_subject_performance(subj_summary, enriched, subjects, weak_threshold=60.0),
            plot_attendance_analysis(enriched, att_summary, attendance_threshold=75.0, weak_threshold=60.0),
            plot_student_subject_comparison(report["subject_breakdown"], report["name"], weak_threshold=60.0),
        ]
        try:
            for fig in figs:
                self.assertIsInstance(fig, matplotlib.figure.Figure)
                self.assertGreaterEqual(len(fig.axes), 1)
        finally:
            for fig in figs:
                plt.close(fig)


class TestStreamlitApp(unittest.TestCase):
    """End-to-end headless UI tests via streamlit.testing.v1.AppTest."""

    def test_initial_render_and_add_student_flow(self) -> None:
        app_path = str(PROJECT_ROOT / "app.py")
        at = AppTest.from_file(app_path, default_timeout=30)
        at.run()

        self.assertEqual(len(at.exception), 0, f"Unexpected exceptions: {at.exception}")
        self.assertGreaterEqual(len(at.metric), 5)
        self.assertGreaterEqual(len(at.dataframe), 4)
        self.assertEqual(len(at.session_state["raw_students_df"]), 32)

        # Fill out the Add Student form and submit
        name_inputs = [ti for ti in at.text_input if ti.label == "Student Name"]
        self.assertEqual(len(name_inputs), 1)
        name_inputs[0].set_value("Kavya Menon")

        save_buttons = [btn for btn in at.button if btn.label == "Save Student Record"]
        self.assertEqual(len(save_buttons), 1)
        save_buttons[0].click().run()

        self.assertEqual(len(at.exception), 0, f"Unexpected exceptions after submit: {at.exception}")
        self.assertEqual(len(at.session_state["raw_students_df"]), 33)
        self.assertIn("Kavya Menon", at.session_state["raw_students_df"]["Name"].tolist())


if __name__ == "__main__":
    unittest.main()
