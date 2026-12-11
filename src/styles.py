"""Reusable CSS injection and HTML-escaped banner/callout components."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st


def inject_custom_css() -> None:
    """Inject modern, lightweight styling for headers, badges, and cards."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
        }
        .hero-banner {
            background: linear-gradient(135deg, #312E81 0%, #4F46E5 55%, #0284C7 100%);
            color: #FFFFFF;
            padding: 1.35rem 1.65rem;
            border-radius: 14px;
            margin-bottom: 1.1rem;
            box-shadow: 0 8px 24px rgba(79, 70, 229, 0.16);
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            font-size: 0.94rem;
            color: rgba(255, 255, 255, 0.90);
            margin: 0 0 0.75rem 0;
        }
        .hero-meta-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .hero-pill {
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.24);
            color: #FFFFFF;
            padding: 0.22rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .insight-box {
            border-left: 4px solid #4F46E5;
            background-color: #FFFFFF;
            border-top: 1px solid #E2E8F0;
            border-right: 1px solid #E2E8F0;
            border-bottom: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem 1.05rem;
            margin-bottom: 0.9rem;
        }
        .insight-info { border-left-color: #4F46E5; background-color: #EEF2FF; }
        .insight-warning { border-left-color: #F59E0B; background-color: #FFFBEB; }
        .insight-danger { border-left-color: #EF4444; background-color: #FEF2F2; }
        .insight-success { border-left-color: #10B981; background-color: #ECFDF5; }
        .insight-title {
            font-weight: 700;
            font-size: 0.92rem;
            color: #0F172A;
            margin-bottom: 0.2rem;
        }
        .insight-body {
            font-size: 0.88rem;
            color: #334155;
            margin: 0;
        }
        .report-card-header {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 5px solid #4F46E5;
            border-radius: 12px;
            padding: 1.1rem 1.35rem;
            margin: 0.5rem 0 1rem 0;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }
        .report-card-top {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem;
            margin-bottom: 0.55rem;
        }
        .report-student-name {
            font-size: 1.3rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
        }
        .report-meta {
            color: #475569;
            font-size: 0.88rem;
        }
        .standing-badge {
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
            display: inline-block;
        }
        .badge-honors { background: #EEF2FF; color: #3730A3; border: 1px solid #C7D2FE; }
        .badge-good { background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }
        .badge-risk { background: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; }
        .badge-fail { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero_header(
    source_name: str,
    total_records: int,
    filtered_records: int,
    num_subjects: int,
) -> None:
    """Render the dashboard's gradient hero banner with escaped metadata pills."""
    safe_source = html.escape(str(source_name))
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">🎓 Student Academic Performance Analyzer</div>
            <p class="hero-subtitle">
                Track grades, monitor attendance compliance, diagnose weak subjects, and generate student-level reports.
            </p>
            <div class="hero-meta-row">
                <span class="hero-pill">Source: {safe_source}</span>
                <span class="hero-pill">Showing {filtered_records} of {total_records} Students</span>
                <span class="hero-pill">{num_subjects} Subjects Tracked</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight_callout(title: str, message: str, variant: str = "info") -> None:
    """Render a color-coded insight callout card with HTML-escaped content."""
    valid_variants = {"info", "warning", "danger", "success"}
    css_variant = f"insight-{variant if variant in valid_variants else 'info'}"
    safe_title = html.escape(str(title))
    safe_message = html.escape(str(message))
    st.markdown(
        f"""
        <div class="insight-box {css_variant}">
            <div class="insight-title">{safe_title}</div>
            <p class="insight-body">{safe_message}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_student_report_card_header(report: dict[str, Any]) -> None:
    """Render a clean summary card header for the selected student report."""
    standing = str(report["standing"])
    badge_map = {
        "Honors": "badge-honors",
        "Good Standing": "badge-good",
        "At Risk": "badge-risk",
        "Fail": "badge-fail",
    }
    badge_cls = badge_map.get(standing, "badge-good")

    safe_name = html.escape(str(report["name"]))
    safe_id = html.escape(str(report["student_id"]))
    safe_class = html.escape(str(report["class_name"]))
    safe_term = html.escape(str(report["term"]))
    safe_standing = html.escape(standing)
    safe_grade = html.escape(str(report["grade"]))
    safe_att_status = html.escape(str(report["attendance_status"]))

    st.markdown(
        f"""
        <div class="report-card-header">
            <div class="report-card-top">
                <div>
                    <div class="report-student-name">{safe_name} ({safe_id})</div>
                    <div class="report-meta">
                        Class: <strong>{safe_class}</strong> &nbsp;|&nbsp;
                        Term: <strong>{safe_term}</strong> &nbsp;|&nbsp;
                        Rank: <strong>#{report['rank']} of {report['cohort_size']}</strong>
                    </div>
                </div>
                <span class="standing-badge {badge_cls}">{safe_standing}</span>
            </div>
            <div class="report-meta">
                Average: <strong>{report['average_score']:.2f}%</strong> &nbsp;|&nbsp;
                Grade: <strong>{safe_grade}</strong> (GPA {report['gpa']:.2f}) &nbsp;|&nbsp;
                Total: <strong>{report['total_marks']:.1f} / {report['max_marks']:.0f}</strong> &nbsp;|&nbsp;
                Attendance: <strong>{report['attendance']:.1f}% ({safe_att_status})</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
