"""Central configuration constants, thresholds, grading scale, and palette."""

from __future__ import annotations

DEFAULT_SUBJECTS: list[str] = [
    "Mathematics",
    "Physics",
    "Chemistry",
    "Computer Science",
    "English",
    "History",
]

META_COLUMNS: list[str] = [
    "Student_ID",
    "Name",
    "Class",
    "Term",
    "Attendance",
]

# Columns produced by analytics/export so re-uploading an exported CSV ignores them as subjects.
CALCULATED_COLUMNS: set[str] = {
    "Total_Marks",
    "Max_Marks",
    "Average_Score",
    "Grade",
    "GPA",
    "Attendance_Status",
    "Weak_Subjects",
    "Weak_Subject_Count",
    "Strongest_Subject",
    "Weakest_Subject",
    "Result",
    "Academic_Standing",
    "Needs_Intervention",
    "Rank",
}

DEFAULT_PASS_THRESHOLD: float = 50.0
DEFAULT_WEAK_THRESHOLD: float = 60.0
DEFAULT_ATTENDANCE_THRESHOLD: float = 75.0

# Ordered descending by minimum score threshold: (min_score, letter_grade, gpa_points, descriptor)
GRADE_SCALE: list[tuple[float, str, float, str]] = [
    (90.0, "A+", 4.0, "Outstanding"),
    (80.0, "A", 3.7, "Excellent"),
    (70.0, "B", 3.0, "Good"),
    (60.0, "C", 2.0, "Satisfactory"),
    (50.0, "D", 1.0, "Marginal Pass"),
    (0.0, "F", 0.0, "Fail"),
]

GRADE_ORDER: list[str] = ["A+", "A", "B", "C", "D", "F"]

ATTENDANCE_BAND_ORDER: list[str] = ["Excellent", "Satisfactory", "Low", "Critical"]

PALETTE: dict[str, str] = {
    "primary": "#4F46E5",
    "primary_light": "#818CF8",
    "secondary": "#0EA5E9",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "slate": "#0F172A",
    "muted": "#64748B",
    "grid": "#E2E8F0",
    "bg_card": "#FFFFFF",
    "bg_page": "#F8FAFC",
}

GRADE_COLORS: dict[str, str] = {
    "A+": "#4F46E5",
    "A": "#0EA5E9",
    "B": "#10B981",
    "C": "#F59E0B",
    "D": "#F97316",
    "F": "#EF4444",
}

STANDING_COLORS: dict[str, str] = {
    "Honors": "#4F46E5",
    "Good Standing": "#10B981",
    "At Risk": "#F59E0B",
    "Fail": "#EF4444",
}

ATTENDANCE_BAND_COLORS: dict[str, str] = {
    "Excellent": "#10B981",
    "Satisfactory": "#0EA5E9",
    "Low": "#F59E0B",
    "Critical": "#EF4444",
}
