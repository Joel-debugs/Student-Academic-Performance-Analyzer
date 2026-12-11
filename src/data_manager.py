"""Data ingestion, schema normalization, template generation, and CRUD helpers."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import CALCULATED_COLUMNS, DEFAULT_SUBJECTS, META_COLUMNS

SAMPLE_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_students.csv"

_META_ALIASES: dict[str, str] = {
    "student_id": "Student_ID",
    "id": "Student_ID",
    "roll_no": "Student_ID",
    "roll": "Student_ID",
    "roll_number": "Student_ID",
    "studentid": "Student_ID",
    "name": "Name",
    "student_name": "Name",
    "full_name": "Name",
    "student": "Name",
    "class": "Class",
    "section": "Class",
    "class_section": "Class",
    "grade_level": "Class",
    "batch": "Class",
    "department": "Class",
    "term": "Term",
    "semester": "Term",
    "exam": "Term",
    "period": "Term",
    "attendance": "Attendance",
    "attendance_%": "Attendance",
    "attendance_pct": "Attendance",
    "attendance_rate": "Attendance",
    "attendance_percentage": "Attendance",
}

_CALCULATED_LOWER = {col.lower() for col in CALCULATED_COLUMNS}


def _fallback_sample_dataframe() -> pd.DataFrame:
    """Return a minimal built-in sample dataset if the CSV file is unavailable."""
    rows = [
        ("STU-1001", "Aarav Sharma", "Grade 10 - A", "Term 1", 96.5, 95, 93, 91, 98, 89, 92),
        ("STU-1002", "Sophia Patel", "Grade 10 - A", "Term 1", 92.5, 52, 55, 72, 68, 88, 91),
        ("STU-1003", "Ethan Kim", "Grade 10 - A", "Term 1", 62.0, 45, 42, 51, 54, 66, 58),
        ("STU-1004", "Emma Johnson", "Grade 10 - B", "Term 1", 91.0, 85, 82, 86, 84, 90, 88),
        ("STU-1005", "Isabella Rossi", "Grade 10 - B", "Term 1", 54.5, 38, 41, 44, 49, 58, 52),
    ]
    return pd.DataFrame(rows, columns=META_COLUMNS + DEFAULT_SUBJECTS)


def _normalize_col_key(name: str) -> str:
    """Normalize a column header to snake-like lowercase for alias matching."""
    return re.sub(r"[\s\-]+", "_", str(name).strip().lower())


def _clean_text_series(series: pd.Series, default_val: str) -> pd.Series:
    """Convert a Series to clean Python strings, filling missing/blank entries."""
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})
    return cleaned.fillna(default_val).astype(object).astype(str)


def _generate_sequential_ids(count: int, start_num: int = 1001) -> list[str]:
    """Generate sequential STU-XXXX identifiers."""
    return [f"STU-{start_num + i}" for i in range(count)]


def next_student_id(df: pd.DataFrame) -> str:
    """Compute the next sequential Student_ID (e.g., STU-1033)."""
    if df.empty or "Student_ID" not in df.columns:
        return "STU-1001"
    max_num = 1000
    for val in df["Student_ID"].dropna().astype(str):
        match = re.search(r"(\d+)$", val.strip())
        if match:
            max_num = max(max_num, int(match.group(1)))
    return f"STU-{max_num + 1}"


def detect_and_normalize_schema(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Validate and normalize raw student academic DataFrames.

    Maps common metadata aliases, drops previously computed export columns,
    detects numeric subject columns, cleans empty rows/cells, and clamps all
    percentages/marks to [0.0, 100.0].

    Returns:
        (normalized_df, subject_columns, warning_messages)
    """
    if raw_df is None or raw_df.empty:
        raise ValueError("The dataset is empty. Please provide at least one student row.")

    df = raw_df.copy()
    df.columns = [str(col).strip() for col in df.columns]

    # Drop completely empty rows (common when rows are cleared in st.data_editor).
    row_non_empty = df.apply(
        lambda col: col.astype("string").str.strip().replace({"": pd.NA, "nan": pd.NA}).notna()
    ).any(axis=1)
    df = df.loc[row_non_empty].reset_index(drop=True)
    if df.empty:
        raise ValueError("All rows in the dataset are blank. Please add at least one student.")

    warnings: list[str] = []

    # Map aliased columns to canonical META_COLUMNS without creating duplicate names.
    rename_map: dict[str, str] = {}
    used_canonical: set[str] = set()
    for col in df.columns:
        key = _normalize_col_key(col)
        canonical = _META_ALIASES.get(key)
        if canonical and canonical not in used_canonical:
            rename_map[col] = canonical
            used_canonical.add(canonical)
    df = df.rename(columns=rename_map)

    # Remove exported calculated columns so re-uploaded exports do not treat them as subjects.
    cols_to_drop = [
        col
        for col in df.columns
        if col not in META_COLUMNS and _normalize_col_key(col) in _CALCULATED_LOWER
    ]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        warnings.append(
            f"Ignored computed export columns during import: {', '.join(cols_to_drop)}."
        )

    # Identify subject columns: remaining columns with numeric values (or known defaults).
    candidate_cols = [col for col in df.columns if col not in META_COLUMNS]
    subject_cols: list[str] = []
    skipped_non_numeric: list[str] = []
    default_subjects_lower = {s.lower() for s in DEFAULT_SUBJECTS}

    for col in candidate_cols:
        coerced = pd.to_numeric(df[col], errors="coerce")
        if coerced.notna().any() or col.lower() in default_subjects_lower:
            subject_cols.append(col)
        else:
            skipped_non_numeric.append(col)

    if skipped_non_numeric:
        warnings.append(
            f"Skipped non-numeric non-subject columns: {', '.join(skipped_non_numeric)}."
        )

    if not subject_cols:
        raise ValueError(
            "No numeric subject score columns were detected. Include at least one "
            "subject column (e.g., Mathematics, Physics, English) with scores from 0 to 100."
        )

    # Synthesize missing metadata columns gracefully.
    row_count = len(df)
    if "Student_ID" not in df.columns:
        df["Student_ID"] = _generate_sequential_ids(row_count)
        warnings.append("Missing 'Student_ID' column: generated sequential IDs (STU-1001...).")
    else:
        raw_ids = df["Student_ID"].astype("string").str.strip()
        raw_ids = raw_ids.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})
        if raw_ids.isna().any():
            # Fill missing Student_IDs sequentially after existing numeric IDs.
            existing_nums = [
                int(m.group(1))
                for val in raw_ids.dropna().astype(str)
                if (m := re.search(r"(\d+)$", val))
            ]
            next_num = max(existing_nums, default=1000) + 1
            filled_ids: list[str] = []
            for val in raw_ids:
                if pd.isna(val):
                    filled_ids.append(f"STU-{next_num}")
                    next_num += 1
                else:
                    filled_ids.append(str(val))
            df["Student_ID"] = filled_ids
        else:
            df["Student_ID"] = raw_ids.astype(str)

    # Ensure unique Student_IDs so lookups and reports remain unambiguous.
    if df["Student_ID"].duplicated().any():
        seen: dict[str, int] = {}
        unique_ids: list[str] = []
        for sid in df["Student_ID"]:
            count = seen.get(sid, 0) + 1
            seen[sid] = count
            unique_ids.append(sid if count == 1 else f"{sid}-{count}")
        df["Student_ID"] = unique_ids
        warnings.append("Duplicate Student_ID entries were suffixed to keep records unique.")

    if "Name" not in df.columns:
        df["Name"] = [f"Student {i + 1}" for i in range(row_count)]
        warnings.append("Missing 'Name' column: assigned placeholder student names.")
    else:
        df["Name"] = _clean_text_series(df["Name"], "Unnamed Student")

    if "Class" not in df.columns:
        df["Class"] = "General"
        warnings.append("Missing 'Class' column: defaulted to 'General'.")
    else:
        df["Class"] = _clean_text_series(df["Class"], "General")

    if "Term" not in df.columns:
        df["Term"] = "Term 1"
    else:
        df["Term"] = _clean_text_series(df["Term"], "Term 1")

    if "Attendance" not in df.columns:
        df["Attendance"] = 85.0
        warnings.append("Missing 'Attendance' column: defaulted attendance to 85.0%.")

    # Coerce numeric columns (Attendance + subjects) and clamp to [0.0, 100.0].
    clamped_cols: list[str] = []
    imputed_cols: list[str] = []
    for num_col in ["Attendance", *subject_cols]:
        coerced = pd.to_numeric(df[num_col], errors="coerce")
        if coerced.isna().any():
            imputed_cols.append(num_col)
            coerced = coerced.fillna(0.0)
        if ((coerced < 0.0) | (coerced > 100.0)).any():
            clamped_cols.append(num_col)
        df[num_col] = coerced.clip(0.0, 100.0).round(2).astype(float)

    if imputed_cols:
        warnings.append(
            f"Non-numeric or missing scores set to 0.0 in: {', '.join(imputed_cols)}."
        )
    if clamped_cols:
        warnings.append(
            f"Out-of-range values clamped to [0, 100] in: {', '.join(clamped_cols)}."
        )

    ordered_df = df.loc[:, META_COLUMNS + subject_cols].reset_index(drop=True)
    return ordered_df, subject_cols, warnings


def load_sample_data() -> tuple[pd.DataFrame, list[str]]:
    """Load the built-in 32-student sample dataset."""
    if SAMPLE_CSV_PATH.exists():
        raw_df = pd.read_csv(SAMPLE_CSV_PATH)
    else:
        raw_df = _fallback_sample_dataframe()
    clean_df, subjects, _ = detect_and_normalize_schema(raw_df)
    return clean_df, subjects


def parse_uploaded_csv(uploaded_file: Any) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Decode and validate a user-uploaded CSV file from Streamlit's file_uploader."""
    raw_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    if not raw_bytes:
        raise ValueError("Uploaded CSV file is empty.")

    last_error: Exception | None = None
    raw_df: pd.DataFrame | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            raw_df = pd.read_csv(io.StringIO(text))
            break
        except Exception as exc:
            last_error = exc

    if raw_df is None:
        raise ValueError(f"Could not parse CSV file: {last_error}") from last_error

    return detect_and_normalize_schema(raw_df)


def generate_template_csv(subjects: list[str] | None = None) -> str:
    """Create a downloadable CSV template string matching the current subject schema."""
    subj_list = subjects if subjects else DEFAULT_SUBJECTS
    sample_rows = [
        ["STU-2001", "Alex Rivera", "Grade 10 - A", "Term 1", 92.0, *[84 for _ in subj_list]],
        ["STU-2002", "Jordan Lee", "Grade 10 - A", "Term 1", 74.0, *[62 for _ in subj_list]],
        ["STU-2003", "Samira Khan", "Grade 10 - B", "Term 1", 65.0, *[48 for _ in subj_list]],
    ]
    template_df = pd.DataFrame(sample_rows, columns=META_COLUMNS + subj_list)
    return template_df.to_csv(index=False)


def add_or_update_student(
    df: pd.DataFrame,
    record: dict[str, Any],
    subjects: list[str],
) -> tuple[pd.DataFrame, str]:
    """Insert a new student row or update an existing row matching Student_ID.

    Returns:
        (updated_df, action_label) where action_label is 'added' or 'updated'.
    """
    student_id = str(record.get("Student_ID", "")).strip() or next_student_id(df)
    name = str(record.get("Name", "")).strip()
    if not name:
        raise ValueError("Student Name cannot be empty.")

    class_name = str(record.get("Class", "General")).strip() or "General"
    term_name = str(record.get("Term", "Term 1")).strip() or "Term 1"
    attendance = round(min(max(float(record.get("Attendance", 85.0)), 0.0), 100.0), 2)

    row_data: dict[str, Any] = {
        "Student_ID": student_id,
        "Name": name,
        "Class": class_name,
        "Term": term_name,
        "Attendance": attendance,
    }
    for subj in subjects:
        score = float(record.get(subj, 0.0))
        row_data[subj] = round(min(max(score, 0.0), 100.0), 2)

    updated = df.copy()
    existing_mask = updated["Student_ID"].astype(str).str.lower() == student_id.lower()
    if existing_mask.any():
        idx = updated.index[existing_mask][0]
        for col, val in row_data.items():
            updated.loc[idx, col] = val
        action = "updated"
    else:
        new_row_df = pd.DataFrame([row_data], columns=META_COLUMNS + subjects)
        updated = pd.concat([updated, new_row_df], ignore_index=True)
        action = "added"

    return updated.loc[:, META_COLUMNS + subjects].reset_index(drop=True), action
