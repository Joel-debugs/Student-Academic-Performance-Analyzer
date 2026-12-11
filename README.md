# Student Academic Performance Analyzer

An interactive Python & Streamlit dashboard for educators and academic coordinators to manage student records, compute grades and GPAs, evaluate attendance compliance, identify weak subjects, inspect individual student report cards, and export CSV analytics.

## Key Features

- **Data Ingestion & Live Editing**: Comes pre-loaded with a 32-student sample dataset (`data/sample_students.csv`), supports resilient CSV upload (with alias detection, template download, and range validation), an inline `Add / Update Student` form, and a dynamic spreadsheet editor (`st.data_editor`).
- **Automated Grading & Cohort Metrics**: Calculates total marks, subject averages, letter grades (`A+` to `F`), 4.0-scale GPA, cohort rankings, academic standing (`Honors`, `Good Standing`, `At Risk`, `Fail`), and customizable pass, weak-subject, and attendance thresholds.
- **Interactive Cohort Filtering**: Filter live by student name/ID search, class/section, term, letter grade, average score range, attendance range, and intervention status.
- **Visualizations (Matplotlib)**:
  - **Executive Overview**: Grade distribution (`A+`–`F`) and class-level academic average vs. attendance comparison.
  - **Subject-Wise Performance**: Horizontal subject mean & weak-rate bar chart alongside score distribution boxplots with individual student scatter overlays.
  - **Attendance Analysis**: Attendance vs. average score scatter with high-risk quadrant and linear trend correlation (`r`), plus attendance-band cohort distribution and mean score overlay.
  - **Student-Wise Comparison**: Individual student scores compared directly against cohort averages across all subjects.
- **Student-Wise Diagnostic Reports & CSV Export**: Per-student report card with cohort percentiles, advisor recommendations, `.md` report card download, and filtered CSV exports (cohort roster, subject summary, weak-student drill-down, low-attendance roster, and intervention watchlist).

## Project Structure

```text
d:\python_streamlit\
├── .streamlit\config.toml       # Streamlit light theme configuration
├── data\sample_students.csv     # Built-in 32-student sample dataset
├── src\
│   ├── __init__.py
│   ├── config.py                # Threshold defaults, grading scale, palette
│   ├── data_manager.py          # Sample loader, CSV normalization, template, CRUD
│   ├── analytics.py             # Enrichment, KPIs, summaries, student reports
│   ├── visualizations.py        # Matplotlib chart builders
│   └── styles.py                # Custom CSS and HTML-escaped UI banners
├── tests\test_analyzer.py       # Unit tests & Streamlit AppTest integration suite
├── app.py                       # Main Streamlit dashboard entrypoint
├── requirements.txt
└── README.md
```

## Running the Application

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Running Tests

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

## CSV Upload Format

Upload any `.csv` file with student metadata (`Student_ID`, `Name`, `Class`, `Term`, `Attendance` — common aliases like `roll_no`, `student_name`, `attendance_%` are automatically mapped) and one or more numeric subject columns scored `0–100`. You can also download a ready-to-fill CSV template directly from the sidebar.
