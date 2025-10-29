@echo off
echo Starting Model Comparison Analysis...
echo.

REM Try different Python paths
if exist "tulsi_env\Scripts\python.exe" (
    echo Using virtual environment Python...
    tulsi_env\Scripts\python.exe training_scripts\model_comparison_simple.py
) else if exist "python.exe" (
    echo Using system Python...
    python.exe training_scripts\model_comparison_simple.py
) else (
    echo Python not found. Please check your Python installation.
    echo.
    echo You can also run the script manually using:
    echo python training_scripts\model_comparison_simple.py
)

echo.
echo Analysis complete. Check the generated files:
echo - reports_and_docs\model_comparison_report.md
echo - reports_and_docs\model_comparison_data.csv
echo - reports_and_docs\class_wise_analysis_data.csv
pause
