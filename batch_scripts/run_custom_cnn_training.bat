@echo off
echo Starting Custom CNN Training Visualization...
echo.

REM Try different Python paths
if exist "tulsi_env\Scripts\python.exe" (
    echo Using virtual environment Python...
    tulsi_env\Scripts\python.exe training_scripts\custom_cnn_training_visualization.py
) else if exist "python.exe" (
    echo Using system Python...
    python.exe training_scripts\custom_cnn_training_visualization.py
) else (
    echo Python not found. Please check your Python installation.
    echo.
    echo You can also run the script manually using:
    echo python training_scripts\custom_cnn_training_visualization.py
)

echo.
echo Training visualization complete. Check the generated files:
echo - report_Images\custom_cnn_training_analysis.png
echo - report_Images\custom_cnn_evaluation_analysis.png
echo - reports_and_docs\custom_cnn_training_report.md
echo - reports_and_docs\custom_cnn_training_history.csv
pause
