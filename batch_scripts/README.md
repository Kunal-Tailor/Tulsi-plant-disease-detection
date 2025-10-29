# Batch Scripts

This folder contains Windows batch files for easy execution of training and analysis scripts.

## Files:

- `run_custom_cnn_training.bat` - Runs Custom CNN training with visualization
- `run_model_comparison.bat` - Runs model comparison analysis

## Usage:

Run these scripts from the project root directory:

```bash
# From project root
batch_scripts\run_custom_cnn_training.bat
batch_scripts\run_model_comparison.bat
```

## Features:

- Automatic detection of virtual environment (`tulsi_env`)
- Fallback to system Python if virtual environment not found
- Clear output messages showing generated files
- Pause for user review of results

## Output:

Generated files are organized into:
- `../reports_and_docs/` - Reports and CSV data
- `../report_Images/` - Visualization images

## Requirements:

- Python environment with required packages
- Virtual environment `tulsi_env` (recommended)
- All dependencies from `../requirements.txt`
