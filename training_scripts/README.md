# Training Scripts

This folder contains scripts for training and analyzing machine learning models for Tulsi plant disease detection.

## Files:

- `custom_cnn_training_visualization.py` - Custom CNN model training with comprehensive visualization and analysis
- `model_comparison_simple.py` - Model comparison analysis between different architectures
- `model_comparison_analysis.py` - Advanced model comparison with detailed metrics

## Usage:

Run these scripts from the project root using the batch files in `../batch_scripts/`:

```bash
# From project root
batch_scripts\run_custom_cnn_training.bat
batch_scripts\run_model_comparison.bat
```

## Output:

Generated files are saved to:
- Images: `../report_Images/`
- Reports & Data: `../reports_and_docs/`

## Requirements:

- TensorFlow/Keras
- NumPy, Pandas, Matplotlib, Seaborn
- Scikit-learn
- OpenCV, Pillow
