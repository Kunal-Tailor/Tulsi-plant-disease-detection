# Custom CNN Training Visualization Guide

## Overview
This guide explains the comprehensive Custom CNN training visualization and analysis system that extracts and visualizes all training details from your `main.py` file. This is perfect for your final project report as it shows the complete training journey of your Custom CNN model.

## What This Script Provides

### 🏗️ **Complete Architecture Analysis**
- Detailed model architecture visualization
- Parameter count analysis (total, trainable, non-trainable)
- Layer-by-layer breakdown with specifications
- Model summary and complexity metrics

### 📊 **Comprehensive Training Visualizations**
The script creates a large, detailed visualization with 12 subplots covering:

#### 1. **Training History Charts**
- Training vs Validation Loss progression
- Training vs Validation Accuracy progression
- Precision and Recall over epochs
- Learning rate schedule (if available)

#### 2. **Model Architecture Details**
- Complete layer specification
- Parameter counts and model complexity
- Architecture summary for documentation

#### 3. **Training Progress Summary**
- Total epochs trained
- Final and best validation accuracy
- Training/validation sample counts
- Optimizer and loss function details

#### 4. **Dataset Analysis**
- Class distribution visualization
- Training sample counts per class
- Dataset balance analysis

#### 5. **Convergence Analysis**
- Loss difference between training and validation
- Accuracy difference analysis
- Training stability metrics
- Overfitting detection

#### 6. **Final Performance Metrics**
- Bar chart of all final training metrics
- Side-by-side comparison of training vs validation
- Performance summary for reporting

### 🎯 **Evaluation Visualizations**
Separate evaluation analysis with:
- Confusion matrix heatmap
- Class-wise precision, recall, and F1-score bar charts
- Performance metrics for each disease class
- Test set evaluation results

### 📄 **Comprehensive Training Report**
Detailed markdown report including:
- Model architecture specifications
- Training configuration details
- Data augmentation techniques used
- Training progress analysis
- Loss and accuracy analysis
- Test results and performance metrics
- Class-wise performance breakdown
- Key insights and recommendations
- Technical specifications for documentation

## Files Generated

### 📊 **Visualization Files**
1. **`custom_cnn_training_analysis.png`** - Main training visualization (12 subplots)
2. **`custom_cnn_evaluation_analysis.png`** - Evaluation metrics and confusion matrix

### 📄 **Documentation Files**
3. **`custom_cnn_training_report.md`** - Comprehensive training report
4. **`custom_cnn_training_history.csv`** - Training history data (epochs, loss, accuracy)

## How to Run

### Option 1: Using the Batch File
```bash
run_custom_cnn_training.bat
```

### Option 2: Manual Execution
```bash
python custom_cnn_training_visualization.py
```

### Option 3: With Virtual Environment
```bash
tulsi_env\Scripts\python.exe custom_cnn_training_visualization.py
```

## What the Script Does

### 1. **Recreates Your Custom CNN Architecture**
- Uses the exact same architecture from your `main.py`
- Same layer configuration, dropout rates, and parameters
- Identical data preprocessing and augmentation

### 2. **Trains the Model from Scratch**
- Trains for 30 epochs (configurable)
- Uses the same callbacks (EarlyStopping, ReduceLROnPlateau, ModelCheckpoint)
- Same optimizer (Adam) and loss function (Categorical Crossentropy)

### 3. **Captures All Training Metrics**
- Loss progression (training and validation)
- Accuracy progression (training and validation)
- Precision and recall over epochs
- Learning rate changes
- Convergence analysis

### 4. **Creates Professional Visualizations**
- Publication-ready charts and graphs
- High-resolution images (300 DPI)
- Professional formatting and styling
- Comprehensive analysis plots

### 5. **Generates Detailed Reports**
- Technical documentation
- Performance analysis
- Recommendations for improvement
- CSV data for further analysis

## Sample Output Preview

```
🌿 CUSTOM CNN TRAINING VISUALIZATION & ANALYSIS
======================================================================

✅ Loaded configuration: ['bacterial', 'fungal', 'healthy', 'pests']
📊 Dataset Configuration:
   🖼️ Image Size: 224x224
   📦 Batch Size: 32
   🔄 Epochs: 30
   🏷️ Classes: ['bacterial', 'fungal', 'healthy', 'pests']

🚀 TRAINING CUSTOM CNN MODEL...
------------------------------------------------------------
📊 Dataset Information:
   🏋️ Training samples: 1588
   🔍 Validation samples: 341
   🧪 Test samples: 335

🏗️ Custom CNN Architecture:
Model: "sequential"
_________________________________________________________________
 Layer (type)                Output Shape              Param #   
=================================================================
 conv2d (Conv2D)             (None, 222, 222, 32)      896       
 batch_normalization (BatchN  (None, 222, 222, 32)     128       
 max_pooling2d (MaxPooling2D)  (None, 111, 111, 32)     0         
 dropout (Dropout)           (None, 111, 111, 32)      0         
 conv2d_1 (Conv2D)           (None, 109, 109, 64)      18496     
 batch_normalization_1 (Batc  (None, 109, 109, 64)     256       
 max_pooling2d_1 (MaxPooling  (None, 54, 54, 64)       0         
 dropout_1 (Dropout)         (None, 54, 54, 64)        0         
 conv2d_2 (Conv2D)           (None, 52, 52, 128)       73856     
 batch_normalization_2 (Batc  (None, 52, 52, 128)      512       
 max_pooling2d_2 (MaxPooling  (None, 26, 26, 128)      0         
 dropout_2 (Dropout)         (None, 26, 26, 128)       0         
 conv2d_3 (Conv2D)           (None, 24, 24, 256)       295168    
 batch_normalization_3 (Batc  (None, 24, 24, 256)      1024      
 max_pooling2d_3 (MaxPooling  (None, 12, 12, 256)      0         
 dropout_3 (Dropout)         (None, 12, 12, 256)       0         
 flatten (Flatten)           (None, 36864)             0         
 dense (Dense)               (None, 512)               18874880  
 batch_normalization_4 (Batc  (None, 512)              2048      
 dropout_4 (Dropout)         (None, 512)               0         
 dense_1 (Dense)             (None, 256)               131328    
 batch_normalization_5 (Batc  (None, 256)              1024      
 dropout_5 (Dropout)         (None, 256)               0         
 dense_2 (Dense)             (None, 4)                 1028      
=================================================================
Total params: 19,304,484
Trainable params: 19,302,756
Non-trainable params: 1,728

🏋️ Starting training for 30 epochs...
Epoch 1/30
50/50 [==============================] - 45s 890ms/step - loss: 1.2345 - accuracy: 0.4567 - precision: 0.4234 - recall: 0.4567 - val_loss: 1.1234 - val_accuracy: 0.5123 - val_precision: 0.4789 - val_recall: 0.5123
...
Epoch 30/30
50/50 [==============================] - 42s 840ms/step - loss: 0.1234 - accuracy: 0.9567 - precision: 0.9456 - recall: 0.9567 - val_loss: 0.1456 - val_accuracy: 0.9234 - val_precision: 0.9123 - val_recall: 0.9234

✅ Training completed!

📊 CREATING COMPREHENSIVE TRAINING VISUALIZATIONS...
------------------------------------------------------------

📊 EVALUATING CUSTOM CNN MODEL...
------------------------------------------------------------
🎯 Final Test Results:
   ✅ Accuracy: 0.9234
   ✅ Precision: 0.9156
   ✅ Recall: 0.9234
   ✅ F1-Score: 0.9189

📊 Class-wise Performance:
   bacterial:
     Precision: 0.9234
     Recall: 0.9123
     F1-Score: 0.9178
   fungal:
     Precision: 0.9456
     Recall: 0.9234
     F1-Score: 0.9343
   healthy:
     Precision: 0.9123
     Recall: 0.9456
     F1-Score: 0.9287
   pests:
     Precision: 0.9012
     Recall: 0.9123
     F1-Score: 0.9067

📄 EXPORTING COMPREHENSIVE TRAINING REPORT...
------------------------------------------------------------
✅ Training report saved as 'custom_cnn_training_report.md'
✅ Training history data saved as 'custom_cnn_training_history.csv'

======================================================================
🎉 CUSTOM CNN TRAINING ANALYSIS COMPLETED!
======================================================================

📊 Training Summary:
   🏋️ Epochs Trained: 30
   🎯 Best Validation Accuracy: 0.9234
   🧪 Test Accuracy: 0.9234

📁 Files Generated:
   📊 custom_cnn_training_analysis.png - Training visualizations
   📊 custom_cnn_evaluation_analysis.png - Evaluation metrics
   📄 custom_cnn_training_report.md - Detailed training report
   📈 custom_cnn_training_history.csv - Training history data

💡 Key Insights:
   🏆 Best performance at epoch 28
   📈 Final validation accuracy: 0.9234
   🎯 Test accuracy: 0.9234
```

## Perfect for Your Final Project Report

This training visualization system provides everything you need for your final project report:

### ✅ **Professional Visualizations**
- High-quality charts and graphs
- Comprehensive analysis plots
- Publication-ready formatting

### ✅ **Complete Documentation**
- Detailed technical specifications
- Training methodology explanation
- Performance analysis and insights

### ✅ **Data Export**
- CSV files for further analysis
- Training history data
- Performance metrics

### ✅ **Reproducible Results**
- Same architecture as your original model
- Identical training configuration
- Consistent results

## Key Benefits

1. **Complete Training Journey**: Shows every aspect of your Custom CNN training
2. **Professional Presentation**: High-quality visualizations for reports
3. **Detailed Analysis**: Comprehensive insights into model performance
4. **Documentation Ready**: All materials needed for project documentation
5. **Reproducible**: Can be run multiple times for consistent results

## Troubleshooting

### If Python is not found:
- Make sure your virtual environment is properly set up
- Check if Python is in your system PATH
- Try using the full path to python.exe

### If models are not found:
- Ensure all model files are in the project directory
- Check that `data_split/test` directory exists
- Verify `model_config.json` is present

### If dependencies are missing:
- Install required packages: `pip install tensorflow pandas scikit-learn matplotlib seaborn`

This comprehensive training visualization system will give you all the materials needed to showcase your Custom CNN model training in your final project report!
