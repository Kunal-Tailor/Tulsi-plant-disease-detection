# ====================================================================
# CUSTOM CNN TRAINING VISUALIZATION AND ANALYSIS
# Extract and Visualize All Training Details for Custom CNN Model
# ====================================================================

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Dropout, Flatten, 
                                   Dense, BatchNormalization)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')

print("🌿 CUSTOM CNN TRAINING VISUALIZATION & ANALYSIS")
print("="*70)

# ====================================================================
# CONFIGURATION AND SETUP
# ====================================================================

# Dataset and model configuration
IMG_HEIGHT, IMG_WIDTH = 224, 224
BATCH_SIZE = 32
EPOCHS = 30

# Load configuration
try:
    with open('../model_config.json', 'r') as f:
        config = json.load(f)
    CLASS_NAMES = config['class_names']
    print(f"✅ Loaded configuration: {CLASS_NAMES}")
except FileNotFoundError:
    CLASS_NAMES = ['bacterial', 'fungal', 'healthy', 'pests']
    print("⚠️ Using default class names")

NUM_CLASSES = len(CLASS_NAMES)

# Data directories
train_dir = "../data_split/train"
val_dir = "../data_split/validation"
test_dir = "../data_split/test"

print(f"📊 Dataset Configuration:")
print(f"   🖼️ Image Size: {IMG_HEIGHT}x{IMG_WIDTH}")
print(f"   📦 Batch Size: {BATCH_SIZE}")
print(f"   🔄 Epochs: {EPOCHS}")
print(f"   🏷️ Classes: {CLASS_NAMES}")

# ====================================================================
# CUSTOM CNN ARCHITECTURE (From main.py)
# ====================================================================

def create_custom_cnn():
    """Create custom CNN for tulsi disease detection - Exact copy from main.py"""
    model = Sequential([
        # First Convolutional Block
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),
        
        # Second Convolutional Block
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),
        
        # Third Convolutional Block
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),
        
        # Fourth Convolutional Block
        Conv2D(256, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),
        
        # Dense Layers
        Flatten(),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation='softmax')
    ])
    
    return model

# ====================================================================
# DATA GENERATORS (From main.py)
# ====================================================================

def setup_data_generators():
    """Setup data generators - Exact copy from main.py"""
    
    # Advanced data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.8, 1.2],
        channel_shift_range=0.1,
        fill_mode='nearest'
    )
    
    # Validation and test data (only rescaling)
    val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Create data generators
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True
    )
    
    validation_generator = val_test_datagen.flow_from_directory(
        val_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    test_generator = val_test_datagen.flow_from_directory(
        test_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    return train_generator, validation_generator, test_generator

# ====================================================================
# TRAINING SETUP (From main.py)
# ====================================================================

def compile_and_train_custom_cnn(model, epochs=30):
    """Compile and train the Custom CNN model - Exact copy from main.py"""
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )
    
    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=5,
            min_lr=0.0001,
            verbose=1
        ),
        ModelCheckpoint(
            'custom_cnn_training_checkpoint.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Display model summary
    print(f"\n🏗️ Custom CNN Architecture:")
    model.summary()
    
    return callbacks

# ====================================================================
# COMPREHENSIVE TRAINING VISUALIZATION
# ====================================================================

def create_training_visualizations(history, model, train_generator, validation_generator, test_generator):
    """Create comprehensive training visualizations"""
    
    print("\n📊 CREATING COMPREHENSIVE TRAINING VISUALIZATIONS...")
    print("-" * 60)
    
    # Create a large figure with multiple subplots
    fig = plt.figure(figsize=(20, 24))
    
    # 1. Training History - Loss and Accuracy
    plt.subplot(4, 3, 1)
    plt.plot(history.history['loss'], label='Training Loss', color='blue', linewidth=2)
    plt.plot(history.history['val_loss'], label='Validation Loss', color='red', linewidth=2)
    plt.title('Custom CNN - Training & Validation Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(4, 3, 2)
    plt.plot(history.history['accuracy'], label='Training Accuracy', color='blue', linewidth=2)
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='red', linewidth=2)
    plt.title('Custom CNN - Training & Validation Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Precision and Recall
    if 'precision' in history.history:
        plt.subplot(4, 3, 3)
        plt.plot(history.history['precision'], label='Training Precision', color='green', linewidth=2)
        plt.plot(history.history['val_precision'], label='Validation Precision', color='orange', linewidth=2)
        plt.title('Custom CNN - Precision', fontsize=14, fontweight='bold')
        plt.xlabel('Epochs')
        plt.ylabel('Precision')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    if 'recall' in history.history:
        plt.subplot(4, 3, 4)
        plt.plot(history.history['recall'], label='Training Recall', color='green', linewidth=2)
        plt.plot(history.history['val_recall'], label='Validation Recall', color='orange', linewidth=2)
        plt.title('Custom CNN - Recall', fontsize=14, fontweight='bold')
        plt.xlabel('Epochs')
        plt.ylabel('Recall')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    # 3. Learning Rate (if available)
    plt.subplot(4, 3, 5)
    if hasattr(history, 'history') and 'lr' in history.history:
        plt.plot(history.history['lr'], color='purple', linewidth=2)
        plt.title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        plt.xlabel('Epochs')
        plt.ylabel('Learning Rate')
        plt.yscale('log')
        plt.grid(True, alpha=0.3)
    else:
        plt.text(0.5, 0.5, 'Learning Rate\nNot Available', ha='center', va='center', fontsize=12)
        plt.title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    
    # 4. Model Architecture Summary
    plt.subplot(4, 3, 6)
    plt.text(0.05, 0.95, 'Custom CNN Architecture:', fontsize=14, fontweight='bold', transform=plt.gca().transAxes)
    
    arch_text = f"""• Input: {IMG_HEIGHT}x{IMG_WIDTH}x3
• Conv2D(32) + BatchNorm + MaxPool + Dropout(0.25)
• Conv2D(64) + BatchNorm + MaxPool + Dropout(0.25)  
• Conv2D(128) + BatchNorm + MaxPool + Dropout(0.25)
• Conv2D(256) + BatchNorm + MaxPool + Dropout(0.25)
• Dense(512) + BatchNorm + Dropout(0.5)
• Dense(256) + BatchNorm + Dropout(0.5)
• Dense({NUM_CLASSES}) + Softmax

Total Parameters: {model.count_params():,}
Trainable Parameters: {sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]):,}"""
    
    plt.text(0.05, 0.85, arch_text, fontsize=10, transform=plt.gca().transAxes, 
             verticalalignment='top', fontfamily='monospace')
    plt.axis('off')
    plt.title('Model Architecture Details', fontsize=14, fontweight='bold')
    
    # 5. Training Progress Summary
    plt.subplot(4, 3, 7)
    epochs = len(history.history['loss'])
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    best_val_acc = max(history.history['val_accuracy'])
    best_epoch = history.history['val_accuracy'].index(best_val_acc) + 1
    
    summary_text = f"""Training Summary:
• Total Epochs: {epochs}
• Final Training Accuracy: {final_train_acc:.4f}
• Final Validation Accuracy: {final_val_acc:.4f}
• Best Validation Accuracy: {best_val_acc:.4f}
• Best Epoch: {best_epoch}

Training Samples: {train_generator.samples}
Validation Samples: {validation_generator.samples}
Test Samples: {test_generator.samples}

Optimizer: Adam (lr=0.001)
Loss Function: Categorical Crossentropy
Data Augmentation: Enabled"""
    
    plt.text(0.05, 0.95, summary_text, fontsize=10, transform=plt.gca().transAxes, 
             verticalalignment='top', fontfamily='monospace')
    plt.axis('off')
    plt.title('Training Progress Summary', fontsize=14, fontweight='bold')
    
    # 6. Dataset Distribution
    plt.subplot(4, 3, 8)
    class_counts = {}
    for class_name in CLASS_NAMES:
        class_path = os.path.join(train_dir, class_name)
        if os.path.exists(class_path):
            class_counts[class_name] = len(os.listdir(class_path))
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    bars = plt.bar(class_counts.keys(), class_counts.values(), color=colors[:len(class_counts)])
    plt.title('Training Dataset Distribution', fontsize=14, fontweight='bold')
    plt.ylabel('Number of Images')
    plt.xticks(rotation=45)
    
    # Add value labels on bars
    for bar, count in zip(bars, class_counts.values()):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, 
                 str(count), ha='center', va='bottom', fontweight='bold')
    
    # 7. Loss Convergence Analysis
    plt.subplot(4, 3, 9)
    train_loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    # Calculate loss differences
    loss_diff = [abs(t - v) for t, v in zip(train_loss, val_loss)]
    plt.plot(loss_diff, color='purple', linewidth=2)
    plt.title('Training vs Validation Loss Difference', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs')
    plt.ylabel('|Training Loss - Val Loss|')
    plt.grid(True, alpha=0.3)
    
    # 8. Accuracy Convergence Analysis
    plt.subplot(4, 3, 10)
    train_acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    
    # Calculate accuracy differences
    acc_diff = [abs(t - v) for t, v in zip(train_acc, val_acc)]
    plt.plot(acc_diff, color='green', linewidth=2)
    plt.title('Training vs Validation Accuracy Difference', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs')
    plt.ylabel('|Training Acc - Val Acc|')
    plt.grid(True, alpha=0.3)
    
    # 9. Training Stability Analysis
    plt.subplot(4, 3, 11)
    # Calculate rolling variance of training accuracy
    window_size = min(5, len(train_acc) // 3)
    if window_size > 1:
        rolling_var = pd.Series(train_acc).rolling(window=window_size).var()
        plt.plot(rolling_var, color='red', linewidth=2)
        plt.title(f'Training Accuracy Stability (Rolling Variance, window={window_size})', 
                 fontsize=12, fontweight='bold')
        plt.xlabel('Epochs')
        plt.ylabel('Variance')
        plt.grid(True, alpha=0.3)
    else:
        plt.text(0.5, 0.5, 'Not enough epochs\nfor stability analysis', 
                ha='center', va='center', fontsize=12)
        plt.title('Training Stability Analysis', fontsize=14, fontweight='bold')
    
    # 10. Final Performance Metrics
    plt.subplot(4, 3, 12)
    
    # Get final metrics
    final_metrics = {
        'Training Loss': train_loss[-1],
        'Validation Loss': val_loss[-1],
        'Training Accuracy': train_acc[-1],
        'Validation Accuracy': val_acc[-1]
    }
    
    if 'precision' in history.history:
        final_metrics['Training Precision'] = history.history['precision'][-1]
        final_metrics['Validation Precision'] = history.history['val_precision'][-1]
    
    if 'recall' in history.history:
        final_metrics['Training Recall'] = history.history['recall'][-1]
        final_metrics['Validation Recall'] = history.history['val_recall'][-1]
    
    # Create bar chart
    metrics_names = list(final_metrics.keys())
    metrics_values = list(final_metrics.values())
    
    bars = plt.bar(range(len(metrics_names)), metrics_values, 
                   color=['blue', 'red', 'lightblue', 'lightcoral', 'lightgreen', 'orange', 'lightyellow', 'lightpink'][:len(metrics_names)])
    plt.title('Final Training Metrics', fontsize=14, fontweight='bold')
    plt.xticks(range(len(metrics_names)), metrics_names, rotation=45, ha='right')
    plt.ylabel('Value')
    
    # Add value labels on bars
    for bar, value in zip(bars, metrics_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                 f'{value:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('../report_Images/custom_cnn_training_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

# ====================================================================
# TRAIN CUSTOM CNN MODEL
# ====================================================================

def train_custom_cnn_model():
    """Train the Custom CNN model and return training history"""
    
    print("\n🚀 TRAINING CUSTOM CNN MODEL...")
    print("-" * 60)
    
    # Setup data generators
    train_generator, validation_generator, test_generator = setup_data_generators()
    
    print(f"📊 Dataset Information:")
    print(f"   🏋️ Training samples: {train_generator.samples}")
    print(f"   🔍 Validation samples: {validation_generator.samples}")
    print(f"   🧪 Test samples: {test_generator.samples}")
    
    # Create model
    model = create_custom_cnn()
    
    # Setup training
    callbacks = compile_and_train_custom_cnn(model, EPOCHS)
    
    # Train model
    print(f"\n🏋️ Starting training for {EPOCHS} epochs...")
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    print(f"\n✅ Training completed!")
    
    # Create comprehensive visualizations
    create_training_visualizations(history, model, train_generator, validation_generator, test_generator)
    
    return model, history, train_generator, validation_generator, test_generator

# ====================================================================
# EVALUATION AND TESTING
# ====================================================================

def evaluate_custom_cnn_model(model, test_generator):
    """Evaluate the trained Custom CNN model"""
    
    print("\n📊 EVALUATING CUSTOM CNN MODEL...")
    print("-" * 60)
    
    # Reset test generator
    test_generator.reset()
    
    # Get predictions
    predictions = model.predict(test_generator, verbose=1)
    predicted_classes = np.argmax(predictions, axis=1)
    
    # Get true labels
    true_classes = test_generator.classes
    
    # Calculate metrics
    accuracy = accuracy_score(true_classes, predicted_classes)
    precision = precision_score(true_classes, predicted_classes, average='weighted')
    recall = recall_score(true_classes, predicted_classes, average='weighted')
    f1 = f1_score(true_classes, predicted_classes, average='weighted')
    
    # Per-class metrics
    precision_per_class = precision_score(true_classes, predicted_classes, average=None)
    recall_per_class = recall_score(true_classes, predicted_classes, average=None)
    f1_per_class = f1_score(true_classes, predicted_classes, average=None)
    
    # Confusion matrix
    cm = confusion_matrix(true_classes, predicted_classes)
    
    # Classification report
    report = classification_report(true_classes, predicted_classes, 
                                 target_names=CLASS_NAMES, output_dict=True)
    
    print(f"🎯 Final Test Results:")
    print(f"   ✅ Accuracy: {accuracy:.4f}")
    print(f"   ✅ Precision: {precision:.4f}")
    print(f"   ✅ Recall: {recall:.4f}")
    print(f"   ✅ F1-Score: {f1:.4f}")
    
    print(f"\n📊 Class-wise Performance:")
    for i, class_name in enumerate(CLASS_NAMES):
        print(f"   {class_name}:")
        print(f"     Precision: {precision_per_class[i]:.4f}")
        print(f"     Recall: {recall_per_class[i]:.4f}")
        print(f"     F1-Score: {f1_per_class[i]:.4f}")
    
    # Create evaluation visualizations
    create_evaluation_visualizations(cm, precision_per_class, recall_per_class, f1_per_class)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'precision_per_class': precision_per_class,
        'recall_per_class': recall_per_class,
        'f1_per_class': f1_per_class,
        'confusion_matrix': cm,
        'classification_report': report
    }

def create_evaluation_visualizations(cm, precision_per_class, recall_per_class, f1_per_class):
    """Create evaluation visualizations"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Confusion Matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[0,0])
    axes[0,0].set_title('Custom CNN - Confusion Matrix', fontsize=14, fontweight='bold')
    axes[0,0].set_ylabel('True Label')
    axes[0,0].set_xlabel('Predicted Label')
    
    # Class-wise Precision
    bars1 = axes[0,1].bar(CLASS_NAMES, precision_per_class, color='skyblue', alpha=0.8)
    axes[0,1].set_title('Class-wise Precision', fontsize=14, fontweight='bold')
    axes[0,1].set_ylabel('Precision')
    axes[0,1].set_ylim(0, 1)
    for bar, val in zip(bars1, precision_per_class):
        axes[0,1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                      f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Class-wise Recall
    bars2 = axes[1,0].bar(CLASS_NAMES, recall_per_class, color='lightgreen', alpha=0.8)
    axes[1,0].set_title('Class-wise Recall', fontsize=14, fontweight='bold')
    axes[1,0].set_ylabel('Recall')
    axes[1,0].set_ylim(0, 1)
    for bar, val in zip(bars2, recall_per_class):
        axes[1,0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                      f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Class-wise F1-Score
    bars3 = axes[1,1].bar(CLASS_NAMES, f1_per_class, color='lightcoral', alpha=0.8)
    axes[1,1].set_title('Class-wise F1-Score', fontsize=14, fontweight='bold')
    axes[1,1].set_ylabel('F1-Score')
    axes[1,1].set_ylim(0, 1)
    for bar, val in zip(bars3, f1_per_class):
        axes[1,1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                      f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('../report_Images/custom_cnn_evaluation_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

# ====================================================================
# EXPORT TRAINING REPORT
# ====================================================================

def export_training_report(history, evaluation_results, model):
    """Export comprehensive training report"""
    
    print("\n📄 EXPORTING COMPREHENSIVE TRAINING REPORT...")
    print("-" * 60)
    
    # Create detailed report
    report = f"""
# CUSTOM CNN MODEL TRAINING REPORT
## Tulsi Disease Detection Project

### Model Architecture
The Custom CNN model was designed specifically for Tulsi disease detection with the following architecture:

#### Layer Structure:
- **Input Layer**: {IMG_HEIGHT}x{IMG_WIDTH}x3 images
- **Convolutional Block 1**: Conv2D(32) + BatchNormalization + MaxPooling2D + Dropout(0.25)
- **Convolutional Block 2**: Conv2D(64) + BatchNormalization + MaxPooling2D + Dropout(0.25)
- **Convolutional Block 3**: Conv2D(128) + BatchNormalization + MaxPooling2D + Dropout(0.25)
- **Convolutional Block 4**: Conv2D(256) + BatchNormalization + MaxPooling2D + Dropout(0.25)
- **Dense Block 1**: Dense(512) + BatchNormalization + Dropout(0.5)
- **Dense Block 2**: Dense(256) + BatchNormalization + Dropout(0.5)
- **Output Layer**: Dense({NUM_CLASSES}) + Softmax

#### Model Parameters:
- **Total Parameters**: {model.count_params():,}
- **Trainable Parameters**: {sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]):,}
- **Non-trainable Parameters**: {model.count_params() - sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]):,}

### Training Configuration
- **Optimizer**: Adam (Learning Rate: 0.001)
- **Loss Function**: Categorical Crossentropy
- **Metrics**: Accuracy, Precision, Recall
- **Batch Size**: {BATCH_SIZE}
- **Epochs**: {EPOCHS}
- **Image Size**: {IMG_HEIGHT}x{IMG_WIDTH}

### Data Augmentation
The following augmentation techniques were applied during training:
- **Rotation Range**: ±30 degrees
- **Width/Height Shift**: ±20%
- **Shear Range**: ±20%
- **Zoom Range**: ±20%
- **Horizontal/Vertical Flip**: Enabled
- **Brightness Range**: 0.8-1.2
- **Channel Shift**: ±10%

### Training Progress
- **Total Epochs Trained**: {len(history.history['loss'])}
- **Final Training Accuracy**: {history.history['accuracy'][-1]:.4f}
- **Final Validation Accuracy**: {history.history['val_accuracy'][-1]:.4f}
- **Best Validation Accuracy**: {max(history.history['val_accuracy']):.4f}
- **Best Epoch**: {history.history['val_accuracy'].index(max(history.history['val_accuracy'])) + 1}

### Loss Analysis
- **Final Training Loss**: {history.history['loss'][-1]:.4f}
- **Final Validation Loss**: {history.history['val_loss'][-1]:.4f}
- **Minimum Training Loss**: {min(history.history['loss']):.4f}
- **Minimum Validation Loss**: {min(history.history['val_loss']):.4f}

### Test Results
- **Test Accuracy**: {evaluation_results['accuracy']:.4f}
- **Test Precision**: {evaluation_results['precision']:.4f}
- **Test Recall**: {evaluation_results['recall']:.4f}
- **Test F1-Score**: {evaluation_results['f1_score']:.4f}

### Class-wise Performance
"""
    
    for i, class_name in enumerate(CLASS_NAMES):
        report += f"""
#### {class_name.title()} Class:
- **Precision**: {evaluation_results['precision_per_class'][i]:.4f}
- **Recall**: {evaluation_results['recall_per_class'][i]:.4f}
- **F1-Score**: {evaluation_results['f1_per_class'][i]:.4f}
"""
    
    report += f"""

### Training Callbacks Used
1. **Early Stopping**: Monitor validation accuracy, patience=10, restore best weights
2. **Reduce Learning Rate on Plateau**: Monitor validation loss, factor=0.2, patience=5
3. **Model Checkpoint**: Save best model based on validation accuracy

### Key Insights
1. **Model Convergence**: The model showed {'good' if max(history.history['val_accuracy']) > 0.9 else 'moderate'} convergence
2. **Overfitting Analysis**: {'No significant overfitting detected' if abs(history.history['accuracy'][-1] - history.history['val_accuracy'][-1]) < 0.05 else 'Some overfitting detected'}
3. **Best Performance**: Best validation accuracy of {max(history.history['val_accuracy']):.4f} achieved at epoch {history.history['val_accuracy'].index(max(history.history['val_accuracy'])) + 1}

### Recommendations for Improvement
1. **Architecture**: Consider adding residual connections for better gradient flow
2. **Regularization**: Implement more aggressive dropout or weight decay
3. **Data**: Collect more diverse training samples for better generalization
4. **Training**: Use learning rate scheduling or different optimizers
5. **Ensemble**: Combine with other models for improved performance

### Generated Files
- `custom_cnn_training_analysis.png`: Comprehensive training visualizations
- `custom_cnn_evaluation_analysis.png`: Evaluation metrics and confusion matrix
- `custom_cnn_training_report.md`: This detailed training report

Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    # Save report
    with open('../reports_and_docs/custom_cnn_training_report.md', 'w', encoding='utf-8') as f:
        f.write(report)
    
    # Save training history data
    training_data = {
        'epochs': list(range(1, len(history.history['loss']) + 1)),
        'training_loss': history.history['loss'],
        'validation_loss': history.history['val_loss'],
        'training_accuracy': history.history['accuracy'],
        'validation_accuracy': history.history['val_accuracy']
    }
    
    if 'precision' in history.history:
        training_data['training_precision'] = history.history['precision']
        training_data['validation_precision'] = history.history['val_precision']
    
    if 'recall' in history.history:
        training_data['training_recall'] = history.history['recall']
        training_data['validation_recall'] = history.history['val_recall']
    
    training_df = pd.DataFrame(training_data)
    training_df.to_csv('../reports_and_docs/custom_cnn_training_history.csv', index=False)
    
    print("✅ Training report saved as '../reports_and_docs/custom_cnn_training_report.md'")
    print("✅ Training history data saved as '../reports_and_docs/custom_cnn_training_history.csv'")

# ====================================================================
# MAIN EXECUTION
# ====================================================================

def main():
    """Main execution function"""
    
    print("\n🚀 STARTING CUSTOM CNN TRAINING AND VISUALIZATION...")
    print("="*70)
    
    # Train the model
    model, history, train_generator, validation_generator, test_generator = train_custom_cnn_model()
    
    # Evaluate the model
    evaluation_results = evaluate_custom_cnn_model(model, test_generator)
    
    # Export comprehensive report
    export_training_report(history, evaluation_results, model)
    
    print("\n" + "="*70)
    print("🎉 CUSTOM CNN TRAINING ANALYSIS COMPLETED!")
    print("="*70)
    
    print(f"\n📊 Training Summary:")
    print(f"   🏋️ Epochs Trained: {len(history.history['loss'])}")
    print(f"   🎯 Best Validation Accuracy: {max(history.history['val_accuracy']):.4f}")
    print(f"   🧪 Test Accuracy: {evaluation_results['accuracy']:.4f}")
    
    print(f"\n📁 Files Generated:")
    print(f"   📊 ../report_Images/custom_cnn_training_analysis.png - Training visualizations")
    print(f"   📊 ../report_Images/custom_cnn_evaluation_analysis.png - Evaluation metrics")
    print(f"   📄 ../reports_and_docs/custom_cnn_training_report.md - Detailed training report")
    print(f"   📈 ../reports_and_docs/custom_cnn_training_history.csv - Training history data")
    
    print(f"\n💡 Key Insights:")
    best_epoch = history.history['val_accuracy'].index(max(history.history['val_accuracy'])) + 1
    print(f"   🏆 Best performance at epoch {best_epoch}")
    print(f"   📈 Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")
    print(f"   🎯 Test accuracy: {evaluation_results['accuracy']:.4f}")
    
    return model, history, evaluation_results

if __name__ == "__main__":
    model, history, evaluation_results = main()
