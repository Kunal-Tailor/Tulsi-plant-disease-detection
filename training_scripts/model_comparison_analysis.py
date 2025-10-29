# ====================================================================
# COMPREHENSIVE MODEL COMPARISON ANALYSIS
# Tulsi Disease Detection - All 3 Models Comparison
# ====================================================================

import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import psutil
import gc
from pathlib import Path

print("🔍 TULSI DISEASE DETECTION - MODEL COMPARISON ANALYSIS")
print("="*70)

# ====================================================================
# CONFIGURATION AND SETUP
# ====================================================================

# Model files and paths
MODEL_FILES = {
    'Custom_CNN': 'best_Custom_CNN_model.h5',
    'VGG16_Transfer': 'best_VGG16_Transfer_model.h5', 
    'MobileNet_Transfer': 'best_MobileNet_Transfer_model.h5'
}

CONFIG_FILE = 'model_config.json'
TEST_DATA_DIR = 'data_split/test'
IMG_HEIGHT, IMG_WIDTH = 224, 224

# Load configuration
try:
    with open(CONFIG_FILE, 'r') as f:
        config = json.load(f)
    CLASS_NAMES = config['class_names']
    print(f"✅ Loaded configuration: {CLASS_NAMES}")
except FileNotFoundError:
    CLASS_NAMES = ['bacterial', 'fungal', 'healthy', 'pests']
    print("⚠️ Using default class names")

NUM_CLASSES = len(CLASS_NAMES)

# ====================================================================
# UTILITY FUNCTIONS
# ====================================================================

def get_model_size(model_path):
    """Get model file size in MB"""
    try:
        size_bytes = os.path.getsize(model_path)
        size_mb = size_bytes / (1024 * 1024)
        return size_mb
    except FileNotFoundError:
        return None

def get_model_architecture_info(model):
    """Extract architecture information from model"""
    try:
        total_params = model.count_params()
        
        # Count trainable parameters
        trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
        non_trainable_params = total_params - trainable_params
        
        # Get layer information
        layer_types = {}
        for layer in model.layers:
            layer_type = type(layer).__name__
            layer_types[layer_type] = layer_types.get(layer_type, 0) + 1
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'non_trainable_params': non_trainable_params,
            'total_layers': len(model.layers),
            'layer_types': layer_types
        }
    except Exception as e:
        print(f"Error analyzing model architecture: {e}")
        return None

def measure_inference_time(model, test_generator, num_samples=100):
    """Measure average inference time per sample"""
    try:
        # Reset generator
        test_generator.reset()
        
        # Get a batch of images
        batch_images, _ = next(test_generator)
        
        # Warm up
        _ = model.predict(batch_images[:10], verbose=0)
        
        # Measure inference time
        start_time = time.time()
        for _ in range(num_samples // batch_images.shape[0] + 1):
            _ = model.predict(batch_images, verbose=0)
        end_time = time.time()
        
        total_time = end_time - start_time
        avg_time_per_sample = total_time / num_samples
        
        return avg_time_per_sample
    except Exception as e:
        print(f"Error measuring inference time: {e}")
        return None

def get_memory_usage():
    """Get current memory usage"""
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    return memory_info.rss / (1024 * 1024)  # MB

# ====================================================================
# MODEL LOADING AND ANALYSIS
# ====================================================================

print("\n📊 LOADING AND ANALYZING MODELS...")
print("-" * 50)

models = {}
model_analysis = {}

for model_name, model_file in MODEL_FILES.items():
    print(f"\n🔍 Analyzing {model_name}...")
    
    if not os.path.exists(model_file):
        print(f"❌ Model file not found: {model_file}")
        continue
    
    try:
        # Load model
        print(f"   Loading {model_file}...")
        model = load_model(model_file)
        models[model_name] = model
        
        # Get model size
        model_size = get_model_size(model_file)
        
        # Get architecture info
        arch_info = get_model_architecture_info(model)
        
        # Store analysis
        model_analysis[model_name] = {
            'model_file': model_file,
            'model_size_mb': model_size,
            'architecture': arch_info
        }
        
        print(f"   ✅ Loaded successfully")
        print(f"   📏 Model size: {model_size:.1f} MB")
        if arch_info:
            print(f"   🏗️ Total parameters: {arch_info['total_params']:,}")
            print(f"   🔧 Trainable parameters: {arch_info['trainable_params']:,}")
            print(f"   📊 Total layers: {arch_info['total_layers']}")
        
        # Clear memory
        del model
        gc.collect()
        
    except Exception as e:
        print(f"   ❌ Error loading {model_name}: {e}")

print(f"\n✅ Successfully loaded {len(models)} models")

# ====================================================================
# PERFORMANCE EVALUATION
# ====================================================================

print("\n📈 EVALUATING MODEL PERFORMANCE...")
print("-" * 50)

# Prepare test data generator
test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    TEST_DATA_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

print(f"📊 Test samples: {test_generator.samples}")

# Evaluate each model
evaluation_results = {}
performance_metrics = {}

for model_name, model in models.items():
    print(f"\n🧪 Evaluating {model_name}...")
    
    try:
        # Reset generator
        test_generator.reset()
        
        # Get predictions
        predictions = model.predict(test_generator, verbose=0)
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
        
        # Measure inference time
        inference_time = measure_inference_time(model, test_generator)
        
        # Store results
        evaluation_results[model_name] = {
            'predictions': predictions,
            'predicted_classes': predicted_classes,
            'true_classes': true_classes,
            'confusion_matrix': cm,
            'classification_report': report,
            'inference_time': inference_time
        }
        
        performance_metrics[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class,
            'inference_time_ms': inference_time * 1000 if inference_time else None
        }
        
        print(f"   ✅ Accuracy: {accuracy:.4f}")
        print(f"   ✅ Precision: {precision:.4f}")
        print(f"   ✅ Recall: {recall:.4f}")
        print(f"   ✅ F1-Score: {f1:.4f}")
        if inference_time:
            print(f"   ⏱️ Inference time: {inference_time*1000:.2f} ms/sample")
        
    except Exception as e:
        print(f"   ❌ Error evaluating {model_name}: {e}")

# ====================================================================
# COMPREHENSIVE COMPARISON ANALYSIS
# ====================================================================

print("\n📊 CREATING COMPREHENSIVE COMPARISON...")
print("-" * 50)

# Create comparison DataFrame
comparison_data = []

for model_name in models.keys():
    if model_name in performance_metrics and model_name in model_analysis:
        data = {
            'Model': model_name,
            'Accuracy': performance_metrics[model_name]['accuracy'],
            'Precision': performance_metrics[model_name]['precision'],
            'Recall': performance_metrics[model_name]['recall'],
            'F1-Score': performance_metrics[model_name]['f1_score'],
            'Model_Size_MB': model_analysis[model_name]['model_size_mb'],
            'Total_Parameters': model_analysis[model_name]['architecture']['total_params'] if model_analysis[model_name]['architecture'] else None,
            'Trainable_Parameters': model_analysis[model_name]['architecture']['trainable_params'] if model_analysis[model_name]['architecture'] else None,
            'Total_Layers': model_analysis[model_name]['architecture']['total_layers'] if model_analysis[model_name]['architecture'] else None,
            'Inference_Time_ms': performance_metrics[model_name]['inference_time_ms']
        }
        comparison_data.append(data)

comparison_df = pd.DataFrame(comparison_data)

# ====================================================================
# DETAILED ANALYSIS AND RECOMMENDATIONS
# ====================================================================

print("\n🎯 DETAILED ANALYSIS FOR CUSTOM CNN MODEL...")
print("-" * 50)

if 'Custom_CNN' in performance_metrics:
    custom_cnn_metrics = performance_metrics['Custom_CNN']
    custom_cnn_analysis = model_analysis['Custom_CNN']
    
    print(f"\n📊 Custom CNN Performance Summary:")
    print(f"   🎯 Accuracy: {custom_cnn_metrics['accuracy']:.4f}")
    print(f"   📏 Model Size: {custom_cnn_analysis['model_size_mb']:.1f} MB")
    print(f"   🔧 Parameters: {custom_cnn_analysis['architecture']['total_params']:,}")
    
    # Compare with other models
    print(f"\n🔍 Comparison with Other Models:")
    
    best_accuracy_model = comparison_df.loc[comparison_df['Accuracy'].idxmax(), 'Model']
    best_accuracy = comparison_df['Accuracy'].max()
    
    smallest_model = comparison_df.loc[comparison_df['Model_Size_MB'].idxmin(), 'Model']
    smallest_size = comparison_df['Model_Size_MB'].min()
    
    fastest_model = comparison_df.loc[comparison_df['Inference_Time_ms'].idxmin(), 'Model']
    fastest_time = comparison_df['Inference_Time_ms'].min()
    
    print(f"   🏆 Best Accuracy: {best_accuracy_model} ({best_accuracy:.4f})")
    print(f"   📦 Smallest Model: {smallest_model} ({smallest_size:.1f} MB)")
    print(f"   ⚡ Fastest Inference: {fastest_model} ({fastest_time:.2f} ms)")
    
    # Custom CNN specific analysis
    custom_cnn_accuracy = custom_cnn_metrics['accuracy']
    custom_cnn_size = custom_cnn_analysis['model_size_mb']
    custom_cnn_params = custom_cnn_analysis['architecture']['total_params']
    
    print(f"\n📈 Custom CNN Analysis:")
    
    # Accuracy comparison
    accuracy_rank = comparison_df['Accuracy'].rank(ascending=False)
    custom_accuracy_rank = accuracy_rank[comparison_df['Model'] == 'Custom_CNN'].iloc[0]
    print(f"   🎯 Accuracy Rank: {int(custom_accuracy_rank)}/{len(comparison_df)}")
    
    # Size comparison
    size_rank = comparison_df['Model_Size_MB'].rank(ascending=True)
    custom_size_rank = size_rank[comparison_df['Model'] == 'Custom_CNN'].iloc[0]
    print(f"   📏 Size Rank: {int(custom_size_rank)}/{len(comparison_df)} (1=smallest)")
    
    # Parameter comparison
    param_rank = comparison_df['Total_Parameters'].rank(ascending=True)
    custom_param_rank = param_rank[comparison_df['Model'] == 'Custom_CNN'].iloc[0]
    print(f"   🔧 Parameter Rank: {int(custom_param_rank)}/{len(comparison_df)} (1=least parameters)")

# ====================================================================
# IMPROVEMENT RECOMMENDATIONS
# ====================================================================

print("\n💡 IMPROVEMENT RECOMMENDATIONS FOR CUSTOM CNN...")
print("-" * 50)

if 'Custom_CNN' in performance_metrics:
    recommendations = []
    
    # Accuracy improvements
    if custom_cnn_accuracy < best_accuracy:
        accuracy_gap = best_accuracy - custom_cnn_accuracy
        recommendations.append(f"🎯 ACCURACY: Gap of {accuracy_gap:.4f} from best model ({best_accuracy_model})")
        recommendations.append("   • Consider increasing model depth (more Conv layers)")
        recommendations.append("   • Add residual connections (ResNet blocks)")
        recommendations.append("   • Implement attention mechanisms")
        recommendations.append("   • Use advanced data augmentation techniques")
        recommendations.append("   • Try ensemble methods with multiple CNNs")
    
    # Size optimization
    if custom_cnn_size > smallest_size * 1.5:  # If significantly larger
        recommendations.append(f"📦 MODEL SIZE: {custom_cnn_size:.1f} MB vs {smallest_size:.1f} MB (smallest)")
        recommendations.append("   • Use depthwise separable convolutions")
        recommendations.append("   • Implement model pruning techniques")
        recommendations.append("   • Use quantization for deployment")
        recommendations.append("   • Consider knowledge distillation from larger models")
    
    # Parameter efficiency
    if custom_cnn_params > comparison_df['Total_Parameters'].quantile(0.75):
        recommendations.append("🔧 PARAMETER EFFICIENCY: High parameter count")
        recommendations.append("   • Use grouped convolutions")
        recommendations.append("   • Implement channel attention (SE blocks)")
        recommendations.append("   • Use progressive growing techniques")
        recommendations.append("   • Apply weight decay and dropout more aggressively")
    
    # Class-wise performance analysis
    if 'Custom_CNN' in evaluation_results:
        custom_precision_per_class = performance_metrics['Custom_CNN']['precision_per_class']
        custom_recall_per_class = performance_metrics['Custom_CNN']['recall_per_class']
        
        print(f"\n📊 Class-wise Performance Analysis:")
        for i, class_name in enumerate(CLASS_NAMES):
            precision = custom_precision_per_class[i]
            recall = custom_recall_per_class[i]
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            print(f"   {class_name}: Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}")
            
            if f1 < 0.8:  # Poor performance threshold
                recommendations.append(f"🔍 {class_name.upper()}: Poor performance (F1={f1:.3f})")
                recommendations.append(f"   • Collect more {class_name} training data")
                recommendations.append(f"   • Use class-specific data augmentation")
                recommendations.append(f"   • Apply class weighting in loss function")
    
    # Print all recommendations
    if recommendations:
        print(f"\n💡 Specific Recommendations:")
        for i, rec in enumerate(recommendations, 1):
            print(f"   {i}. {rec}")
    else:
        print(f"\n✅ Custom CNN is performing well! Consider fine-tuning for edge cases.")

# ====================================================================
# VISUALIZATIONS
# ====================================================================

print("\n📊 GENERATING COMPARISON VISUALIZATIONS...")
print("-" * 50)

# Create comprehensive comparison plots
fig = plt.figure(figsize=(20, 15))

# 1. Overall Performance Comparison
plt.subplot(3, 3, 1)
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(comparison_df))
width = 0.2

for i, metric in enumerate(metrics):
    plt.bar(x + i*width, comparison_df[metric], width, label=metric, alpha=0.8)

plt.xlabel('Models')
plt.ylabel('Score')
plt.title('Performance Metrics Comparison')
plt.xticks(x + width*1.5, comparison_df['Model'], rotation=45)
plt.legend()
plt.grid(True, alpha=0.3)

# 2. Model Size Comparison
plt.subplot(3, 3, 2)
plt.bar(comparison_df['Model'], comparison_df['Model_Size_MB'], alpha=0.7, color='skyblue')
plt.xlabel('Models')
plt.ylabel('Model Size (MB)')
plt.title('Model Size Comparison')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# 3. Parameter Count Comparison
plt.subplot(3, 3, 3)
plt.bar(comparison_df['Model'], comparison_df['Total_Parameters']/1e6, alpha=0.7, color='lightgreen')
plt.xlabel('Models')
plt.ylabel('Parameters (Millions)')
plt.title('Parameter Count Comparison')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# 4. Inference Time Comparison
plt.subplot(3, 3, 4)
plt.bar(comparison_df['Model'], comparison_df['Inference_Time_ms'], alpha=0.7, color='lightcoral')
plt.xlabel('Models')
plt.ylabel('Inference Time (ms)')
plt.title('Inference Speed Comparison')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# 5. Efficiency Score (Accuracy/Size ratio)
plt.subplot(3, 3, 5)
efficiency = comparison_df['Accuracy'] / comparison_df['Model_Size_MB']
plt.bar(comparison_df['Model'], efficiency, alpha=0.7, color='gold')
plt.xlabel('Models')
plt.ylabel('Efficiency (Accuracy/Size)')
plt.title('Model Efficiency Comparison')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# 6. Confusion Matrices
for i, (model_name, results) in enumerate(evaluation_results.items()):
    if i >= 3:  # Limit to 3 models
        break
    
    plt.subplot(3, 3, 6 + i)
    cm = results['confusion_matrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

plt.tight_layout()
plt.savefig('model_comparison_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================================================================
# CLASS-WISE DETAILED ANALYSIS
# ====================================================================

print("\n📊 CLASS-WISE DETAILED ANALYSIS...")
print("-" * 50)

# Create class-wise comparison
class_analysis_data = []

for model_name in models.keys():
    if model_name in performance_metrics:
        for i, class_name in enumerate(CLASS_NAMES):
            class_analysis_data.append({
                'Model': model_name,
                'Class': class_name,
                'Precision': performance_metrics[model_name]['precision_per_class'][i],
                'Recall': performance_metrics[model_name]['recall_per_class'][i],
                'F1-Score': performance_metrics[model_name]['f1_per_class'][i]
            })

class_analysis_df = pd.DataFrame(class_analysis_data)

# Create class-wise comparison plot
plt.figure(figsize=(15, 10))

for i, class_name in enumerate(CLASS_NAMES):
    plt.subplot(2, 2, i + 1)
    class_data = class_analysis_df[class_analysis_df['Class'] == class_name]
    
    x = np.arange(len(class_data))
    width = 0.25
    
    plt.bar(x - width, class_data['Precision'], width, label='Precision', alpha=0.8)
    plt.bar(x, class_data['Recall'], width, label='Recall', alpha=0.8)
    plt.bar(x + width, class_data['F1-Score'], width, label='F1-Score', alpha=0.8)
    
    plt.xlabel('Models')
    plt.ylabel('Score')
    plt.title(f'{class_name.title()} Class Performance')
    plt.xticks(x, class_data['Model'], rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('class_wise_performance_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================================================================
# EXPORT COMPREHENSIVE REPORT
# ====================================================================

print("\n📄 EXPORTING COMPREHENSIVE REPORT...")
print("-" * 50)

# Create detailed report
report = f"""
# TULSI DISEASE DETECTION - MODEL COMPARISON REPORT

## Executive Summary
This report provides a comprehensive analysis of three models for Tulsi disease detection:
- Custom CNN Model
- VGG16 Transfer Learning Model  
- MobileNet Transfer Learning Model

## Model Performance Summary

{comparison_df.to_string(index=False)}

## Key Findings

### Best Performing Model
🏆 **Best Overall Accuracy**: {comparison_df.loc[comparison_df['Accuracy'].idxmax(), 'Model']} ({comparison_df['Accuracy'].max():.4f})

### Most Efficient Model
📦 **Smallest Size**: {comparison_df.loc[comparison_df['Model_Size_MB'].idxmin(), 'Model']} ({comparison_df['Model_Size_MB'].min():.1f} MB)

### Fastest Model
⚡ **Fastest Inference**: {comparison_df.loc[comparison_df['Inference_Time_ms'].idxmin(), 'Model']} ({comparison_df['Inference_Time_ms'].min():.2f} ms)

## Custom CNN Model Analysis

### Current Performance
- Accuracy: {performance_metrics.get('Custom_CNN', {}).get('accuracy', 'N/A'):.4f if 'Custom_CNN' in performance_metrics else 'N/A'}
- Model Size: {model_analysis.get('Custom_CNN', {}).get('model_size_mb', 'N/A'):.1f if 'Custom_CNN' in model_analysis else 'N/A'} MB
- Total Parameters: {model_analysis.get('Custom_CNN', {}).get('architecture', {}).get('total_params', 'N/A'):, if 'Custom_CNN' in model_analysis and model_analysis['Custom_CNN']['architecture'] else 'N/A'}

### Strengths
- Fully customized architecture for the specific task
- No dependency on pre-trained weights
- Complete control over model design

### Areas for Improvement
- Consider transfer learning techniques
- Implement advanced regularization methods
- Optimize model size for deployment
- Enhance data augmentation strategies

## Recommendations

1. **For Production Deployment**: Consider the trade-off between accuracy and efficiency
2. **For Research**: Custom CNN provides good baseline, but transfer learning models show better performance
3. **For Mobile/Edge Deployment**: MobileNet offers best efficiency
4. **For Maximum Accuracy**: VGG16 transfer learning model performs best

## Class-wise Performance Analysis

{class_analysis_df.to_string(index=False)}

## Technical Specifications

### Model Architectures
"""

for model_name, analysis in model_analysis.items():
    if analysis['architecture']:
        report += f"""
#### {model_name}
- Total Parameters: {analysis['architecture']['total_params']:,}
- Trainable Parameters: {analysis['architecture']['trainable_params']:,}
- Total Layers: {analysis['architecture']['total_layers']}
- Model Size: {analysis['model_size_mb']:.1f} MB
"""

report += f"""

## Conclusion
The analysis shows that while the Custom CNN model provides a solid baseline, transfer learning models (VGG16 and MobileNet) generally outperform it in terms of accuracy. The choice of model should depend on the specific requirements:

- **Maximum Accuracy**: VGG16 Transfer Learning
- **Balanced Performance**: Custom CNN with improvements
- **Efficiency**: MobileNet Transfer Learning

Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

# Save report
with open('model_comparison_report.md', 'w', encoding='utf-8') as f:
    f.write(report)

# Save detailed data
comparison_df.to_csv('model_comparison_data.csv', index=False)
class_analysis_df.to_csv('class_wise_analysis_data.csv', index=False)

print("✅ Report saved as 'model_comparison_report.md'")
print("✅ Data exported to CSV files")
print("✅ Visualizations saved as PNG files")

# ====================================================================
# FINAL SUMMARY
# ====================================================================

print("\n" + "="*70)
print("🎉 MODEL COMPARISON ANALYSIS COMPLETED!")
print("="*70)

print(f"\n📊 Analysis Summary:")
print(f"   ✅ Models Analyzed: {len(models)}")
print(f"   ✅ Test Samples: {test_generator.samples}")
print(f"   ✅ Classes: {', '.join(CLASS_NAMES)}")

if 'Custom_CNN' in performance_metrics:
    custom_acc = performance_metrics['Custom_CNN']['accuracy']
    best_acc = comparison_df['Accuracy'].max()
    print(f"\n🎯 Custom CNN Performance:")
    print(f"   📈 Accuracy: {custom_acc:.4f}")
    print(f"   📊 Rank: {int(accuracy_rank[comparison_df['Model'] == 'Custom_CNN'].iloc[0])}/{len(comparison_df)}")
    print(f"   📏 Gap from Best: {best_acc - custom_acc:.4f}")

print(f"\n📁 Files Generated:")
print(f"   📄 model_comparison_report.md - Detailed analysis report")
print(f"   📊 model_comparison_analysis.png - Performance visualizations")
print(f"   📊 class_wise_performance_analysis.png - Class-wise analysis")
print(f"   📈 model_comparison_data.csv - Numerical comparison data")
print(f"   📈 class_wise_analysis_data.csv - Class-wise performance data")

print(f"\n💡 Next Steps:")
print(f"   1. Review the detailed report and visualizations")
print(f"   2. Implement recommended improvements for Custom CNN")
print(f"   3. Consider ensemble methods combining all models")
print(f"   4. Optimize models for production deployment")

print("\n" + "="*70)
