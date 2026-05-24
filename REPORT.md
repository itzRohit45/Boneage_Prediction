# 🦴 Bone Age Prediction - Modeling Report

## Overview
This report documents the modeling approach, feature engineering, preprocessing, and embeddings used in the bone age prediction system implemented in the "New" folder.

---

## 1. Data Preprocessing & Feature Engineering

### 1.1 Label Engineering
**Purpose:** Transform raw bone age data into usable features for both regression and classification tasks.

**Steps:**
1. **Age Conversion**
   - Input: `bone_age` (months)
   - Output: `age_years` = bone_age / 12
   - Reason: Years are more interpretable than months

2. **Stage Classification**
   - Created categorical labels from continuous age:
     - Child (0): < 10 years
     - Adolescent (1): 10-15 years  
     - Adult (2): > 15 years
   - Enables multi-task learning

3. **Sex Encoding**
   - M → 0, F → 1 (consistent across all datasets)
   - Handles both 'sex' (M/F) and 'male' (True/False) formats
   - Fixed encoding ensures model consistency

### 1.2 Data Splitting
- **Strategy:** Stratified split by age bins
- **Ratios:** 70% train, 15% validation, 15% test
- **Purpose:** Maintain age distribution across splits

---

## 2. Image Preprocessing

### 2.1 Classical ML Preprocessing (HOG Features)
**Pipeline:**
```
Grayscale X-ray → Resize (128×128) → Normalize [0,1] → HOG Features
```

**HOG Parameters:**
- pixels_per_cell: (8, 8)
- cells_per_block: (2, 2)
- orientations: 9
- Output: 8100-dimensional feature vector

**Purpose:** Extract hand-crafted features capturing edge orientations and gradients in bone structures.

### 2.2 Deep Learning Preprocessing
**Pipeline:**
```
Grayscale X-ray → Resize (224×224) → 3-channel (repeat) → ImageNet Normalization
```

**Normalization:**
- Mean: [0.485, 0.456, 0.406]
- Std: [0.229, 0.224, 0.225]
- Format: CHW (Channel, Height, Width) for PyTorch

**Purpose:** Prepare images for pretrained ResNet34 which expects 3-channel ImageNet-normalized inputs.

---

## 3. Model Architectures

### 3.1 Classical ML Models

#### Regression (Age Prediction)
- **Model:** Ridge Regression (α=1.0)
- **Input:** 8100-dim HOG features
- **Output:** Continuous age in years
- **Loss:** Mean Squared Error

#### Classification (Stage Prediction)
- **Model:** Random Forest (100 trees)
- **Input:** 8100-dim HOG features
- **Output:** 3 classes (Child/Adolescent/Adult)
- **Loss:** Cross-Entropy

### 3.2 Deep Learning Model (Multi-task)

**Architecture:**
```
┌─────────────────────────────────────────────────────────┐
│                    Input Layer                          │
│  - X-ray Image (3×224×224)                             │
│  - Sex (0 or 1)                                        │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│              CNN Backbone (ResNet34)                    │
│  - Pretrained on ImageNet                              │
│  - Last FC layer removed                               │
│  - Output: 512-dim image features                      │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│              Sex Embedding Layer                        │
│  - Embedding(2, 4)                                     │
│  - Converts sex (0/1) → 4-dim vector                   │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│           Feature Concatenation                         │
│  - Concat(CNN features, Sex embedding)                 │
│  - Output: 516-dim combined vector                     │
└─────────────────────────────────────────────────────────┘
                        ↓
        ┌───────────────┴───────────────┐
        ↓                               ↓
┌──────────────────┐          ┌──────────────────┐
│ Regression Head  │          │Classification Head│
│  - FC(516→256)   │          │  - FC(516→256)   │
│  - ReLU + Drop   │          │  - ReLU + Drop   │
│  - FC(256→128)   │          │  - FC(256→128)   │
│  - ReLU + Drop   │          │  - ReLU + Drop   │
│  - FC(128→1)     │          │  - FC(128→3)     │
│                  │          │                  │
│ Output: Age      │          │ Output: Stage    │
└──────────────────┘          └──────────────────┘
```

**Key Components:**

1. **Backbone (ResNet34)**
   - Pretrained on ImageNet
   - Extracts 512-dim visual features
   - Transfer learning from natural images to medical images

2. **Sex Embedding**
   - Learnable 4-dimensional embedding
   - Captures sex-specific bone development patterns
   - Allows model to learn gender differences

3. **Multi-task Heads**
   - Shared backbone, separate heads
   - Regression: Predicts continuous age
   - Classification: Predicts developmental stage
   - Joint training improves both tasks

**Hyperparameters:**
- Dropout: 0.3
- Batch size: 32
- Learning rate: 1e-4 (freeze), 1e-5 (finetune)
- Optimizer: Adam

---

## 4. Training Strategy

### 4.1 Two-Phase Training

**Phase A: Frozen Backbone (10 epochs)**
- Freeze ResNet34 weights
- Train only: sex embedding + task heads
- Purpose: Initialize task-specific layers

**Phase B: Fine-tuning (up to 40 epochs)**
- Unfreeze all layers
- Lower learning rate (1e-5)
- Purpose: Adapt CNN to medical images

### 4.2 Multi-task Loss
```
L_total = L_regression + λ × L_classification
```
- L_regression: MAE (Mean Absolute Error)
- L_classification: Cross-Entropy
- λ = 0.5 (classification weight)

### 4.3 Early Stopping
- Monitor: Validation loss
- Patience: 5 epochs
- Purpose: Prevent overfitting

---

## 5. Embeddings & Feature Fusion

### 5.1 Sex Embedding
**Implementation:**
```python
sex_embedding = nn.Embedding(num_embeddings=2, embedding_dim=4)
```

**Purpose:**
- Learns sex-specific patterns in bone development
- Males and females have different growth rates
- 4-dimensional space captures these differences

**Process:**
```
Sex (0 or 1) → Embedding Layer → 4-dim vector → Concatenate with CNN features
```

### 5.2 Feature Concatenation
**Combined Features:**
- CNN features: 512 dimensions (visual patterns)
- Sex embedding: 4 dimensions (gender info)
- Total: 516 dimensions

**Advantage:**
- Multimodal fusion: combines visual + demographic data
- Model learns interactions between image and sex
- Improves prediction accuracy

---

## 6. Grad-CAM Visualization

### 6.1 Purpose
Visualize which regions of X-ray the model focuses on for predictions.

### 6.2 Implementation
**Method:** Gradient-weighted Class Activation Mapping

**Steps:**
1. Forward pass through model
2. Backward pass on age prediction
3. Extract gradients from last conv layer
4. Weight activation maps by gradients
5. Generate heatmap showing important regions

**Output:**
- Heatmap overlay on original X-ray
- Shows model attention (e.g., wrist, fingers, growth plates)

---

## 7. Evaluation Metrics

### 7.1 Regression (Age Prediction)
- **MAE** (Mean Absolute Error): Average age error in years
- **RMSE** (Root Mean Squared Error): Penalizes large errors
- **R²** (R-squared): Proportion of variance explained

### 7.2 Classification (Stage Prediction)
- **Accuracy**: Overall correct predictions
- **F1-Score**: Harmonic mean of precision/recall
- **QWK** (Quadratic Weighted Kappa): Agreement measure

### 7.3 Bias Analysis
- **Gender-wise**: MAE for males vs females
- **Age-wise**: MAE across age groups (0-5, 5-10, 10-15, 15-20)

---

## 8. Key Design Decisions

### 8.1 Why Multi-task Learning?
- Age and stage are related tasks
- Shared backbone learns better representations
- Classification provides regularization for regression

### 8.2 Why Sex Embedding?
- Bone development differs by sex
- Embedding learns these patterns automatically
- More flexible than one-hot encoding

### 8.3 Why Two-Phase Training?
- Prevents catastrophic forgetting of ImageNet features
- Allows task-specific layers to initialize properly
- Improves final performance

### 8.4 Why ResNet34?
- Good balance of accuracy and speed
- Pretrained weights provide strong initialization
- 512-dim features sufficient for this task

---

## 9. Data Flow Summary

```
Raw Data (CSV + Images)
    ↓
Label Engineering (age_years, stage, sex_encoded)
    ↓
Train/Val/Test Split (stratified)
    ↓
┌─────────────────┬─────────────────┐
│   Classical ML  │  Deep Learning  │
├─────────────────┼─────────────────┤
│ HOG Features    │ CNN Features    │
│ (8100-dim)      │ (512-dim)       │
│                 │ + Sex Embed (4) │
│                 │ = 516-dim       │
├─────────────────┼─────────────────┤
│ Ridge/RF        │ Multi-task NN   │
├─────────────────┼─────────────────┤
│ Predictions     │ Predictions     │
└─────────────────┴─────────────────┘
    ↓
Evaluation (MAE, RMSE, R², Accuracy, F1, QWK)
    ↓
Bias Analysis (Gender, Age groups)
    ↓
Grad-CAM Visualization
```

---

## 10. Technical Highlights

### Preprocessing
✅ Consistent normalization across train/val/test
✅ ImageNet normalization for transfer learning
✅ Handles multiple image formats (.png, .jpg)

### Feature Engineering
✅ HOG features for classical baseline
✅ Learnable sex embeddings
✅ Multi-scale features from ResNet

### Model Design
✅ Multi-task architecture
✅ Transfer learning from ImageNet
✅ Dropout for regularization
✅ Two-phase training strategy

### Evaluation
✅ Comprehensive metrics
✅ Bias analysis for fairness
✅ Grad-CAM for interpretability

---

## 🚀 How to Run the Project

### Prerequisites
- Python 3.8 or higher
- PyTorch with CUDA support (optional but recommended)
- Required Python packages (see installation steps below)

### Step-by-Step Execution Guide

#### Step 1: Environment Setup
```bash
# Navigate to project directory
cd /Users/rohit/Documents/PRML/Project

# Create virtual environment (recommended)
python -m venv bone_age_env
source bone_age_env/bin/activate  # On macOS/Linux
# OR bone_age_env\Scripts\activate  # On Windows

# Install required packages
pip install torch torchvision torchaudio
pip install scikit-learn pandas numpy matplotlib seaborn
pip install opencv-python pillow scikit-image tqdm
```

#### Step 2: Data Preparation
Ensure your dataset structure matches:
```
Project/
├── boneage-training-dataset/          # X-ray images (.png files)
├── boneage-training-dataset.csv       # Metadata (id, boneage, male)
├── boneage-test-dataset/              # Test images (optional)
├── boneage-test-dataset.csv           # Test metadata (optional)
└── outputs/                           # Will be created automatically
```

#### Step 3: Run Training Pipeline
```bash
# Execute complete training pipeline
python bone_age_training_pipeline.py
```

**What this does:**
- Loads and preprocesses the RSNA dataset
- Splits data into train/validation/test sets
- Trains classical ML models (HOG + Ridge/RF)
- Trains deep learning model (ResNet34 multi-task)
- Saves trained models to `outputs/models/`
- Generates performance visualizations
- Creates data splits (train.csv, val.csv, test.csv)

**Expected Output:**
```
✓ All imports successful!
🔄 Loading and processing data...
📊 Dataset loaded: 12,611 samples
🎯 Training Classical ML Models...
🚀 Starting Deep Learning Model Training...
📊 DEEP LEARNING MODEL PERFORMANCE:
MAE:      1.646 years
RMSE:     2.167 years
R²:       0.600
Accuracy: 0.793
F1 Score: 0.785
```

#### Step 4: Run Model Evaluation
```bash
# Execute comprehensive evaluation
python model_evaluation_analysis.py
```

**What this does:**
- Loads trained models from Step 3
- Evaluates on test dataset
- Generates detailed performance metrics
- Creates comparison visualizations
- Performs bias analysis across demographics
- Saves results to `outputs/predictions/`

**Expected Output:**
```
🦴 BONE AGE PREDICTION - EVALUATION ONLY
📊 DEEP LEARNING MODEL PERFORMANCE:
MAE:        1.646 years
RMSE:       2.167 years  
R²:         0.600
Accuracy:   0.793
F1 Score:   0.785
QWK:        0.625
```

#### Step 5: Generate Grad-CAM Visualizations
```bash
# Create interpretability visualizations
python gradcam_visualization_generator.py
```

**What this does:**
- Loads trained ResNet34 model
- Generates Grad-CAM heatmaps for sample images
- Creates overlay visualizations
- Saves results to `outputs/visualizations/gradcam/`

**Expected Output:**
```
🔍 Starting Grad-CAM Generation...
✓ Model loaded successfully
📊 Processing sample images...
💾 Grad-CAM visualizations saved to: outputs/visualizations/gradcam/
```

### File Execution Order
1. **`bone_age_training_pipeline.py`** - MUST run first (trains models)
2. **`model_evaluation_analysis.py`** - Run after Step 1 (evaluates models)  
3. **`gradcam_visualization_generator.py`** - Run after Step 1 (creates interpretability)

### Output Structure
After running all scripts, your `outputs/` directory will contain:
```
outputs/
├── models/
│   ├── model_freeze.pth              # Trained deep learning model
│   ├── classical_age_model.pkl       # Ridge regression model
│   └── classical_stage_model.pkl     # Random forest model
├── predictions/
│   ├── classical_predictions.csv     # Classical ML results
│   └── final_test_predictions_dl.csv # Deep learning results
├── visualizations/
│   ├── classical_scatter.png         # Classical ML performance plots
│   ├── final_dl_scatter.png         # Deep learning performance plots
│   ├── classical_confusion.png      # Classical ML confusion matrix
│   ├── final_dl_confusion.png       # Deep learning confusion matrix
│   ├── error_distribution.png       # Error analysis plots
│   ├── training_history.png         # Training convergence plots
│   └── gradcam/                     # Grad-CAM visualizations
└── train.csv, val.csv, test.csv     # Data splits
```

### Troubleshooting
- **CUDA Error:** If GPU unavailable, models will automatically use CPU
- **Memory Error:** Reduce batch size in code if facing memory issues
- **Import Error:** Ensure all packages installed via pip requirements
- **File Not Found:** Verify dataset paths match the expected structure

### Performance Benchmarks
- **Training Time:** ~30-45 minutes on CPU, ~10-15 minutes on GPU
- **Memory Usage:** ~2-4 GB RAM for training
- **Model Size:** ~85 MB for ResNet34 model file

---

## Summary

The modeling approach combines:
1. **Classical ML** (HOG + Ridge/RF) as baseline
2. **Deep Learning** (ResNet34 + Multi-task) as main model
3. **Sex Embeddings** for demographic information
4. **Multi-task Learning** for joint age/stage prediction
5. **Grad-CAM** for model interpretability

This design achieves strong performance while maintaining interpretability and fairness across demographic groups.
