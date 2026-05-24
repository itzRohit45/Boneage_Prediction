<p align="center">
  <h1 align="center">🦴 Automated Bone Age Prediction from Pediatric Hand X-Rays</h1>
  <p align="center">
    <strong>A Multi-Task Deep Learning & Classical ML Approach</strong>
  </p>
  <p align="center">
    <em>Pattern Recognition & Machine Learning (PRML) — Course Project</em>
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/scikit--learn-1.0+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/OpenCV-4.0+-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/MAE-1.646_years-brightgreen?style=flat-square" alt="MAE">
  <img src="https://img.shields.io/badge/Accuracy-79.3%25-blue?style=flat-square" alt="Accuracy">
  <img src="https://img.shields.io/badge/R²-0.600-orange?style=flat-square" alt="R²">
  <img src="https://img.shields.io/badge/Improvement-21%25_over_baseline-success?style=flat-square" alt="Improvement">
</p>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Problem Statement](#-problem-statement)
- [Dataset](#-dataset)
- [Methodology](#-methodology)
  - [Classical ML Pipeline](#1-classical-ml-pipeline-baseline)
  - [Deep Learning Pipeline](#2-deep-learning-pipeline-main-model)
- [Model Architecture](#-model-architecture)
- [Training Strategy](#-training-strategy)
- [Evaluation & Results](#-evaluation--results)
- [Grad-CAM Interpretability](#-grad-cam-interpretability)
- [Bias & Fairness Analysis](#-bias--fairness-analysis)
- [Project Structure](#-project-structure)
- [How to Run](#-how-to-run)
- [Output Structure](#-output-structure)
- [Key Design Decisions](#-key-design-decisions)
- [Tech Stack](#-tech-stack)
- [References](#-references)

---

## 🔬 Overview

This project implements an end-to-end **automated bone age assessment system** from pediatric hand X-ray radiographs using the **RSNA Bone Age Challenge** dataset. The system employs a **dual-methodology approach** — combining classical machine learning (HOG + Ridge/Random Forest) as a baseline with a **multi-task deep learning model** (ResNet34 backbone with sex embeddings) as the primary model.

### Key Highlights

| Feature | Details |
|---|---|
| **Dual Methodology** | Classical ML baseline + Deep Learning main model |
| **Multi-Task Learning** | Joint age regression + developmental stage classification |
| **Demographic Awareness** | Learnable sex embeddings for gender-specific bone patterns |
| **Interpretability** | Grad-CAM visualizations for clinical validation |
| **Fairness** | Comprehensive bias analysis across gender and age groups |
| **Best MAE** | **1.646 years** (21% improvement over classical baseline) |

---

## 🎯 Problem Statement

Bone age assessment is a critical clinical procedure used to evaluate skeletal maturity in pediatric patients. Traditionally performed by radiologists using the **Greulich & Pyle (GP)** or **Tanner-Whitehouse (TW)** atlas methods, the process is:

- **Time-consuming** — requires manual comparison with reference atlases
- **Subjective** — high inter-observer variability (up to ±2 years)
- **Experience-dependent** — accuracy depends heavily on radiologist expertise

This project automates the process using machine learning, providing:
- **Continuous age prediction** (regression) — predicts bone age in years
- **Developmental stage classification** — categorizes into Child / Adolescent / Adult
- **Attention maps** — highlights which bone structures influenced the prediction

---

## 📊 Dataset

**RSNA Pediatric Bone Age Challenge Dataset**

| Property | Value |
|---|---|
| Total Samples | **12,611** pediatric hand X-ray images |
| Age Range | 0 – 20 years |
| Image Format | PNG (grayscale X-ray radiographs) |
| Metadata | Patient ID, bone age (months), sex (M/F) |
| Source | RSNA Machine Learning Challenge |

### Data Splits (Stratified by Age Bins)

| Split | Samples | Percentage |
|---|---|---|
| Training | ~8,828 | 70% |
| Validation | ~1,891 | 15% |
| Test | ~1,892 | 15% |

### Label Engineering

```
Raw bone_age (months)  →  age_years = bone_age / 12
                       →  stage:  Child (< 10y) | Adolescent (10–15y) | Adult (> 15y)
Sex (M/F or True/False) →  sex_encoded:  Male = 0 | Female = 1
```

---

## 🧠 Methodology

The project implements **two parallel pipelines** for comparative analysis:

### 1. Classical ML Pipeline (Baseline)

```
Grayscale X-ray → Resize (128×128) → Normalize [0,1] → HOG Feature Extraction (8100-dim)
                                                              ↓
                                              ┌───────────────┴───────────────┐
                                              ↓                               ↓
                                    Ridge Regression (α=1.0)     Random Forest (100 trees)
                                     → Age (continuous)           → Stage (3 classes)
```

**HOG (Histogram of Oriented Gradients) Parameters:**
- Pixels per cell: `(8, 8)`
- Cells per block: `(2, 2)`
- Orientations: `9`
- Output dimensionality: **8,100 features**

### 2. Deep Learning Pipeline (Main Model)

```
Grayscale X-ray → Resize (224×224) → 3-Channel Repeat → ImageNet Normalization
                                                              ↓
                                                     ResNet34 Backbone (pretrained)
                                                        → 512-dim features
                                                              ↓
Sex (0/1)  → Embedding(2, 4) → 4-dim vector ──────→ Concatenation → 516-dim
                                                              ↓
                                              ┌───────────────┴───────────────┐
                                              ↓                               ↓
                                      Regression Head              Classification Head
                                     FC(516→256→128→1)            FC(516→256→128→3)
                                       → Age (years)              → Stage (3 classes)
```

---

## 🏗 Model Architecture

### Multi-Task ResNet34 with Sex Embeddings

```
┌─────────────────────────────────────────────────────────┐
│                    Input Layer                          │
│  • X-ray Image: (3 × 224 × 224)                       │
│  • Sex: scalar (0 = Male, 1 = Female)                  │
└─────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────┐
│              CNN Backbone — ResNet34                    │
│  • Pretrained on ImageNet (1.2M natural images)        │
│  • Final FC layer removed                              │
│  • Output: 512-dimensional image feature vector        │
└─────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────┐
│              Sex Embedding Layer                        │
│  • nn.Embedding(num_embeddings=2, embedding_dim=4)     │
│  • Learns gender-specific bone development patterns    │
│  • Output: 4-dimensional embedding vector              │
└─────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────┐
│           Feature Fusion (Concatenation)               │
│  • [512-dim CNN features] ⊕ [4-dim sex embedding]     │
│  • Combined output: 516-dimensional vector             │
└─────────────────────────────────────────────────────────┘
                         ↓
         ┌───────────────┴───────────────┐
         ↓                               ↓
┌──────────────────┐          ┌──────────────────┐
│ Regression Head  │          │Classification Head│
│  FC(516 → 256)   │          │  FC(516 → 256)   │
│  ReLU + Drop(0.3)│          │  ReLU + Drop(0.3)│
│  FC(256 → 128)   │          │  FC(256 → 128)   │
│  ReLU + Drop(0.3)│          │  ReLU + Drop(0.3)│
│  FC(128 → 1)     │          │  FC(128 → 3)     │
│                  │          │                  │
│ Output: Age (yrs)│          │ Output: Stage    │
└──────────────────┘          └──────────────────┘
```

### Hyperparameters

| Parameter | Value |
|---|---|
| Backbone | ResNet34 (pretrained on ImageNet) |
| Sex Embedding Dim | 4 |
| Dropout Rate | 0.3 |
| Batch Size | 32 |
| Optimizer | Adam |
| Learning Rate (Freeze) | 1×10⁻⁴ |
| Learning Rate (Finetune) | 1×10⁻⁵ |
| Classification Loss Weight (λ) | 0.5 |
| Early Stopping Patience | 5 epochs |

---

## 🎓 Training Strategy

### Two-Phase Transfer Learning

The model uses a **two-phase training strategy** to prevent catastrophic forgetting and enable effective transfer learning from natural images to medical X-rays:

#### Phase A — Frozen Backbone (10 epochs)
- ❄️ ResNet34 backbone weights are **frozen**
- Only the **sex embedding layer** and **task-specific heads** are trained
- Learning rate: `1×10⁻⁴`
- Purpose: Initialize task-specific layers while preserving pretrained features

#### Phase B — Full Fine-tuning (up to 40 epochs)
- 🔥 All layers are **unfrozen** for end-to-end training
- Lower learning rate: `1×10⁻⁵` (to preserve learned features)
- Early stopping monitors validation loss (patience = 5)
- Purpose: Adapt the CNN backbone to medical image domain

### Multi-Task Loss Function

```
L_total = L_regression + λ × L_classification
```

| Component | Loss Function | Weight |
|---|---|---|
| **L_regression** | MAE (Mean Absolute Error / L1 Loss) | 1.0 |
| **L_classification** | Cross-Entropy Loss | λ = 0.5 |

The classification task acts as an **auxiliary regularizer**, improving the shared representation learning and preventing overfitting on the regression task.

---

## 📈 Evaluation & Results

### Deep Learning Model Performance

| Metric | Value |
|---|---|
| **MAE** (Mean Absolute Error) | **1.646 years** |
| **RMSE** (Root Mean Squared Error) | **2.167 years** |
| **R²** (Coefficient of Determination) | **0.600** |
| **Accuracy** (Stage Classification) | **79.3%** |
| **F1-Score** (Weighted) | **0.785** |
| **QWK** (Quadratic Weighted Kappa) | **0.625** |

### Classical ML Baseline vs Deep Learning

| Metric | Classical ML (HOG + Ridge/RF) | Deep Learning (ResNet34) | Improvement |
|---|---|---|---|
| MAE (years) | ~2.08 | **1.646** | ↓ **21%** |
| Accuracy | ~65.5% | **79.3%** | ↑ **21%** |
| R² | ~0.42 | **0.600** | ↑ **43%** |

### Generated Visualizations

| Visualization | Description |
|---|---|
| `classical_scatter.png` | Classical ML predicted vs true age scatter plot |
| `final_dl_scatter.png` | Deep learning predicted vs true age scatter plot |
| `classical_confusion.png` | Classical ML stage classification confusion matrix |
| `final_dl_confusion.png` | Deep learning stage classification confusion matrix |
| `error_distribution.png` | Error distribution histogram + error vs true age |
| `training_history.png` | Training/validation loss and metrics over epochs |
| `age_stage_distribution.png` | Dataset age and stage distribution |
| `gradcam/` | Grad-CAM heatmap overlays (5 samples) |

---

## 🔍 Grad-CAM Interpretability

**Gradient-weighted Class Activation Mapping (Grad-CAM)** is used to visualize which regions of the hand X-ray the model focuses on when making predictions.

### How It Works

1. **Forward pass** — input image through the trained model
2. **Backward pass** — compute gradients w.r.t. the age prediction output
3. **Extract gradients** from the last convolutional layer of ResNet34
4. **Weight activation maps** by the gradient importance
5. **Apply ReLU** to retain only positive contributions
6. **Generate heatmap** and overlay on the original X-ray

### Clinical Relevance

The Grad-CAM visualizations help validate that the model focuses on **anatomically relevant structures**:
- 🦴 **Growth plates** (epiphyseal plates) — key indicators of skeletal maturity
- 🖐 **Carpal bones** (wrist) — ossification patterns change with age
- 👆 **Phalangeal joints** — finger bone development stages
- 📐 **Metacarpal bones** — bone density and shape changes

This interpretability is crucial for **clinical trust** and **radiologist validation** of AI predictions.

---

## ⚖️ Bias & Fairness Analysis

The project includes comprehensive bias analysis to ensure equitable performance across demographic groups:

### Gender-wise Analysis
- Separate MAE evaluation for **Male** vs **Female** patients
- Validates that the model doesn't systematically favor one gender

### Age-wise Analysis
Performance is evaluated across pediatric age groups:

| Age Group | Description |
|---|---|
| 0–5 years | Early childhood |
| 5–10 years | Late childhood |
| 10–15 years | Adolescence |
| 15–20 years | Near skeletal maturity |

This analysis reveals which age ranges are harder to predict and whether the model exhibits systematic bias.

---

## 📁 Project Structure

```
CODES+MODELS+OUTPUTS/
│
├── 📄 README.md                          # This file
├── 📄 REPORT.md                          # Detailed modeling report
├── 📄 PRML_REPORT.pdf                    # Final project report (PDF)
├── 📄 PRML_PPT.pptx                     # Presentation slides
│
├── 🐍 bone_age_training_pipeline.py      # Complete training pipeline
│   ├── Config                            # Centralized configuration
│   ├── LabelEngineer                     # Label preprocessing
│   ├── ImagePreprocessor                 # Image loading & preprocessing
│   ├── ClassicalRegressor                # HOG + Ridge regression
│   ├── ClassicalClassifier               # HOG + Random Forest
│   ├── RSNADataset                       # PyTorch Dataset class
│   ├── BoneAgeModel                      # Multi-task ResNet34 model
│   ├── Trainer                           # Training loop with early stopping
│   └── main()                            # Full pipeline orchestration
│
├── 🐍 model_evaluation_analysis.py       # Comprehensive evaluation script
│   ├── evaluate_model()                  # Test set evaluation
│   ├── bias_analysis()                   # Gender & age fairness analysis
│   ├── GradCAM                           # Grad-CAM implementation class
│   ├── plot_scatter()                    # Prediction scatter plots
│   ├── plot_confusion_matrix()           # Confusion matrix visualization
│   ├── plot_error_distribution()         # Error analysis plots
│   ├── plot_age_stage_distribution()     # Dataset distribution plots
│   └── main()                            # Evaluation-only pipeline
│
├── 🐍 gradcam_visualization_generator.py # Standalone Grad-CAM generator
│   ├── FixedBoneAgeModel                 # Robust tensor-dimension handling
│   ├── generate_gradcam_hook()           # Hook-based Grad-CAM generation
│   └── create_gradcam_visualizations()   # Batch visualization creation
│
└── 📂 OUTPUTS+MODELS/                   # All generated outputs
    ├── 📂 models/                        # Trained model files
    │   ├── classical_regressor.pkl       #   Ridge regression model (~33 KB)
    │   └── classical_classifier.pkl      #   Random Forest model (~16 MB)
    │
    ├── 📂 predictions/                   # Model predictions
    │   └── final_test_predictions_dl.csv #   Deep learning test predictions
    │
    ├── 📂 visualizations/                # All plots and charts
    │   ├── classical_scatter.png         #   Classical ML scatter plot
    │   ├── final_dl_scatter.png          #   DL model scatter plot
    │   ├── classical_confusion.png       #   Classical confusion matrix
    │   ├── final_dl_confusion.png        #   DL confusion matrix
    │   ├── error_distribution.png        #   Error analysis
    │   ├── training_history.png          #   Training convergence
    │   ├── age_stage_distribution.png    #   Dataset distribution
    │   └── 📂 gradcam/                   #   Grad-CAM heatmaps
    │       ├── gradcam_sample_1_7082.png
    │       ├── gradcam_sample_2_10889.png
    │       ├── gradcam_sample_3_4032.png
    │       ├── gradcam_sample_4_14980.png
    │       └── gradcam_sample_5_9826.png
    │
    ├── train.csv                         # Training split metadata
    ├── val.csv                           # Validation split metadata
    └── test.csv                          # Test split metadata
```

---

## 🚀 How to Run

### Prerequisites

- Python 3.8 or higher
- PyTorch with CUDA support (optional but recommended for GPU acceleration)
- ~4 GB RAM minimum

### Step 1 — Environment Setup

```bash
# Create and activate virtual environment
python -m venv bone_age_env
source bone_age_env/bin/activate    # macOS/Linux
# bone_age_env\Scripts\activate     # Windows

# Install dependencies
pip install torch torchvision torchaudio
pip install scikit-learn pandas numpy matplotlib seaborn
pip install opencv-python pillow scikit-image tqdm
```

### Step 2 — Prepare Dataset

Download the [RSNA Bone Age Challenge dataset](https://www.kaggle.com/datasets/kmader/rsna-bone-age) and organize as:

```
Project/
├── boneage-training-dataset/          # X-ray images (.png)
├── boneage-training-dataset.csv       # Metadata (id, boneage, male)
├── boneage-test-dataset/              # Test images (optional)
└── boneage-test-dataset.csv           # Test metadata (optional)
```

> **Note:** Update the file paths in `Config` class within each script to match your local setup.

### Step 3 — Run Training Pipeline

```bash
python bone_age_training_pipeline.py
```

This will:
- ✅ Load and preprocess the RSNA dataset (12,611 samples)
- ✅ Create stratified train/val/test splits (70/15/15)
- ✅ Train classical ML models (HOG + Ridge/Random Forest)
- ✅ Train deep learning model (ResNet34, Phase A → Phase B)
- ✅ Save trained models and generate initial visualizations

**⏱ Expected runtime:** ~30–45 min (CPU) | ~10–15 min (GPU)

### Step 4 — Run Comprehensive Evaluation

```bash
python model_evaluation_analysis.py
```

This will:
- ✅ Load pre-trained models (no retraining)
- ✅ Evaluate on the test set with full metrics
- ✅ Generate comparison visualizations
- ✅ Perform bias analysis (gender + age groups)
- ✅ Create Grad-CAM visualizations

### Step 5 — Generate Grad-CAM Visualizations (Standalone)

```bash
python gradcam_visualization_generator.py
```

This will:
- ✅ Load trained ResNet34 model
- ✅ Generate Grad-CAM heatmaps for 5 test samples
- ✅ Create side-by-side visualizations (Original | Heatmap | Overlay)

### Execution Order

```
1️⃣  bone_age_training_pipeline.py     → MUST run first (trains all models)
2️⃣  model_evaluation_analysis.py      → Run after Step 1 (comprehensive evaluation)
3️⃣  gradcam_visualization_generator.py → Run after Step 1 (interpretability analysis)
```

---

## 📦 Output Structure

After running all scripts:

```
outputs/
├── models/
│   ├── model_freeze.pth               # DL model (Phase A checkpoint) — ~85 MB
│   ├── model_best.pth                  # DL model (best checkpoint) — ~85 MB
│   ├── classical_regressor.pkl         # Ridge regression — ~33 KB
│   └── classical_classifier.pkl        # Random Forest — ~16 MB
│
├── predictions/
│   ├── test_predictions.csv            # DL predictions (from training pipeline)
│   └── final_test_predictions_dl.csv   # DL predictions (from evaluation)
│
├── visualizations/
│   ├── classical_scatter.png           # Classical: Predicted vs True Age
│   ├── final_dl_scatter.png            # DL: Predicted vs True Age
│   ├── classical_confusion.png         # Classical: Confusion Matrix
│   ├── final_dl_confusion.png          # DL: Confusion Matrix
│   ├── error_distribution.png          # Error histogram + residuals
│   ├── training_history.png            # Loss & metric convergence
│   ├── age_stage_distribution.png      # Dataset distribution
│   └── gradcam/                        # Grad-CAM heatmaps (5 samples)
│
├── train.csv                           # Training split (70%)
├── val.csv                             # Validation split (15%)
└── test.csv                            # Test split (15%)
```

---

## 💡 Key Design Decisions

### Why Multi-Task Learning?
- Age regression and stage classification are **inherently related tasks**
- The shared backbone learns **richer, more generalizable representations**
- Classification acts as an **implicit regularizer** for the regression task
- Joint training improves performance on **both tasks simultaneously**

### Why Sex Embeddings Instead of One-Hot?
- Bone development patterns differ significantly between males and females
- Learnable embeddings capture **complex sex-specific patterns** automatically
- **4-dimensional** embedding space is richer than 2-dimensional one-hot encoding
- Allows the model to learn **non-linear interactions** between sex and visual features

### Why Two-Phase Training?
- **Prevents catastrophic forgetting** of ImageNet features during initial training
- Task-specific layers can **initialize properly** before backbone fine-tuning
- Lower learning rate during fine-tuning **preserves** learned visual features
- Empirically shown to produce **better convergence** and final performance

### Why ResNet34?
- **Optimal balance** of model capacity and training efficiency
- 512-dimensional features are **sufficient** for bone age assessment
- Pretrained ImageNet weights provide a **strong initialization** for medical images
- Faster training than deeper variants (ResNet50/101) with competitive accuracy

---

## 🛠 Tech Stack

| Category | Technologies |
|---|---|
| **Language** | Python 3.8+ |
| **Deep Learning** | PyTorch, TorchVision |
| **Classical ML** | scikit-learn (Ridge, Random Forest) |
| **Image Processing** | OpenCV, Pillow, scikit-image |
| **Data Handling** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Feature Extraction** | HOG (scikit-image) |
| **Model Interpretability** | Grad-CAM (custom implementation) |

---

## 📚 References

1. **RSNA Bone Age Challenge** — Radiological Society of North America, Kaggle Competition
2. **Greulich, W.W. & Pyle, S.I.** — *Radiographic Atlas of Skeletal Development of the Hand and Wrist* (1959)
3. **He, K. et al.** — *Deep Residual Learning for Image Recognition* (CVPR 2016)
4. **Selvaraju, R.R. et al.** — *Grad-CAM: Visual Explanations from Deep Networks* (ICCV 2017)
5. **Bishop, C.M.** — *Pattern Recognition and Machine Learning* (Springer, 2006)
6. **Dalal, N. & Triggs, B.** — *Histograms of Oriented Gradients for Human Detection* (CVPR 2005)

---

## 🏥 Clinical Disclaimer

This project is developed for **academic and research purposes only**. It is not intended for clinical diagnosis or patient care. Any clinical application would require rigorous validation, regulatory approval, and oversight by qualified medical professionals.

---

## 📝 Troubleshooting

| Issue | Solution |
|---|---|
| **CUDA Error** | Models automatically fall back to CPU if GPU is unavailable |
| **Memory Error** | Reduce `BATCH_SIZE` in the `Config` class (try 16 or 8) |
| **Import Error** | Ensure all packages are installed via pip |
| **File Not Found** | Verify dataset paths in the `Config` class match your setup |
| **Image Load Error** | Script handles `.png`, `.jpg`, `.jpeg` formats automatically |

---

<p align="center">
  <strong>Built with ❤️ for PRML Course Project</strong>
</p>
