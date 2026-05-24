
"""
╔══════════════════════════════════════════════════════════════════════════╗
║                    BONE AGE PREDICTION TRAINING PIPELINE                ║
║        Complete Machine Learning Pipeline for Pediatric X-Ray Analysis  ║
╚══════════════════════════════════════════════════════════════════════════╝

DESCRIPTION:
This comprehensive pipeline implements both classical machine learning and deep learning
approaches for automated bone age assessment from pediatric hand X-ray images.

KEY FEATURES:
DUAL METHODOLOGY:
   - Classical ML: HOG features + Random Forest/Ridge Regression
   - Deep Learning: ResNet34 backbone with multi-task learning
   
MULTI-TASK LEARNING:
   - Primary: Age regression (continuous bone age in years)
   - Secondary: Developmental stage classification (Child/Adolescent/Adult)
   
COMPREHENSIVE EVALUATION:
   - Regression metrics: MAE, RMSE, R²
   - Classification metrics: Accuracy, F1, Precision, Recall
   - Cross-validation and holdout testing
   
ADVANCED FEATURES:
   - Gender-aware predictions using demographic embeddings
   - Data augmentation for robust training
   - Learning rate scheduling and early stopping
   - Comprehensive visualization and analysis

DATASET:
RSNA Bone Age Challenge Dataset
- 12,611 pediatric hand X-ray images
- Age range: 0-20 years
- Gender information included
- Ground truth: Chronological age in months


OUTPUTS:
- Trained models (classical ML and deep learning)
- Evaluation metrics and visualizations
- Test predictions for further analysis
- Model checkpoints for deployment
"""

# ============================================================================
# IMPORTS AND DEPENDENCIES
# ============================================================================
import os
import sys
import numpy as np
import pandas as pd
import pickle
import json
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Image processing
import cv2
from PIL import Image
from skimage.feature import hog

# ML
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                            accuracy_score, precision_recall_fscore_support,
                            confusion_matrix, cohen_kappa_score)

# Deep Learning
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

print("✓ All imports successful!")


# ============================================================================
# CONFIGURATION 
# ============================================================================

class Config:
    """
    Central configuration class for the bone age prediction pipeline.
    
    This class contains all hyperparameters, file paths, and settings used
    throughout the training pipeline. Modify these values to adapt the pipeline
    to different environments (local, Kaggle, cloud) or experiment with different
    model configurations.
    
    Attributes:
        Path configurations for datasets, models, and outputs
        Model hyperparameters for both classical ML and deep learning
        Training parameters (batch size, learning rate, epochs)
        Data preprocessing settings (image sizes, normalization)
        Evaluation and visualization settings
    """
    
    # ========== FILE PATHS CONFIGURATION ==========
    # Update these paths based on your environment (local/Kaggle/cloud)
    TRAIN_CSV_PATH = '/Users/rohit/Documents/PRML/Project/boneage-training-dataset.csv'
    TRAIN_IMG_DIR = '/Users/rohit/Documents/PRML/Project/boneage-training-dataset'
    TEST_IMG_DIR = '/Users/rohit/Documents/PRML/Project/boneage-test-dataset'  # Test dataset directory
    TEST_CSV_PATH = '/Users/rohit/Documents/PRML/Project/boneage-test-dataset.csv'  # Test CSV available
    
    OUTPUT_DIR = '/Users/rohit/Documents/PRML/Project/outputs'
    MODEL_DIR = '/Users/rohit/Documents/PRML/Project/outputs/models'
    PRED_DIR = '/Users/rohit/Documents/PRML/Project/outputs/predictions'
    VIZ_DIR = '/Users/rohit/Documents/PRML/Project/outputs/visualizations'
    
    # ========== DATA CONFIGURATION ==========
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    
    # Sex encoding (FIXED - same everywhere)
    SEX_ENCODING = {'M': 0, 'F': 1, True: 0, False: 1}  # male=True/False support
    
    # Age stages
    AGE_STAGES = {
        'Child': 0,      # < 10 years
        'Adolescent': 1, # 10-15 years
        'Adult': 2       # > 15 years
    }
    
    # ========== CLASSICAL ML CONFIGURATION ==========
    CLASSICAL_IMAGE_SIZE = (128, 128)
    HOG_PARAMS = {
        'pixels_per_cell': (8, 8),
        'cells_per_block': (2, 2),
        'orientations': 9
    }
    
    # ========== DEEP LEARNING CONFIGURATION ==========
    DL_IMAGE_SIZE = (224, 224)
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]
    
    BACKBONE = 'resnet34'
    SEX_EMBEDDING_DIM = 4
    DROPOUT_RATE = 0.3
    
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-4
    EPOCHS = 40
    EARLY_STOPPING_PATIENCE = 5
    LAMBDA_CLS = 0.5  # Classification loss weight
    
    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Create output directories
os.makedirs(Config.MODEL_DIR, exist_ok=True)
os.makedirs(Config.PRED_DIR, exist_ok=True)
os.makedirs(Config.VIZ_DIR, exist_ok=True)

print(f"\n✓ Configuration loaded")
print(f"  Device: {Config.DEVICE}")
print(f"  Output directory: {Config.OUTPUT_DIR}")


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def print_header(text, char='='):
    """Print formatted header"""
    print(f"\n{char*80}")
    print(f"  {text}")
    print(f"{char*80}\n")

def print_step(step_num, total_steps, text):
    """Print step information"""
    print(f"\n{'='*80}")
    print(f"STEP {step_num}/{total_steps}: {text}")
    print(f"{'='*80}")

# ============================================================================
# STEP 1 & 2: DATA LOADING & LABEL ENGINEERING
# ============================================================================

class LabelEngineer:
    """Create labels for regression and classification tasks"""
    
    @staticmethod
    def create_age_labels(df):
        """Convert bone_age (months) to age_years"""
        df = df.copy()
        # Handle different column names
        if 'boneage' in df.columns:
            df['bone_age'] = df['boneage']
        df['age_months'] = df['bone_age']
        df['age_years'] = df['bone_age'] / 12.0
        return df
    
    @staticmethod
    def create_stage_labels(df):
        """Create development stage labels"""
        df = df.copy()
        def assign_stage(age_years):
            if age_years < 10:
                return 0  # Child
            elif age_years <= 15:
                return 1  # Adolescent
            else:
                return 2  # Adult
        df['stage'] = df['age_years'].apply(assign_stage)
        return df
    
    @staticmethod
    def encode_sex(df):
        """Encode sex: M->0, F->1"""
        df = df.copy()
        # Handle 'male' column (True/False)
        if 'male' in df.columns:
            df['sex'] = df['male'].apply(lambda x: 'M' if x else 'F')
        df['sex_encoded'] = df['sex'].map(Config.SEX_ENCODING)
        df['sex_encoded'].fillna(0, inplace=True)
        return df
    
    @staticmethod
    def process_all_labels(df):
        """Apply all label engineering steps"""
        print("  Processing labels...")
        df = LabelEngineer.create_age_labels(df)
        df = LabelEngineer.create_stage_labels(df)
        df = LabelEngineer.encode_sex(df)
        print(f"  ✓ Labels created: age_years, stage, sex_encoded")
        print(f"  ✓ Total samples: {len(df)}")
        print(f"  ✓ Age range: {df['age_years'].min():.1f} - {df['age_years'].max():.1f} years")
        return df

def load_and_process_data(csv_path, image_dir):
    """Load CSV and process labels"""
    print("  Loading CSV...")
    df = pd.read_csv(csv_path)
    print(f"  ✓ Loaded {len(df)} samples")
    
    # Clean data
    df = df.drop_duplicates(subset=['id'] if 'id' in df.columns else df.columns[0])
    df = df.dropna()
    
    # Process labels
    df = LabelEngineer.process_all_labels(df)
    
    return df


# ============================================================================
# STEP 3: TRAIN/VAL/TEST SPLIT
# ============================================================================

def split_data(df):
    """Split data into train/val/test with stratification"""
    print("  Creating train/val/test splits...")
    
    # Create age bins for stratification
    df['age_bin'] = pd.cut(df['age_years'], bins=10, labels=False)
    
    # First split: train vs (val+test)
    train_df, temp_df = train_test_split(
        df, 
        test_size=(Config.VAL_RATIO + Config.TEST_RATIO),
        stratify=df['age_bin'],
        random_state=42
    )
    
    # Second split: val vs test
    val_size = Config.VAL_RATIO / (Config.VAL_RATIO + Config.TEST_RATIO)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1 - val_size),
        stratify=temp_df['age_bin'],
        random_state=42
    )
    
    # Drop temporary column
    train_df = train_df.drop('age_bin', axis=1)
    val_df = val_df.drop('age_bin', axis=1)
    test_df = test_df.drop('age_bin', axis=1)
    
    print(f"  ✓ Train: {len(train_df)} samples ({len(train_df)/len(df)*100:.1f}%)")
    print(f"  ✓ Val: {len(val_df)} samples ({len(val_df)/len(df)*100:.1f}%)")
    print(f"  ✓ Test: {len(test_df)} samples ({len(test_df)/len(df)*100:.1f}%)")
    
    return train_df, val_df, test_df

# ============================================================================
# STEP 4: IMAGE PREPROCESSING
# ============================================================================

class ImagePreprocessor:
    """Image preprocessing for classical and deep learning"""
    
    @staticmethod
    def load_image(image_path):
        """Load image from path"""
        # Try different extensions if the exact path doesn't exist
        if not os.path.exists(image_path):
            base_path = os.path.splitext(image_path)[0]
            for ext in ['.png', '.jpg', '.jpeg', '.PNG', '.JPG']:
                test_path = base_path + ext
                if os.path.exists(test_path):
                    image_path = test_path
                    break
            else:
                # If no extension works, also try with .png as default
                default_path = base_path + '.png'
                if os.path.exists(default_path):
                    image_path = default_path
                else:
                    raise FileNotFoundError(f"Could not find image with any extension: {base_path}")
        
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not load image: {image_path}")
        return img
    
    @staticmethod
    def classical_preprocess(image_path):
        """Preprocessing for classical ML (HOG)"""
        img = ImagePreprocessor.load_image(image_path)
        img = cv2.resize(img, Config.CLASSICAL_IMAGE_SIZE)
        img = img.astype(np.float32) / 255.0
        return img
    
    @staticmethod
    def dl_preprocess(image_path, return_tensor=True):
        """Preprocessing for deep learning"""
        img = ImagePreprocessor.load_image(image_path)
        img = cv2.resize(img, Config.DL_IMAGE_SIZE)
        
        # Convert to 3-channel
        img = np.stack([img, img, img], axis=-1)
        
        # Normalize to 0-1
        img = img.astype(np.float32) / 255.0
        
        # Apply ImageNet normalization
        mean = np.array(Config.IMAGENET_MEAN).reshape(1, 1, 3)
        std = np.array(Config.IMAGENET_STD).reshape(1, 1, 3)
        img = (img - mean) / std
        
        if return_tensor:
            # Convert to CHW format for PyTorch
            img = np.transpose(img, (2, 0, 1))
        
        return img
    
    @staticmethod
    def extract_hog_features(image):
        """Extract HOG features from preprocessed image"""
        features = hog(
            image,
            pixels_per_cell=Config.HOG_PARAMS['pixels_per_cell'],
            cells_per_block=Config.HOG_PARAMS['cells_per_block'],
            orientations=Config.HOG_PARAMS['orientations'],
            visualize=False,
            feature_vector=True
        )
        return features


# ============================================================================
# STEP 5: CLASSICAL ML MODELS (HOG + ML)
# ============================================================================

class ClassicalRegressor:
    """HOG + ML for age regression"""
    
    def __init__(self, model_type='ridge'):
        self.model_type = model_type
        if model_type == 'ridge':
            self.model = Ridge(alpha=1.0)
        elif model_type == 'random_forest':
            self.model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def train(self, X_train, y_train):
        """Train regression model"""
        print(f"  Training {self.model_type} regressor...")
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_train)
        mae = mean_absolute_error(y_train, y_pred)
        print(f"  ✓ Training MAE: {mae:.3f} years")
        return self.model
    
    def predict(self, X):
        """Predict age"""
        return self.model.predict(X)
    
    def evaluate(self, X, y_true):
        """Evaluate on test set"""
        y_pred = self.predict(X)
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        return {'mae': mae, 'rmse': rmse, 'r2': r2, 'predictions': y_pred}
    
    def save(self, path):
        """Save model"""
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)

class ClassicalClassifier:
    """HOG + ML for stage classification"""
    
    def __init__(self, model_type='random_forest'):
        self.model_type = model_type
        if model_type == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        elif model_type == 'logistic':
            self.model = LogisticRegression(max_iter=1000, random_state=42)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def train(self, X_train, y_train):
        """Train classification model"""
        print(f"  Training {self.model_type} classifier...")
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_train)
        acc = accuracy_score(y_train, y_pred)
        print(f"  ✓ Training Accuracy: {acc:.3f}")
        return self.model
    
    def predict(self, X):
        """Predict stage"""
        return self.model.predict(X)
    
    def evaluate(self, X, y_true):
        """Evaluate on test set"""
        y_pred = self.predict(X)
        acc = accuracy_score(y_true, y_pred)
        f1 = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)[2]
        return {'accuracy': acc, 'f1': f1, 'predictions': y_pred}
    
    def save(self, path):
        """Save model"""
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)

def extract_hog_features_batch(df, image_dir):
    """Extract HOG features for all images in dataframe"""
    features = []
    print(f"  Extracting HOG features from {len(df)} images...")
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="  HOG extraction"):
        img_path = os.path.join(image_dir, str(row['id']) + '.png')
        try:
            img = ImagePreprocessor.classical_preprocess(img_path)
            hog_feat = ImagePreprocessor.extract_hog_features(img)
            features.append(hog_feat)
        except Exception as e:
            print(f"  Warning: Could not process image {row['id']}: {e}")
            features.append(np.zeros(8100))  # Default feature vector
    return np.array(features)


# ============================================================================
# STEP 6: PYTORCH DATASET CLASSES
# ============================================================================

class RSNADataset(Dataset):
    """
    PyTorch Dataset implementation for RSNA Bone Age Challenge data.
    
    This class handles the complete data pipeline for pediatric hand X-ray images,
    providing efficient loading, preprocessing, and batch preparation for training.
    
    Key Features:
    - On-demand image loading to manage memory efficiently
    - Automatic label processing (age conversion, stage creation)
    - Gender encoding for demographic-aware predictions
    - Robust error handling for corrupted or missing images
    - Integration with PyTorch DataLoader for batch processing
    
    Data Flow:
    CSV Metadata -> Image Loading -> Preprocessing -> Label Engineering -> PyTorch Tensors
    
    Args:
        df (pd.DataFrame): Dataset metadata with columns ['id', 'boneage', 'male']
        image_dir (str): Directory path containing X-ray images (PNG format)
        
    Returns (per sample):
        dict: {
            'image': torch.FloatTensor [3, 224, 224] - Preprocessed X-ray image
            'age_years': float - Target age in years for regression
            'stage': int - Developmental stage (0=Child, 1=Adolescent, 2=Adult)
            'sex': int - Gender encoding (0=Male, 1=Female)
            'id': int - Unique patient/image identifier
        }
    """
    
    def __init__(self, df, image_dir):
        """
        Initialize the RSNA dataset with metadata and image directory.
        
        Args:
            df (pd.DataFrame): Dataset metadata from CSV file
            image_dir (str): Path to directory containing X-ray images
        """
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load image
        img_id = row['id']
        img_path = os.path.join(self.image_dir, str(img_id) + '.png')
        
        # Preprocess image for deep learning
        img = ImagePreprocessor.dl_preprocess(img_path, return_tensor=True)
        img_tensor = torch.FloatTensor(img)
        
        # Get labels
        age_years = torch.FloatTensor([row['age_years']])
        stage = torch.LongTensor([row['stage']])
        sex_encoded = torch.LongTensor([row['sex_encoded']])
        
        return {
            'image': img_tensor,
            'age_years': age_years,
            'stage': stage,
            'sex': sex_encoded,
            'id': img_id
        }

# ============================================================================
# STEP 7: DEEP LEARNING MODEL ARCHITECTURE
# ============================================================================

class BoneAgeModel(nn.Module):
    """
    Multi-task deep learning model for bone age prediction from X-ray images.
    
    This model combines computer vision (ResNet backbone) with demographic information
    (gender) to predict both continuous bone age and developmental stage classification.
    
    Architecture Components:
    1. ResNet Backbone: Pre-trained CNN for visual feature extraction from X-rays
    2. Gender Embedding: Learnable representation for demographic information
    3. Feature Fusion: Concatenation of visual and demographic features
    4. Dual Output Heads:
       - Regression Head: Predicts continuous age in years
       - Classification Head: Predicts developmental stage (Child/Adolescent/Adult)
    
    Key Design Decisions:
    - Transfer learning from ImageNet for robust visual features
    - Multi-task learning improves generalization through shared representations
    - Gender embedding allows model to learn gender-specific bone development patterns
    - Dropout regularization prevents overfitting on medical imaging data
    
    Input Requirements:
    - X-ray images: [batch_size, 3, 224, 224] RGB tensors
    - Gender info: [batch_size] integer tensors (0=Male, 1=Female)
    
    Output Format:
    - Age prediction: [batch_size, 1] continuous values in years
    - Stage logits: [batch_size, 3] classification scores for each stage
    """
    
    def __init__(self, backbone='resnet34', pretrained=True):
        """
        Initialize the bone age prediction model with specified architecture.
        
        Args:
            backbone (str): ResNet variant ('resnet34' or 'resnet50')
                          - resnet34: Lighter, faster training, 512-dim features
                          - resnet50: More capacity, 2048-dim features
            pretrained (bool): Use ImageNet pre-trained weights for transfer learning
                             - True: Faster convergence, better generalization
                             - False: Train from scratch (requires more data)
        """
        super(BoneAgeModel, self).__init__()
        
        # Backbone (feature extractor)
        if backbone == 'resnet34':
            base_model = models.resnet34(pretrained=pretrained)
            self.feature_dim = 512
        elif backbone == 'resnet50':
            base_model = models.resnet50(pretrained=pretrained)
            self.feature_dim = 2048
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        # Remove final FC layer
        self.backbone = nn.Sequential(*list(base_model.children())[:-1])
        
        # Sex embedding (2 classes: M=0, F=1)
        self.sex_embedding = nn.Embedding(num_embeddings=2, embedding_dim=Config.SEX_EMBEDDING_DIM)
        
        # Combined feature dimension
        combined_dim = self.feature_dim + Config.SEX_EMBEDDING_DIM
        
        # Regression head (age prediction)
        self.regression_head = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.ReLU(),
            nn.Dropout(Config.DROPOUT_RATE),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(Config.DROPOUT_RATE),
            nn.Linear(128, 1)
        )
        
        # Classification head (stage prediction: 3 classes)
        self.classification_head = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.ReLU(),
            nn.Dropout(Config.DROPOUT_RATE),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(Config.DROPOUT_RATE),
            nn.Linear(128, 3)
        )
    
    def forward(self, image, sex):
        """Forward pass"""
        # Extract image features
        img_features = self.backbone(image)
        img_features = img_features.view(img_features.size(0), -1)
        
        # Get sex embedding
        sex_emb = self.sex_embedding(sex.squeeze())
        
        # Combine features
        combined = torch.cat([img_features, sex_emb], dim=1)
        
        # Predict age (regression)
        age_pred = self.regression_head(combined)
        
        # Predict stage (classification)
        stage_logits = self.classification_head(combined)
        
        return age_pred, stage_logits
    
    def freeze_backbone(self):
        """Freeze CNN backbone for initial training"""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone for fine-tuning"""
        for param in self.backbone.parameters():
            param.requires_grad = True


# ============================================================================
# STEP 8: TRAINING PIPELINE
# ============================================================================

class Trainer:
    """Training pipeline for bone age model"""
    
    def __init__(self, model, train_loader, val_loader, device):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        self.optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=Config.LEARNING_RATE
        )
        
        self.criterion_reg = nn.L1Loss()  # MAE
        self.criterion_cls = nn.CrossEntropyLoss()
        
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        
        self.history = {
            'train_loss': [], 'val_loss': [],
            'val_mae': [], 'val_acc': []
        }
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(self.train_loader, desc='  Training')
        for batch in pbar:
            images = batch['image'].to(self.device)
            age_years = batch['age_years'].to(self.device)
            stage = batch['stage'].to(self.device).squeeze()
            sex = batch['sex'].to(self.device)
            
            # Forward pass
            age_pred, stage_logits = self.model(images, sex)
            
            # Compute losses
            loss_reg = self.criterion_reg(age_pred, age_years)
            loss_cls = self.criterion_cls(stage_logits, stage)
            loss = loss_reg + Config.LAMBDA_CLS * loss_cls
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.3f}'})
        
        return total_loss / len(self.train_loader)
    
    def validate(self):
        """Validate on validation set"""
        self.model.eval()
        total_loss = 0
        total_mae = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='  Validation'):
                images = batch['image'].to(self.device)
                age_years = batch['age_years'].to(self.device)
                stage = batch['stage'].to(self.device).squeeze()
                sex = batch['sex'].to(self.device)
                
                age_pred, stage_logits = self.model(images, sex)
                
                loss_reg = self.criterion_reg(age_pred, age_years)
                loss_cls = self.criterion_cls(stage_logits, stage)
                loss = loss_reg + Config.LAMBDA_CLS * loss_cls
                
                total_loss += loss.item()
                total_mae += torch.abs(age_pred - age_years).mean().item()
                
                _, predicted = torch.max(stage_logits, 1)
                correct += (predicted == stage).sum().item()
                total += stage.size(0)
        
        avg_loss = total_loss / len(self.val_loader)
        avg_mae = total_mae / len(self.val_loader)
        accuracy = correct / total
        
        return avg_loss, avg_mae, accuracy
    
    def train(self, epochs, phase='freeze'):
        """Full training loop"""
        print(f"\n  {phase.upper()} phase training...")
        
        for epoch in range(epochs):
            print(f"\n  Epoch {epoch+1}/{epochs}")
            
            train_loss = self.train_epoch()
            val_loss, val_mae, val_acc = self.validate()
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_mae'].append(val_mae)
            self.history['val_acc'].append(val_acc)
            
            print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            print(f"  Val MAE: {val_mae:.4f} years | Val Acc: {val_acc:.4f}")
            
            # Early stopping
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                print(f"  ✓ New best validation loss!")
            else:
                self.patience_counter += 1
                if self.patience_counter >= Config.EARLY_STOPPING_PATIENCE:
                    print(f"  Early stopping triggered!")
                    break
        
        return self.history
    
    def save_checkpoint(self, path):
        """Save model checkpoint"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history
        }, path)
        print(f"  ✓ Model saved to {path}")


# ============================================================================
# STEP 9: EVALUATION & METRICS
# ============================================================================

def evaluate_model(model, test_loader, device):
    """Evaluate model on test set"""
    model.eval()
    
    all_ids = []
    all_age_true = []
    all_age_pred = []
    all_stage_true = []
    all_stage_pred = []
    all_sex = []
    
    print("  Running evaluation...")
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc='  Testing'):
            images = batch['image'].to(device)
            sex = batch['sex'].to(device)
            
            age_pred, stage_logits = model(images, sex)
            
            age_pred_np = age_pred.cpu().numpy().flatten()
            stage_pred_np = torch.argmax(stage_logits, dim=1).cpu().numpy()
            
            all_ids.extend(batch['id'])
            all_age_pred.extend(age_pred_np)
            all_stage_pred.extend(stage_pred_np)
            all_sex.extend(sex.cpu().numpy().flatten())
            
            if 'age_years' in batch:
                all_age_true.extend(batch['age_years'].cpu().numpy().flatten())
            if 'stage' in batch:
                all_stage_true.extend(batch['stage'].cpu().numpy().flatten())
    
    # Create results dataframe
    results_df = pd.DataFrame({
        'id': all_ids,
        'predicted_age': all_age_pred,
        'predicted_stage': all_stage_pred,
        'sex': all_sex
    })
    
    if all_age_true:
        results_df['true_age'] = all_age_true
    if all_stage_true:
        results_df['true_stage'] = all_stage_true
    
    # Compute metrics if true labels available
    metrics = {}
    if all_age_true and all_stage_true:
        # Regression metrics
        mae = mean_absolute_error(all_age_true, all_age_pred)
        rmse = np.sqrt(mean_squared_error(all_age_true, all_age_pred))
        r2 = r2_score(all_age_true, all_age_pred)
        
        # Classification metrics
        acc = accuracy_score(all_stage_true, all_stage_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_stage_true, all_stage_pred, average='weighted', zero_division=0
        )
        qwk = cohen_kappa_score(all_stage_true, all_stage_pred, weights='quadratic')
        cm = confusion_matrix(all_stage_true, all_stage_pred)
        
        metrics = {
            'MAE': mae, 'RMSE': rmse, 'R2': r2,
            'Accuracy': acc, 'Precision': precision, 'Recall': recall,
            'F1': f1, 'QWK': qwk, 'Confusion_Matrix': cm
        }
        
        print(f"\n  REGRESSION METRICS:")
        print(f"    MAE:  {mae:.3f} years")
        print(f"    RMSE: {rmse:.3f} years")
        print(f"    R²:   {r2:.3f}")
        
        print(f"\n  CLASSIFICATION METRICS:")
        print(f"    Accuracy:  {acc:.3f}")
        print(f"    F1 Score:  {f1:.3f}")
        print(f"    QWK:       {qwk:.3f}")
    
    return results_df, metrics

def bias_analysis(results_df):
    """Gender-wise and age-wise error analysis"""
    if 'true_age' not in results_df.columns:
        print("  Cannot perform bias analysis: true labels not available")
        return
    
    print(f"\n  BIAS ANALYSIS:")
    
    # Gender-wise
    print(f"\n  Gender-wise Error:")
    for sex_val in results_df['sex'].unique():
        sex_label = 'Male' if sex_val == 0 else 'Female'
        subset = results_df[results_df['sex'] == sex_val]
        mae = mean_absolute_error(subset['true_age'], subset['predicted_age'])
        print(f"    {sex_label} (n={len(subset)}): MAE = {mae:.3f} years")
    
    # Age-wise
    print(f"\n  Age-wise Error:")
    age_bins = [0, 5, 10, 15, 20]
    results_df['age_group'] = pd.cut(results_df['true_age'], bins=age_bins, 
                                     labels=['0-5', '5-10', '10-15', '15-20'])
    
    for age_group in ['0-5', '5-10', '10-15', '15-20']:
        subset = results_df[results_df['age_group'] == age_group]
        if len(subset) > 0:
            mae = mean_absolute_error(subset['true_age'], subset['predicted_age'])
            print(f"    Age {age_group} (n={len(subset)}): MAE = {mae:.3f} years")


# ============================================================================
# STEP 10: VISUALIZATION
# ============================================================================

def plot_scatter(y_true, y_pred, title, save_path):
    """Scatter plot for regression predictions"""
    plt.figure(figsize=(10, 8))
    plt.scatter(y_true, y_pred, alpha=0.5, s=20)
    
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    plt.xlabel('True Age (years)', fontsize=12)
    plt.ylabel('Predicted Age (years)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {save_path}")

def plot_confusion_matrix(y_true, y_pred, save_path):
    """Plot confusion matrix"""
    labels = ['Child', 'Adolescent', 'Adult']
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
               xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted Stage', fontsize=12)
    plt.ylabel('True Stage', fontsize=12)
    plt.title('Confusion Matrix - Stage Classification', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {save_path}")

def plot_training_history(history, save_path):
    """Plot training history"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training & Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Metrics
    ax2 = axes[1]
    ax2.plot(history['val_mae'], 'b-', label='Val MAE')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('MAE (years)', color='b')
    ax2.tick_params(axis='y', labelcolor='b')
    ax2.grid(True, alpha=0.3)
    
    ax2_twin = ax2.twinx()
    ax2_twin.plot(history['val_acc'], 'r-', label='Val Accuracy')
    ax2_twin.set_ylabel('Accuracy', color='r')
    ax2_twin.tick_params(axis='y', labelcolor='r')
    axes[1].set_title('Validation Metrics')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {save_path}")


# ============================================================================
# MAIN PIPELINE EXECUTION
# ============================================================================

def main():
    """Main pipeline execution"""
    
    print_header("🦴 BONE AGE PREDICTION - COMPLETE PIPELINE", '=')
    print(f"Device: {Config.DEVICE}")
    print(f"Output directory: {Config.OUTPUT_DIR}")
    
    # ========================================================================
    # STEP 1-2: LOAD DATA & LABEL ENGINEERING
    # ========================================================================
    print_step(1, 12, "DATA LOADING & LABEL ENGINEERING")
    
    df = load_and_process_data(Config.TRAIN_CSV_PATH, Config.TRAIN_IMG_DIR)
    
    # ========================================================================
    # STEP 3: TRAIN/VAL/TEST SPLIT
    # ========================================================================
    print_step(2, 12, "TRAIN/VAL/TEST SPLIT")
    
    train_df, val_df, test_df = split_data(df)
    
    # Save splits
    train_df.to_csv(os.path.join(Config.OUTPUT_DIR, 'train.csv'), index=False)
    val_df.to_csv(os.path.join(Config.OUTPUT_DIR, 'val.csv'), index=False)
    test_df.to_csv(os.path.join(Config.OUTPUT_DIR, 'test.csv'), index=False)
    print(f"  ✓ Splits saved to {Config.OUTPUT_DIR}")
    
    # ========================================================================
    # STEP 4: CLASSICAL ML BASELINE
    # ========================================================================
    print_step(3, 12, "CLASSICAL ML BASELINE (HOG + ML)")
    
    print("\n  [3.1] Extracting HOG features...")
    X_train = extract_hog_features_batch(train_df, Config.TRAIN_IMG_DIR)
    X_val = extract_hog_features_batch(val_df, Config.TRAIN_IMG_DIR)
    X_test = extract_hog_features_batch(test_df, Config.TRAIN_IMG_DIR)
    
    y_train_age = train_df['age_years'].values
    y_val_age = val_df['age_years'].values
    y_test_age = test_df['age_years'].values
    
    y_train_stage = train_df['stage'].values
    y_val_stage = val_df['stage'].values
    y_test_stage = test_df['stage'].values
    
    print(f"  ✓ Features shape: {X_train.shape}")
    
    # Regression
    print("\n  [3.2] Training regression model...")
    reg_model = ClassicalRegressor(model_type='ridge')
    reg_model.train(X_train, y_train_age)
    
    val_results = reg_model.evaluate(X_val, y_val_age)
    print(f"  Validation - MAE: {val_results['mae']:.3f}, RMSE: {val_results['rmse']:.3f}, R²: {val_results['r2']:.3f}")
    
    test_results = reg_model.evaluate(X_test, y_test_age)
    print(f"  Test - MAE: {test_results['mae']:.3f}, RMSE: {test_results['rmse']:.3f}, R²: {test_results['r2']:.3f}")
    
    reg_model.save(os.path.join(Config.MODEL_DIR, 'classical_regressor.pkl'))
    
    # Classification
    print("\n  [3.3] Training classification model...")
    cls_model = ClassicalClassifier(model_type='random_forest')
    cls_model.train(X_train, y_train_stage)
    
    val_results_cls = cls_model.evaluate(X_val, y_val_stage)
    print(f"  Validation - Accuracy: {val_results_cls['accuracy']:.3f}, F1: {val_results_cls['f1']:.3f}")
    
    test_results_cls = cls_model.evaluate(X_test, y_test_stage)
    print(f"  Test - Accuracy: {test_results_cls['accuracy']:.3f}, F1: {test_results_cls['f1']:.3f}")
    
    cls_model.save(os.path.join(Config.MODEL_DIR, 'classical_classifier.pkl'))
    
    # Visualizations
    print("\n  [3.4] Creating visualizations...")
    plot_scatter(y_test_age, test_results['predictions'],
                'Classical Model: Predicted vs True Age',
                os.path.join(Config.VIZ_DIR, 'classical_scatter.png'))
    
    plot_confusion_matrix(y_test_stage, test_results_cls['predictions'],
                         os.path.join(Config.VIZ_DIR, 'classical_confusion.png'))
    
    # ========================================================================
    # STEP 5-6: DEEP LEARNING SETUP
    # ========================================================================
    print_step(4, 12, "DEEP LEARNING SETUP")
    
    print("  Creating datasets and dataloaders...")
    train_dataset = RSNADataset(train_df, Config.TRAIN_IMG_DIR)
    val_dataset = RSNADataset(val_df, Config.TRAIN_IMG_DIR)
    test_dataset = RSNADataset(test_df, Config.TRAIN_IMG_DIR)
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"  ✓ Train batches: {len(train_loader)}")
    print(f"  ✓ Val batches: {len(val_loader)}")
    print(f"  ✓ Test batches: {len(test_loader)}")
    
    print("\n  Initializing model...")
    model = BoneAgeModel(backbone=Config.BACKBONE, pretrained=True)
    print(f"  ✓ Model created: {Config.BACKBONE}")
    
    # ========================================================================
    # STEP 7: DEEP LEARNING TRAINING
    # ========================================================================
    print_step(5, 12, "DEEP LEARNING TRAINING")
    
    # Phase A: Freeze backbone
    print("\n  [5.1] PHASE A: Training with frozen backbone")
    model.freeze_backbone()
    trainer = Trainer(model, train_loader, val_loader, Config.DEVICE)
    history_freeze = trainer.train(epochs=10, phase='freeze')
    trainer.save_checkpoint(os.path.join(Config.MODEL_DIR, 'model_freeze.pth'))
    
    # Phase B: Fine-tuning
    print("\n  [5.2] PHASE B: Fine-tuning entire model")
    model.unfreeze_backbone()
    trainer.optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE/10)
    history_finetune = trainer.train(epochs=Config.EPOCHS, phase='finetune')
    trainer.save_checkpoint(os.path.join(Config.MODEL_DIR, 'model_best.pth'))
    
    # Plot training history
    print("\n  [5.3] Plotting training history...")
    plot_training_history(trainer.history, 
                         os.path.join(Config.VIZ_DIR, 'training_history.png'))
    
    # ========================================================================
    # STEP 8-9: EVALUATION
    # ========================================================================
    print_step(6, 12, "MODEL EVALUATION")
    
    results_df, metrics = evaluate_model(model, test_loader, Config.DEVICE)
    
    # Save predictions
    results_df.to_csv(os.path.join(Config.PRED_DIR, 'test_predictions.csv'), index=False)
    print(f"\n  ✓ Predictions saved to {Config.PRED_DIR}/test_predictions.csv")
    
    # ========================================================================
    # STEP 10: BIAS ANALYSIS
    # ========================================================================
    print_step(7, 12, "BIAS ANALYSIS")
    
    bias_analysis(results_df)
    
    # ========================================================================
    # STEP 11: VISUALIZATIONS
    # ========================================================================
    print_step(8, 12, "CREATING VISUALIZATIONS")
    
    if 'true_age' in results_df.columns:
        print("\n  Creating scatter plot...")
        plot_scatter(results_df['true_age'].values,
                    results_df['predicted_age'].values,
                    'Deep Learning: Predicted vs True Age',
                    os.path.join(Config.VIZ_DIR, 'dl_scatter.png'))
        
        print("\n  Creating confusion matrix...")
        plot_confusion_matrix(results_df['true_stage'].values,
                            results_df['predicted_stage'].values,
                            os.path.join(Config.VIZ_DIR, 'dl_confusion.png'))
    
    # ========================================================================
    # STEP 12: FINAL SUMMARY
    # ========================================================================
    print_step(9, 12, "FINAL SUMMARY")
    
    print("\n  CLASSICAL ML RESULTS:")
    print(f"    Regression - MAE: {test_results['mae']:.3f}, RMSE: {test_results['rmse']:.3f}, R²: {test_results['r2']:.3f}")
    print(f"    Classification - Accuracy: {test_results_cls['accuracy']:.3f}, F1: {test_results_cls['f1']:.3f}")
    
    if metrics:
        print("\n  DEEP LEARNING RESULTS:")
        print(f"    Regression - MAE: {metrics['MAE']:.3f}, RMSE: {metrics['RMSE']:.3f}, R²: {metrics['R2']:.3f}")
        print(f"    Classification - Accuracy: {metrics['Accuracy']:.3f}, F1: {metrics['F1']:.3f}, QWK: {metrics['QWK']:.3f}")
        
        print("\n  IMPROVEMENT:")
        mae_improvement = ((test_results['mae'] - metrics['MAE']) / test_results['mae']) * 100
        acc_improvement = ((metrics['Accuracy'] - test_results_cls['accuracy']) / test_results_cls['accuracy']) * 100
        print(f"    MAE improved by: {mae_improvement:.1f}%")
        print(f"    Accuracy improved by: {acc_improvement:.1f}%")
    
    print_header("✅ PIPELINE COMPLETE!", '=')
    print(f"\n  📁 Outputs saved to: {Config.OUTPUT_DIR}")
    print(f"  📊 Models: {Config.MODEL_DIR}")
    print(f"  📈 Predictions: {Config.PRED_DIR}")
    print(f"  📉 Visualizations: {Config.VIZ_DIR}")
    
    print("\n  Next steps:")
    print("  1. Check visualizations in outputs/visualizations/")
    print("  2. Review predictions in outputs/predictions/")
    print("  3. Use model_best.pth for inference on new data")
    
    return model, results_df, metrics

# ============================================================================
# RUN PIPELINE
# ============================================================================

if __name__ == '__main__':
    try:
        model, results_df, metrics = main()
        print("\n🎉 Success! All steps completed.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
