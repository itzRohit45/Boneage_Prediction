
"""
╔══════════════════════════════════════════════════════════════════════════╗
║                    GRAD-CAM VISUALIZATION GENERATOR                      ║
║              Model Interpretability for Bone Age Prediction              ║
╚══════════════════════════════════════════════════════════════════════════╝


DESCRIPTION:
This script implements Grad-CAM visualization to understand what regions of pediatric
hand X-ray images the deep learning model focuses on when making bone age predictions.
This is crucial for model interpretability and clinical validation.

KEY FEATURES:
 GRAD-CAM IMPLEMENTATION:
   - Gradient-based attention visualization
   - Heatmap generation showing model focus areas
   - Overlay on original X-ray images for clinical interpretation
   
CLINICAL INSIGHTS:
   - Visualize which bone structures influence age predictions
   - Identify if model focuses on clinically relevant areas
   - Support radiologist validation and trust in AI predictions
   
COMPREHENSIVE OUTPUT:
   - Individual Grad-CAM heatmaps for selected test cases
   - Side-by-side comparison: Original image vs Heatmap overlay
   - Prediction confidence scores and actual vs predicted ages
   
 TECHNICAL FEATURES:
   - Proper tensor dimension handling for batch processing
   - GPU acceleration support
   - Multiple visualization color schemes
   - Customizable intensity thresholds

METHODOLOGY:
1. Load trained ResNet34-based bone age model
2. Register forward and backward hooks on target convolutional layer
3. Perform forward pass and compute gradients for target class
4. Generate activation maps weighted by gradients
5. Resize and overlay heatmaps on original images
6. Save high-resolution visualizations for analysis


OUTPUTS:
- Individual Grad-CAM visualizations in outputs/visualizations/gradcam/
- Combined overlay images showing model attention
- Prediction metadata with confidence scores

CLINICAL RELEVANCE:
Helps radiologists understand AI decision-making process and validates
that the model focuses on anatomically relevant bone structures for
age assessment (growth plates, bone density, ossification centers).
"""

# ============================================================================
# IMPORTS AND DEPENDENCIES
# ============================================================================

import os                    # File system operations
import cv2                   # OpenCV for image processing
import numpy as np           # Numerical computing
import pandas as pd          # Data manipulation
import torch                 # PyTorch deep learning framework
import torch.nn as nn        # Neural network modules
import torch.nn.functional as F  # Functional neural network operations
import matplotlib.pyplot as plt  # Plotting and visualization
from PIL import Image        # Python Imaging Library
import sys                   # System-specific parameters

# Add current directory to path
sys.path.append('/Users/rohit/Documents/PRML/Project')

# Import our model and preprocessor
from  bone_age_training_pipeline import BoneAgeModel, ImagePreprocessor, Config

class FixedBoneAgeModel(BoneAgeModel):
    """
    Enhanced version of BoneAgeModel with robust tensor dimension handling.
    
    This class extends the original BoneAgeModel to properly handle various
    tensor dimension scenarios that can occur during Grad-CAM computation.
    The main improvements focus on preventing dimension-related errors that
    can occur when processing single images or batches of different sizes.
    
    Key Improvements:
    - Robust handling of sex tensor dimensions (batch vs single sample)
    - Prevention of dimension collapse during tensor operations
    - Proper batch dimension maintenance throughout forward pass
    - Error-resistant tensor concatenation for feature fusion
    
    This is essential for Grad-CAM computation which often processes
    individual images and can lead to dimension mismatches.
    """
    
    def forward(self, image, sex):
        """
        Forward pass with enhanced tensor dimension handling.
        
        Args:
            image (torch.Tensor): Input X-ray image tensor [batch_size, 3, 224, 224]
            sex (torch.Tensor): Gender information [batch_size] or scalar
            
        Returns:
            tuple: (age_prediction, stage_logits)
                - age_prediction: Continuous age in years [batch_size, 1]
                - stage_logits: Classification logits [batch_size, num_classes]
                
        Note:
            This method includes robust dimension handling to prevent errors
            during Grad-CAM computation when processing individual samples.
        """
        """Forward pass with proper tensor dimension handling"""
        # STEP 1: Extract visual features from X-ray image using ResNet backbone
        # The backbone processes the input image through convolutional layers
        # to extract hierarchical visual features relevant for bone age assessment
        img_features = self.backbone(image)  # [batch_size, 512, 7, 7] -> global avg pool -> [batch_size, 512]
        img_features = img_features.view(img_features.size(0), -1)  # Flatten to [batch_size, 512]
        
        # STEP 2: Process gender information with robust tensor dimension handling
        # This is critical for Grad-CAM where single images may cause dimension issues
        # Gender provides important context as bone development varies between males/females
        if sex.ndim > 1:
            sex = sex.squeeze(-1)  # Remove unnecessary trailing dimensions safely
        if sex.ndim == 0:  # Prevent loss of batch dimension during processing
            sex = sex.unsqueeze(0)  # Restore batch dimension for proper tensor operations
            
        # STEP 3: Generate gender embedding for demographic-aware prediction
        # Gender embedding allows model to learn sex-specific bone development patterns
        sex_emb = self.sex_embedding(sex)  # [batch_size, embedding_dim]
        
        # STEP 4: Additional safety check for tensor dimension consistency
        # Ensures batch dimension is preserved throughout the computation
        if sex_emb.ndim == 1:
            sex_emb = sex_emb.unsqueeze(0)  # Add batch dimension if missing
        
        # STEP 5: Feature fusion - combine visual and demographic information
        # This creates a rich representation incorporating both image content and patient demographics
        combined = torch.cat([img_features, sex_emb], dim=1)  # [batch_size, 512 + embedding_dim]
        
        # STEP 6: Multi-task prediction heads
        # Primary task: Age regression - continuous bone age prediction in years
        age_pred = self.regression_head(combined)  # [batch_size, 1]
        
        # Secondary task: Stage classification - developmental category prediction
        stage_logits = self.classification_head(combined)  # [batch_size, 3] for Child/Adolescent/Adult
        
        # Return both predictions for multi-task learning and evaluation
        return age_pred, stage_logits

def generate_gradcam_hook(model, image_path, sex=0):
    """
    Generate Grad-CAM using gradient-based approach with proper hooks
    """
    model.eval()
    
    # Load and preprocess image
    img = ImagePreprocessor.dl_preprocess(image_path, return_tensor=True)
    img_tensor = torch.FloatTensor(img).unsqueeze(0)
    img_tensor.requires_grad_(True)
    sex_tensor = torch.LongTensor([sex])
    
    # Get the last conv layer for gradients
    target_layer = None
    for name, module in model.backbone.named_modules():
        if isinstance(module, nn.Conv2d):
            target_layer = module
    
    if target_layer is None:
        print("No conv layer found!")
        return None, 0, 0
    
    # Hook to capture gradients and activations
    gradients = {}
    activations = {}
    
    def backward_hook(name):
        def hook(module, grad_input, grad_output):
            gradients[name] = grad_output[0]
        return hook
    
    def forward_hook(name):
        def hook(module, input, output):
            activations[name] = output
        return hook
    
    # Register hooks
    handle_f = target_layer.register_forward_hook(forward_hook('target'))
    handle_b = target_layer.register_backward_hook(backward_hook('target'))
    
    try:
        # Forward pass
        age_pred, stage_logits = model(img_tensor, sex_tensor)
        
        # Backward pass on age prediction (what we're most interested in)
        model.zero_grad()
        age_pred.backward(retain_graph=True)
        
        # Generate Grad-CAM
        if 'target' in gradients and 'target' in activations:
            grads = gradients['target']  # [1, C, H, W]
            acts = activations['target']  # [1, C, H, W]
            
            # Global average pooling of gradients to get weights
            weights = torch.mean(grads, dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
            
            # Weighted combination of activation maps
            cam = torch.sum(weights * acts, dim=1, keepdim=True)  # [1, 1, H, W]
            
            # Apply ReLU to keep only positive contributions
            cam = F.relu(cam)
            
            # Normalize
            cam = cam.squeeze().detach().cpu().numpy()  # [H, W]
            if cam.max() > cam.min():
                cam = (cam - cam.min()) / (cam.max() - cam.min())
            
            return cam, age_pred.item(), torch.argmax(stage_logits).item()
        else:
            print("No gradients captured!")
            return None, age_pred.item(), torch.argmax(stage_logits).item()
            
    finally:
        # Remove hooks
        handle_f.remove()
        handle_b.remove()

def create_gradcam_visualizations():
    """Create Grad-CAM visualizations for sample images"""
    
    print("🔥 Generating Fixed Grad-CAM Visualizations...")
    
    # Load model
    model_path = '/Users/rohit/Documents/PRML/Project/outputs/models/model_freeze.pth'
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        return
    
    print(f"📥 Loading model from {model_path}")
    
    # Create fixed model
    model = FixedBoneAgeModel(backbone='resnet34', pretrained=False)
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("✅ Fixed model loaded successfully")
    
    # Load test data to get sample IDs
    test_df = pd.read_csv('/Users/rohit/Documents/PRML/Project/outputs/test.csv')
    sample_ids = test_df['id'].head(5).tolist()
    
    # Create output directory
    output_dir = '/Users/rohit/Documents/PRML/Project/outputs/visualizations/gradcam'
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"🎯 Processing {len(sample_ids)} sample images...")
    
    success_count = 0
    for i, img_id in enumerate(sample_ids):
        try:
            # Image path
            img_path = f'/Users/rohit/Documents/PRML/Project/boneage-training-dataset/{img_id}.png'
            
            if not os.path.exists(img_path):
                print(f"⚠️  Skipping {img_id}: Image not found")
                continue
            
            print(f"🔄 Processing image {i+1}: {img_id}")
            
            # Load original image for display
            original_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if original_img is None:
                print(f"⚠️  Could not load image: {img_id}")
                continue
            
            # Generate Grad-CAM
            gradcam, predicted_age, predicted_stage = generate_gradcam_hook(model, img_path)
            
            # Create visualization
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # 1. Original image
            axes[0].imshow(original_img, cmap='gray')
            axes[0].set_title(f'Original X-ray\nID: {img_id}')
            axes[0].axis('off')
            
            if gradcam is not None:
                # 2. Grad-CAM heatmap
                axes[1].imshow(gradcam, cmap='jet')
                axes[1].set_title('Grad-CAM Heatmap\n(Model Attention)')
                axes[1].axis('off')
                
                # 3. Overlay
                # Resize Grad-CAM to match original image size
                gradcam_resized = cv2.resize(gradcam, 
                                           (original_img.shape[1], original_img.shape[0]))
                
                axes[2].imshow(original_img, cmap='gray', alpha=0.7)
                im = axes[2].imshow(gradcam_resized, cmap='jet', alpha=0.4)
                axes[2].set_title(f'Overlay\nAge: {predicted_age:.1f} years\nStage: {predicted_stage}')
                axes[2].axis('off')
                
                # Add colorbar for heatmap
                plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
                
            else:
                axes[1].text(0.5, 0.5, 'No Grad-CAM\ngenerated', 
                           ha='center', va='center', transform=axes[1].transAxes)
                axes[1].axis('off')
                axes[2].imshow(original_img, cmap='gray')
                axes[2].set_title(f'Original\nAge: {predicted_age:.1f} years')
                axes[2].axis('off')
            
            # Main title
            stage_names = ['Child', 'Adolescent', 'Adult']
            stage_name = stage_names[predicted_stage] if predicted_stage < 3 else 'Unknown'
            plt.suptitle(f'Grad-CAM Analysis - Sample {i+1}\n' + 
                        f'Predicted: {predicted_age:.1f} years ({stage_name})', 
                        fontsize=14, y=1.02)
            
            # Save
            save_path = os.path.join(output_dir, f'gradcam_sample_{i+1}_{img_id}.png')
            plt.tight_layout()
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"✅ Generated: gradcam_sample_{i+1}_{img_id}.png")
            success_count += 1
            
        except Exception as e:
            print(f"❌ Error processing {img_id}: {e}")
            continue
    
    print(f"\n🎉 Successfully generated {success_count}/{len(sample_ids)} Grad-CAM visualizations!")
    print(f"📂 Saved to: {output_dir}")
    
    # List generated files
    if success_count > 0:
        files = [f for f in os.listdir(output_dir) if f.endswith('.png')]
        print(f"📄 Generated files: {', '.join(files)}")

if __name__ == "__main__":
    create_gradcam_visualizations()