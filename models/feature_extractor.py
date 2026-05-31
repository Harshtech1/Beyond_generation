import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights

class LowLevelFeatureExtractor(nn.Module):
    def __init__(self, num_classes=6):
        super(LowLevelFeatureExtractor, self).__init__()
        
        # 1. Load the pre-trained Vision Transformer backbone
        print("🧠 Loading ViT-Base-16 Backbone...")
        self.backbone = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        
        # We only want the feature extraction part, so we isolate the hidden dimension size (768)
        hidden_dim = self.backbone.heads.head.in_features
        
        # Remove the standard ImageNet classification head to use it strictly as a feature extractor
        self.backbone.heads = nn.Identity()
        
        # 2. Multi-Task Head A: Categorical Noise Step Classification
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        # 3. Multi-Task Head B: L1 Pixel Gap Regression
        self.regression_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        # Extract the deep 768-dimensional feature vector
        features = self.backbone(x)
        
        # Pass features through both task heads simultaneously
        class_logits = self.classification_head(features)
        regression_output = self.regression_head(features)
        
        # Return the raw features (for the GMM) AND the task outputs (for training loss)
        return features, class_logits, regression_output