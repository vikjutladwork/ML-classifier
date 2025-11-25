import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import yaml


class DocumentPatchClassifier(nn.Module):
    """
    High-resolution document classifier using patch-based processing
    
    Architecture:
    1. Split document into overlapping patches (384x384)
    2. Extract features from each patch using CNN backbone
    3. Aggregate patch features using attention mechanism
    4. Final classification head
    """
    
    def __init__(self, config):
        super().__init__()
        
        self.config = config
        self.patch_size = config['data']['patch_size']
        self.stride = config['data']['patch_stride']
        
        # Backbone for processing each patch
        backbone_name = config['model']['backbone']
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=config['model']['pretrained'],
            num_classes=0  # Remove classification head
        )
        
        feature_dim = self.backbone.num_features
        print(f"Backbone: {backbone_name} | Feature dim: {feature_dim}")
        
        # Patch position encoding (learnable)
        self.max_patches = 100  # Maximum expected patches
        self.position_encoding = nn.Parameter(
            torch.randn(1, self.max_patches, feature_dim) * 0.02
        )
        
        # Multi-head attention for patch aggregation
        self.patch_attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # Additional attention pooling
        self.attention_pool = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 1)
        )
        
        # Classification head
        dropout = config['model']['dropout']
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout * 0.7),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, config['model']['num_classes'])
        )
    
    def extract_patches(self, image):
        """
        Extract overlapping patches from document image
        
        Args:
            image: [B, C, H, W]
        
        Returns:
            patches: [B, N, C, patch_size, patch_size]
            num_patches: [B] - number of patches per image
        """
        B, C, H, W = image.shape
        patches_list = []
        num_patches_list = []
        
        for b in range(B):
            img = image[b]  # [C, H, W]
            patches = []
            
            # Calculate grid
            h_steps = max(1, (H - self.patch_size) // self.stride + 1)
            w_steps = max(1, (W - self.patch_size) // self.stride + 1)
            
            for i in range(h_steps):
                for j in range(w_steps):
                    h_start = min(i * self.stride, H - self.patch_size)
                    w_start = min(j * self.stride, W - self.patch_size)
                    
                    patch = img[:, h_start:h_start + self.patch_size,
                                  w_start:w_start + self.patch_size]
                    
                    patches.append(patch)
            
            patches = torch.stack(patches, dim=0)  # [N, C, H, W]
            patches_list.append(patches)
            num_patches_list.append(len(patches))
        
        # Pad to same number of patches
        max_patches = max(num_patches_list)
        padded_patches = []
        
        for patches in patches_list:
            if len(patches) < max_patches:
                # Pad with zeros
                padding = torch.zeros(
                    max_patches - len(patches), C, self.patch_size, self.patch_size,
                    device=image.device
                )
                patches = torch.cat([patches, padding], dim=0)
            padded_patches.append(patches)
        
        padded_patches = torch.stack(padded_patches, dim=0)  # [B, N, C, H, W]
        num_patches = torch.tensor(num_patches_list, device=image.device)
        
        return padded_patches, num_patches
    
    def forward(self, image):
        """
        Forward pass
        
        Args:
            image: [B, C, H, W] - Variable size document image
        
        Returns:
            logits: [B, num_classes]
        """
        B, C, H, W = image.shape
        
        # Extract patches
        patches, num_patches = self.extract_patches(image)  # [B, N, C, Ph, Pw]
        B, N, C, Ph, Pw = patches.shape
        
        # Reshape for batch processing
        patches = patches.view(B * N, C, Ph, Pw)
        
        # Extract features for all patches
        patch_features = self.backbone(patches)  # [B*N, feature_dim]
        feature_dim = patch_features.shape[1]
        patch_features = patch_features.view(B, N, feature_dim)
        
        # Add positional encoding
        if N <= self.max_patches:
            patch_features = patch_features + self.position_encoding[:, :N, :]
        
        # Create attention mask (mask out padded patches)
        attention_mask = torch.arange(N, device=image.device).unsqueeze(0) >= num_patches.unsqueeze(1)
        
        # Multi-head self-attention
        attended_features, _ = self.patch_attention(
            patch_features, patch_features, patch_features,
            key_padding_mask=attention_mask
        )  # [B, N, feature_dim]
        
        # Attention pooling (weighted average)
        attention_scores = self.attention_pool(attended_features)  # [B, N, 1]
        attention_scores = attention_scores.masked_fill(attention_mask.unsqueeze(-1), float('-inf'))
        attention_weights = F.softmax(attention_scores, dim=1)
        
        # Aggregate features
        aggregated = torch.sum(attended_features * attention_weights, dim=1)  # [B, feature_dim]
        
        # Classification
        logits = self.classifier(aggregated)
        
        return logits


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def create_model(config):
    """Factory function to create model"""
    if config['model']['architecture'] == 'document_patch':
        return DocumentPatchClassifier(config)
    else:
        raise ValueError(f"Unknown architecture: {config['model']['architecture']}")


def create_loss_function(config):
    """Create loss function based on config"""
    loss_type = config['loss']['type']
    
    if loss_type == 'focal':
        return FocalLoss(
            alpha=config['loss']['focal_alpha'],
            gamma=config['loss']['focal_gamma']
        )
    elif loss_type == 'weighted_ce':
        weights = torch.FloatTensor(config['loss']['class_weights'])
        return nn.CrossEntropyLoss(weight=weights)
    else:
        return nn.CrossEntropyLoss()


if __name__ == "__main__":
    # Test model
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    model = create_model(config)
    
    # Test with variable size images
    x1 = torch.randn(1, 3, 1024, 1024)
    x2 = torch.randn(1, 3, 1024, 768)
    
    out1 = model(x1)
    out2 = model(x2)
    
    print(f"Output1 shape: {out1.shape}")
    print(f"Output2 shape: {out2.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")