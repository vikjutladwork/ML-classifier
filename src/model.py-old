import torch
import torch.nn as nn
import timm
from transformers import ViTModel, ViTConfig
import yaml


class InvoiceClassifier(nn.Module):
    def __init__(self, config):
        super(InvoiceClassifier, self).__init__()
        
        self.config = config
        model_name = config['model']['architecture']
        num_classes = config['model']['num_classes']
        dropout = config['model']['dropout']
        pretrained = config['model']['pretrained']
        
        # Load backbone
        if 'vit' in model_name.lower():
            self.backbone = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=0,  # Remove classification head
            )
            feature_dim = self.backbone.num_features
        elif 'efficientnet' in model_name.lower():
            self.backbone = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=0,
            )
            feature_dim = self.backbone.num_features
        elif 'convnext' in model_name.lower():
            self.backbone = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=0,
            )
            feature_dim = self.backbone.num_features
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout * 0.7),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits
    
    def get_features(self, x):
        """Extract features for analysis"""
        return self.backbone(x)


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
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
    model = InvoiceClassifier(config)
    return model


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
    x = torch.randn(2, 3, 384, 384)
    out = model(x)
    print(f"Output shape: {out.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")