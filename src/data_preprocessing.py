import os
import shutil
from pathlib import Path
import yaml
from sklearn.model_selection import train_test_split
from PIL import Image
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2


class InvoiceDataPreprocessor:
    def __init__(self, config_path='config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.raw_path = Path(self.config['data']['raw_data_path'])
        self.processed_path = Path(self.config['data']['processed_data_path'])
    
    def prepare_dataset(self):
        """Organize and split dataset"""
        print("Preparing dataset...")
        
        # Collect all image paths
        invoice_images = []
        other_images = []
        
        for ext in ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']:
            invoice_images.extend((self.raw_path / 'invoices').glob(ext))
            other_images.extend((self.raw_path / 'other').glob(ext))
        
        print(f"Found {len(invoice_images)} invoice images")
        print(f"Found {len(other_images)} other images")
        
        if len(invoice_images) == 0 or len(other_images) == 0:
            raise ValueError("Need images in both data/raw/invoices/ and data/raw/other/")
        
        # Create labels
        invoice_data = [(str(img), 1) for img in invoice_images]
        other_data = [(str(img), 0) for img in other_images]
        
        all_data = invoice_data + other_data
        paths, labels = zip(*all_data)
        
        # Split dataset
        train_paths, temp_paths, train_labels, temp_labels = train_test_split(
            paths, labels, 
            test_size=(1 - self.config['data']['train_split']),
            stratify=labels,
            random_state=42
        )
        
        val_ratio = self.config['data']['val_split'] / (1 - self.config['data']['train_split'])
        val_paths, test_paths, val_labels, test_labels = train_test_split(
            temp_paths, temp_labels,
            test_size=(1 - val_ratio),
            stratify=temp_labels,
            random_state=42
        )
        
        # Create directories
        for split in ['train', 'val', 'test']:
            for cls in ['invoices', 'other']:
                (self.processed_path / split / cls).mkdir(parents=True, exist_ok=True)
        
        # Copy files
        self._copy_files(train_paths, train_labels, 'train')
        self._copy_files(val_paths, val_labels, 'val')
        self._copy_files(test_paths, test_labels, 'test')
        
        print("Dataset preparation complete!")
        print(f"Train: {len(train_paths)} | Val: {len(val_paths)} | Test: {len(test_paths)}")
        
    def _copy_files(self, paths, labels, split):
        """Copy files to appropriate directories"""
        for path, label in tqdm(zip(paths, labels), desc=f"Copying {split} files", total=len(paths)):
            cls_name = 'invoices' if label == 1 else 'other'
            src = Path(path)
            dst = self.processed_path / split / cls_name / src.name
            shutil.copy2(src, dst)


class HighResDocumentDataset(Dataset):
    """Dataset that preserves document resolution and aspect ratio"""
    
    def __init__(self, root_dir, config, is_training=True):
        self.root_dir = Path(root_dir)
        self.config = config
        self.is_training = is_training
        self.target_size = config['data']['image_size']
        
        # Collect all images
        self.samples = []
        for class_idx, class_name in enumerate(['other', 'invoices']):
            class_dir = self.root_dir / class_name
            if class_dir.exists():
                for img_path in class_dir.glob('*'):
                    if img_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                        self.samples.append((str(img_path), class_idx))
        
        print(f"Found {len(self.samples)} images in {root_dir}")
        
        # Setup transforms
        if is_training:
            aug_config = config['augmentation']
            self.transform = A.Compose([
                A.Rotate(limit=aug_config['rotation_limit'], p=0.3, border_mode=cv2.BORDER_CONSTANT, value=255),
                A.RandomBrightnessContrast(
                    brightness_limit=aug_config['brightness_limit'],
                    contrast_limit=aug_config['contrast_limit'],
                    p=0.4
                ),
                A.OneOf([
                    A.GaussianBlur(blur_limit=aug_config['blur_limit'], p=1.0),
                    A.GaussNoise(var_limit=(5.0, 15.0), p=1.0),
                ], p=0.3),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
        else:
            self.transform = A.Compose([
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image at original resolution
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Could not load image: {img_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize while preserving aspect ratio
        h, w = image.shape[:2]
        
        # Scale to target size (longest edge)
        if h > w:
            new_h = self.target_size
            new_w = int(w * (self.target_size / h))
        else:
            new_w = self.target_size
            new_h = int(h * (self.target_size / w))
        
        # Ensure dimensions are divisible by 32 (for efficient patch extraction)
        new_h = max(32, (new_h // 32) * 32)
        new_w = max(32, (new_w // 32) * 32)
        
        # Resize with high-quality interpolation
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        
        # Pad to square (fill with white for documents)
        max_dim = max(new_h, new_w)
        padded = np.ones((max_dim, max_dim, 3), dtype=np.uint8) * 255
        padded[:new_h, :new_w] = image
        image = padded
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        return image, label


def create_dataloaders(config):
    """Create dataloaders for high-resolution documents"""
    processed_path = Path(config['data']['processed_data_path'])
    
    # Create datasets
    train_dataset = HighResDocumentDataset(
        processed_path / 'train',
        config,
        is_training=True
    )
    
    val_dataset = HighResDocumentDataset(
        processed_path / 'val',
        config,
        is_training=False
    )
    
    test_dataset = HighResDocumentDataset(
        processed_path / 'test',
        config,
        is_training=False
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=True,
        num_workers=config['data']['num_workers'],
        pin_memory=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers'],
        pin_memory=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers'],
        pin_memory=False
    )
    
    return train_loader, val_loader, test_loader, train_dataset


if __name__ == "__main__":
    preprocessor = InvoiceDataPreprocessor()
    preprocessor.prepare_dataset()