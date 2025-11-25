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
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2


class InvoiceDataPreprocessor:
    def __init__(self, config_path='config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.raw_path = Path(self.config['data']['raw_data_path'])
        self.processed_path = Path(self.config['data']['processed_data_path'])
        self.image_size = self.config['data']['image_size']
        
    def prepare_dataset(self):
        """Organize and split dataset"""
        print("Preparing dataset...")
        
        # Collect all image paths
        invoice_images = list((self.raw_path / 'invoices').glob('*.png'))
        invoice_images += list((self.raw_path / 'invoices').glob('*.jpg'))
        other_images = list((self.raw_path / 'other').glob('*.png'))
        other_images += list((self.raw_path / 'other').glob('*.jpg'))
        
        print(f"Found {len(invoice_images)} invoice images")
        print(f"Found {len(other_images)} other images")
        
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
        
    def _copy_files(self, paths, labels, split):
        """Copy files to appropriate directories"""
        for path, label in tqdm(zip(paths, labels), desc=f"Copying {split} files"):
            cls_name = 'invoices' if label == 1 else 'other'
            src = Path(path)
            dst = self.processed_path / split / cls_name / src.name
            shutil.copy2(src, dst)


class InvoiceDataset(Dataset):
    def __init__(self, root_dir, transform=None, is_training=True):
        """
        Args:
            root_dir: Path to train/val/test directory
            transform: Albumentations transform
            is_training: Boolean for training mode
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.is_training = is_training
        
        # Collect all images
        self.samples = []
        for class_idx, class_name in enumerate(['other', 'invoices']):
            class_dir = self.root_dir / class_name
            if class_dir.exists():
                for img_path in class_dir.glob('*'):
                    if img_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                        self.samples.append((str(img_path), class_idx))
        
        print(f"Found {len(self.samples)} images in {root_dir}")
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        return image, label


def get_transforms(config, is_training=True):
    """Create augmentation pipeline"""
    image_size = config['data']['image_size']
    
    if is_training:
        aug_config = config['augmentation']
        transform = A.Compose([
            A.Resize(image_size, image_size),
            A.Rotate(limit=aug_config['rotation_limit'], p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=aug_config['brightness_limit'],
                contrast_limit=aug_config['contrast_limit'],
                p=0.5
            ),
            A.GaussianBlur(blur_limit=aug_config['blur_limit'], p=0.3),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    else:
        transform = A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
    return transform


def create_dataloaders(config):
    """Create train, val, test dataloaders"""
    processed_path = Path(config['data']['processed_data_path'])
    
    # Create datasets
    train_dataset = InvoiceDataset(
        processed_path / 'train',
        transform=get_transforms(config, is_training=True),
        is_training=True
    )
    
    val_dataset = InvoiceDataset(
        processed_path / 'val',
        transform=get_transforms(config, is_training=False),
        is_training=False
    )
    
    test_dataset = InvoiceDataset(
        processed_path / 'test',
        transform=get_transforms(config, is_training=False),
        is_training=False
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=True,
        num_workers=config['data']['num_workers'],
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers'],
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers'],
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, train_dataset


if __name__ == "__main__":
    # Prepare dataset
    preprocessor = InvoiceDataPreprocessor()
    preprocessor.prepare_dataset()