import os
import yaml
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from model import create_model, create_loss_function
from data_preprocessing import create_dataloaders
from utils import save_checkpoint, load_checkpoint, EarlyStopping


class Trainer:
    def __init__(self, config_path='config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device(self.config['hardware']['device'])
        self.use_amp = self.config['training']['mixed_precision']
        
        # Create directories
        Path(self.config['paths']['checkpoint_dir']).mkdir(parents=True, exist_ok=True)
        Path(self.config['paths']['tensorboard_dir']).mkdir(parents=True, exist_ok=True)
        
        # Setup model
        self.model = create_model(self.config).to(self.device)
        
        # Setup loss
        self.criterion = create_loss_function(self.config).to(self.device)
        
        # Setup optimizer with discriminative learning rates
        backbone_params = []
        head_params = []
        
        for name, param in self.model.named_parameters():
            if 'backbone' in name:
                backbone_params.append(param)
            else:
                head_params.append(param)
        
        self.optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': self.config['training']['learning_rate']},
            {'params': head_params, 'lr': self.config['training']['head_learning_rate']}
        ], weight_decay=self.config['training']['weight_decay'])
        
        # Setup scheduler
        self.scheduler = None  # Will be set after dataloader creation
        
        # Mixed precision scaler
        self.scaler = GradScaler() if self.use_amp else None
        
        # Metrics tracking
        self.best_precision = 0.0
        self.early_stopping = EarlyStopping(
            patience=self.config['training']['early_stopping_patience'],
            mode='max'
        )
        
        # Tensorboard
        self.writer = SummaryWriter(self.config['paths']['tensorboard_dir'])
        
    def setup_scheduler(self, train_loader):
        """Setup learning rate scheduler"""
        total_steps = len(train_loader) * self.config['training']['epochs']
        warmup_steps = len(train_loader) * self.config['training']['warmup_epochs']
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps - warmup_steps,
            eta_min=self.config['optimization']['min_lr']
        )
        
        self.warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=0.1,
            total_iters=warmup_steps
        )
        
        self.current_step = 0
        self.warmup_steps = warmup_steps
    
    # def train_epoch(self, train_loader, epoch):
    #     """Train for one epoch"""
    #     self.model.train()
    #     running_loss = 0.0
    #     all_preds = []
    #     all_labels = []
        
    #     pbar = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]")
        
    #     for batch_idx, (images, labels) in enumerate(pbar):
    #         images = images.to(self.device)
    #         labels = labels.to(self.device)
            
    #         # Forward pass with mixed precision
    #         if self.use_amp:
    #             with autocast():
    #                 outputs = self.model(images)
    #                 loss = self.criterion(outputs, labels)
                
    #             # Backward pass
    #             self.optimizer.zero_grad()
    #             self.scaler.scale(loss).backward()
                
    #             # Gradient clipping
    #             self.scaler.unscale_(self.optimizer)
    #             torch.nn.utils.clip_grad_norm_(
    #                 self.model.parameters(),
    #                 self.config['training']['gradient_clip']
    #             )
                
    #             self.scaler.step(self.optimizer)
    #             self.scaler.update()
    #         else:
    #             outputs = self.model(images)
    #             loss = self.criterion(outputs, labels)
                
    #             self.optimizer.zero_grad()
    #             loss.backward()
    #             torch.nn.utils.clip_grad_norm_(
    #                 self.model.parameters(),
    #                 self.config['training']['gradient_clip']
    #             )
    #             self.optimizer.step()
            
    #         # Learning rate scheduling
    #         if self.current_step < self.warmup_steps:
    #             self.warmup_scheduler.step()
    #         else:
    #             self.scheduler.step()
            
    #         self.current_step += 1
            
    #         # Metrics
    #         running_loss += loss.item()
    #         preds = torch.argmax(outputs, dim=1)
    #         all_preds.extend(preds.cpu().numpy())
    #         all_labels.extend(labels.cpu().numpy())
            
    #         # Update progress bar
    #         pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
    #     # Epoch metrics
    #     epoch_loss = running_loss / len(train_loader)
    #     epoch_precision = precision_score(all_labels, all_preds, average='binary')
    #     epoch_recall = recall_score(all_labels, all_preds, average='binary')
    #     epoch_f1 = f1_score(all_labels, all_preds, average='binary')
        
    #     return epoch_loss, epoch_precision, epoch_recall, epoch_f1
    
    def train_epoch(self, train_loader, epoch):
    """Train for one epoch"""
    self.model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]")
    
    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(self.device)
        labels = labels.to(self.device)
        
        # Forward pass (no mixed precision for CPU)
        outputs = self.model(images)
        loss = self.criterion(outputs, labels)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.config['training']['gradient_clip']
        )
        
        self.optimizer.step()
        
        # Learning rate scheduling
        if self.current_step < self.warmup_steps:
            self.warmup_scheduler.step()
        else:
            self.scheduler.step()
        
        self.current_step += 1
        
        # Metrics
        running_loss += loss.item()
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # Update progress bar with current LR
        current_lr = self.optimizer.param_groups[0]['lr']
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'lr': f'{current_lr:.2e}'
        })
    
    # Epoch metrics
    epoch_loss = running_loss / len(train_loader)
    
    # Handle edge case where all predictions are same class
    try:
        epoch_precision = precision_score(all_labels, all_preds, average='binary', zero_division=0)
        epoch_recall = recall_score(all_labels, all_preds, average='binary', zero_division=0)
        epoch_f1 = f1_score(all_labels, all_preds, average='binary', zero_division=0)
    except ValueError:
        # If only one class in batch
        epoch_precision = 0.0
        epoch_recall = 0.0
        epoch_f1 = 0.0
    
    return epoch_loss, epoch_precision, epoch_recall, epoch_f1
    
    @torch.no_grad()
    def validate(self, val_loader, epoch):
        """Validate model"""
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []
        
        pbar = tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]")
        
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            running_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
        
        # Epoch metrics
        epoch_loss = running_loss / len(val_loader)
        epoch_precision = precision_score(all_labels, all_preds, average='binary')
        epoch_recall = recall_score(all_labels, all_preds, average='binary')
        epoch_f1 = f1_score(all_labels, all_preds, average='binary')
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)
        
        return epoch_loss, epoch_precision, epoch_recall, epoch_f1, cm, all_probs
    
    def train(self):
        """Main training loop"""
        print("Creating dataloaders...")
        train_loader, val_loader, test_loader, train_dataset = create_dataloaders(self.config)
        
        print("Setting up scheduler...")
        self.setup_scheduler(train_loader)
        
        print("Starting training...")
        
        for epoch in range(self.config['training']['epochs']):
            # Train
            train_loss, train_prec, train_rec, train_f1 = self.train_epoch(train_loader, epoch)
            
            # Validate
            val_loss, val_prec, val_rec, val_f1, cm, val_probs = self.validate(val_loader, epoch)
            
            # Logging
            print(f"\nEpoch {epoch+1}/{self.config['training']['epochs']}")
            print(f"Train Loss: {train_loss:.4f} | Precision: {train_prec:.4f} | Recall: {train_rec:.4f} | F1: {train_f1:.4f}")
            print(f"Val Loss: {val_loss:.4f} | Precision: {val_prec:.4f} | Recall: {val_rec:.4f} | F1: {val_f1:.4f}")
            print(f"Confusion Matrix:\n{cm}")
            
            # Tensorboard
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('Precision/train', train_prec, epoch)
            self.writer.add_scalar('Precision/val', val_prec, epoch)
            self.writer.add_scalar('Recall/train', train_rec, epoch)
            self.writer.add_scalar('Recall/val', val_rec, epoch)
            self.writer.add_scalar('F1/train', train_f1, epoch)
            self.writer.add_scalar('F1/val', val_f1, epoch)
            
            # Save best model
            if val_prec > self.best_precision:
                self.best_precision = val_prec
                save_checkpoint(
                    self.model,
                    self.optimizer,
                    epoch,
                    val_prec,
                    Path(self.config['paths']['checkpoint_dir']) / 'best_model.pth'
                )
                print(f"✓ Saved best model with precision: {val_prec:.4f}")
            
            # Early stopping
            self.early_stopping(val_prec)
            if self.early_stopping.early_stop:
                print("Early stopping triggered!")
                break
        
        self.writer.close()
        print(f"\nTraining complete! Best validation precision: {self.best_precision:.4f}")


if __name__ == "__main__":
    trainer = Trainer()
    trainer.train()