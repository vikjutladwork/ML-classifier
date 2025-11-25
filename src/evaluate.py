import yaml
import torch
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    precision_recall_curve, roc_curve, auc,
    classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from model import create_model
from data_preprocessing import create_dataloaders
from utils import load_checkpoint


class Evaluator:
    def __init__(self, config_path='config.yaml', checkpoint_path=None):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device(self.config['hardware']['device'])
        self.model = create_model(self.config).to(self.device)
        
        if checkpoint_path is None:
            checkpoint_path = Path(self.config['paths']['checkpoint_dir']) / 'best_model.pth'
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"Loaded model with precision: {checkpoint['precision']:.4f}")
    
    @torch.no_grad()
    def predict(self, dataloader):
        """Get predictions and probabilities"""
        all_preds = []
        all_labels = []
        all_probs = []
        
        for images, labels in tqdm(dataloader, desc="Predicting"):
            images = images.to(self.device)
            outputs = self.model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
        
        return np.array(all_labels), np.array(all_preds), np.array(all_probs)
    
    def find_optimal_threshold(self, labels, probs, target_precision=0.95):
        """Find threshold that achieves target precision"""
        thresholds = np.linspace(0.5, 0.99, 100)
        best_threshold = 0.5
        best_f1 = 0.0
        results = []
        
        for threshold in thresholds:
            preds = (probs >= threshold).astype(int)
            
            # Calculate metrics
            tp = np.sum((preds == 1) & (labels == 1))
            fp = np.sum((preds == 1) & (labels == 0))
            fn = np.sum((preds == 0) & (labels == 1))
            tn = np.sum((preds == 0) & (labels == 0))
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            results.append({
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'tp': tp,
                'fp': fp,
                'fn': fn,
                'tn': tn
            })
            
            # Find best threshold for target precision
            if precision >= target_precision and f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        return best_threshold, results
    
    def plot_threshold_analysis(self, results, save_path='results/threshold_analysis.png'):
        """Plot precision-recall vs threshold"""
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        thresholds = [r['threshold'] for r in results]
        precisions = [r['precision'] for r in results]
        recalls = [r['recall'] for r in results]
        f1s = [r['f1'] for r in results]
        
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.plot(thresholds, precisions, label='Precision', linewidth=2)
        plt.plot(thresholds, recalls, label='Recall', linewidth=2)
        plt.plot(thresholds, f1s, label='F1-Score', linewidth=2)
        plt.xlabel('Threshold', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.title('Metrics vs Threshold', fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot(recalls, precisions, linewidth=2)
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curve', fontsize=14)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved threshold analysis to {save_path}")
    
    def plot_confusion_matrix(self, labels, preds, save_path='results/confusion_matrix.png'):
        """Plot confusion matrix"""
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        cm = confusion_matrix(labels, preds)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Other', 'Invoice'],
                    yticklabels=['Other', 'Invoice'])
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.title('Confusion Matrix', fontsize=14)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved confusion matrix to {save_path}")
    
    def plot_roc_curve(self, labels, probs, save_path='results/roc_curve.png'):
        """Plot ROC curve"""
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        fpr, tpr, _ = roc_curve(labels, probs)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, linewidth=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve', fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved ROC curve to {save_path}")
    
    def evaluate(self):
        """Full evaluation pipeline"""
        print("Creating dataloaders...")
        _, val_loader, test_loader, _ = create_dataloaders(self.config)
        
        print("\nEvaluating on validation set...")
        val_labels, val_preds, val_probs = self.predict(val_loader)
        
        print("\nFinding optimal threshold...")
        target_precision = 0.95  # Adjust as needed
        optimal_threshold, threshold_results = self.find_optimal_threshold(
            val_labels, val_probs, target_precision
        )
        
        print(f"\nOptimal threshold: {optimal_threshold:.3f}")
        
        # Get results at optimal threshold
        optimal_result = [r for r in threshold_results if r['threshold'] == optimal_threshold][0]
        print(f"At threshold {optimal_threshold:.3f}:")
        print(f"  Precision: {optimal_result['precision']:.4f}")
        print(f"  Recall: {optimal_result['recall']:.4f}")
        print(f"  F1-Score: {optimal_result['f1']:.4f}")
        
        # Evaluate on test set
        print("\nEvaluating on test set...")
        test_labels, _, test_probs = self.predict(test_loader)
        test_preds = (test_probs >= optimal_threshold).astype(int)
        
        print("\nTest Set Results:")
        print(classification_report(test_labels, test_preds, 
                                   target_names=['Other', 'Invoice']))
        
        # Generate plots
        print("\nGenerating plots...")
        self.plot_threshold_analysis(threshold_results)
        self.plot_confusion_matrix(test_labels, test_preds)
        self.plot_roc_curve(test_labels, test_probs)
        
        # Save optimal threshold to config
        print(f"\nRecommended threshold for inference: {optimal_threshold:.3f}")
        print("Update this in config.yaml under inference.precision_threshold")
        
        return optimal_threshold, threshold_results


if __name__ == "__main__":
    evaluator = Evaluator()
    optimal_threshold, results = evaluator.evaluate()