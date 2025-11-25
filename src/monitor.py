import json
import yaml
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime


class ProductionMonitor:
    def __init__(self, log_file='results/production_log.json'):
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        
        if not self.log_file.exists():
            self.log_file.write_text('[]')
    
    def log_prediction(self, result):
        """Log a prediction result"""
        # Add timestamp
        result['timestamp'] = datetime.now().isoformat()
        
        # Load existing logs
        with open(self.log_file, 'r') as f:
            logs = json.load(f)
        
        # Append new result
        logs.append(result)
        
        # Save
        with open(self.log_file, 'w') as f:
            json.dump(logs, f, indent=2)
    
    def generate_report(self, days=7):
        """Generate monitoring report"""
        with open(self.log_file, 'r') as f:
            logs = json.load(f)
        
        if not logs:
            print("No predictions logged yet")
            return
        
        # Statistics
        total = len(logs)
        invoices = sum(1 for log in logs if log['prediction'] == 'invoice')
        uncertain = sum(1 for log in logs if log['prediction'] == 'uncertain')
        others = sum(1 for log in logs if log['prediction'] == 'other')
        
        avg_invoice_prob = sum(log['invoice_probability'] for log in logs) / total
        avg_inference_time = sum(log['inference_time_ms'] for log in logs) / total
        
        print(f"\n{'='*60}")
        print(f"Production Monitoring Report")
        print(f"{'='*60}")
        print(f"Total Predictions: {total}")
        print(f"  Invoices: {invoices} ({invoices/total*100:.1f}%)")
        print(f"  Uncertain: {uncertain} ({uncertain/total*100:.1f}%)")
        print(f"  Other: {others} ({others/total*100:.1f}%)")
        print(f"\nAverage Invoice Probability: {avg_invoice_prob:.4f}")
        print(f"Average Inference Time: {avg_inference_time:.2f}ms")
        
        # Check for drift
        if avg_invoice_prob < 0.3 or avg_invoice_prob > 0.7:
            print(f"\n⚠ WARNING: Prediction distribution may indicate data drift!")
        
        if uncertain / total > 0.15:
            print(f"\n⚠ WARNING: High uncertainty rate ({uncertain/total*100:.1f}%)")
            print("   Consider retraining or adjusting threshold")
        
        # Plot distribution
        self._plot_probability_distribution(logs)
    
    def _plot_probability_distribution(self, logs):
        """Plot probability distribution"""
        probs = [log['invoice_probability'] for log in logs]
        
        plt.figure(figsize=(10, 6))
        plt.hist(probs, bins=50, alpha=0.7, edgecolor='black')
        plt.xlabel('Invoice Probability')
        plt.ylabel('Count')
        plt.title('Prediction Probability Distribution')
        plt.axvline(x=0.5, color='r', linestyle='--', label='Decision Boundary (0.5)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('results/probability_distribution.png', dpi=300)
        print(f"\n✓ Saved probability distribution plot")


if __name__ == "__main__":
    monitor = ProductionMonitor()
    monitor.generate_report()