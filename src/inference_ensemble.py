import yaml
import torch
import numpy as np
from pathlib import Path
from typing import Union, List
import time

from model import create_model
from inference import InvoiceInference


class EnsembleInference:
    def __init__(self, config_path='config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device(self.config['hardware']['device'])
        self.threshold = self.config['inference']['precision_threshold']
        self.num_models = self.config['model']['num_ensemble_models']
        
        # Load all ensemble models
        self.models = []
        checkpoint_base = Path(self.config['paths']['checkpoint_dir'])
        
        for model_idx in range(self.num_models):
            model = create_model(self.config).to(self.device)
            checkpoint_path = checkpoint_base / f'model_{model_idx}' / 'best_model.pth'
            
            if checkpoint_path.exists():
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                model.load_state_dict(checkpoint['model_state_dict'])
                model.eval()
                self.models.append(model)
                print(f"✓ Loaded model {model_idx + 1} (precision: {checkpoint['precision']:.4f})")
            else:
                print(f"⚠ Warning: Model {model_idx + 1} checkpoint not found")
        
        if not self.models:
            raise ValueError("No models loaded for ensemble!")
        
        # Use single model's inference for preprocessing
        self.base_inference = InvoiceInference(config_path)
    
    @torch.no_grad()
    def predict_single(self, image_path: Union[str, Path], aggregation='mean') -> dict:
        """
        Predict using ensemble of models
        
        Args:
            image_path: Path to image
            aggregation: 'mean' or 'voting'
        """
        start_time = time.time()
        
        # Preprocess
        image_tensor = self.base_inference.preprocess_image(image_path).to(self.device)
        
        # Get predictions from all models
        all_probs = []
        for model in self.models:
            outputs = model(image_tensor)
            probs = torch.softmax(outputs, dim=1)
            all_probs.append(probs[0, 1].item())
        
        # Aggregate predictions
        if aggregation == 'mean':
            invoice_prob = np.mean(all_probs)
        elif aggregation == 'voting':
            votes = [1 if p >= self.threshold else 0 for p in all_probs]
            invoice_prob = np.mean(votes)
        else:
            raise ValueError(f"Unknown aggregation method: {aggregation}")
        
        # Classification
        if invoice_prob >= self.threshold:
            prediction = "invoice"
            confidence = "high"
        elif invoice_prob >= self.config['inference']['confidence_threshold_uncertain']:
            prediction = "uncertain"
            confidence = "medium"
        else:
            prediction = "other"
            confidence = "high"
        
        inference_time = time.time() - start_time
        
        return {
            'image_path': str(image_path),
            'prediction': prediction,
            'confidence': confidence,
            'invoice_probability': invoice_prob,
            'other_probability': 1 - invoice_prob,
            'individual_probs': all_probs,
            'std_dev': np.std(all_probs),
            'inference_time_ms': inference_time * 1000,
            'num_models': len(self.models)
        }
    
    def predict_batch(self, image_paths: List[Union[str, Path]], aggregation='mean') -> List[dict]:
        """Predict on batch of images using ensemble"""
        results = []
        for path in image_paths:
            result = self.predict_single(path, aggregation)
            results.append(result)
        return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Ensemble Invoice Classification')
    parser.add_argument('--image', type=str, help='Path to single image')
    parser.add_argument('--directory', type=str, help='Path to directory')
    parser.add_argument('--aggregation', type=str, default='mean', 
                       choices=['mean', 'voting'], help='Aggregation method')
    
    args = parser.parse_args()
    
    ensemble = EnsembleInference()
    
    if args.image:
        result = ensemble.predict_single(args.image, args.aggregation)
        print(f"\nEnsemble Result:")
        print(f"  Prediction: {result['prediction']}")
        print(f"  Confidence: {result['confidence']}")
        print(f"  Invoice Probability: {result['invoice_probability']:.4f}")
        print(f"  Std Dev: {result['std_dev']:.4f}")
        print(f"  Individual Probs: {[f'{p:.4f}' for p in result['individual_probs']]}")
        print(f"  Inference Time: {result['inference_time_ms']:.2f}ms")
    
    elif args.directory:
        results = ensemble.predict_batch(
            list(Path(args.directory).glob('*.png')),
            args.aggregation
        )
        
        # Summary
        invoices = sum(1 for r in results if r['prediction'] == 'invoice')
        print(f"\nEnsemble Results Summary:")
        print(f"  Total: {len(results)}")
        print(f"  Invoices: {invoices}")
        print(f"  Avg std dev: {np.mean([r['std_dev'] for r in results]):.4f}")