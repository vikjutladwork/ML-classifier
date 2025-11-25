import yaml
import torch
import numpy as np
from pathlib import Path
from PIL import Image
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Union, List, Tuple
import time

from model import create_model
from utils import load_checkpoint


class InvoiceInference:
    def __init__(self, config_path='config.yaml', checkpoint_path=None):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device(self.config['hardware']['device'])
        self.threshold = self.config['inference']['precision_threshold']
        self.uncertain_threshold = self.config['inference']['confidence_threshold_uncertain']
        self.image_size = self.config['data']['image_size']
        
        # Load model
        self.model = create_model(self.config).to(self.device)
        
        if checkpoint_path is None:
            checkpoint_path = Path(self.config['paths']['checkpoint_dir']) / 'best_model.pth'
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"✓ Model loaded (Training precision: {checkpoint['precision']:.4f})")
        print(f"✓ Using threshold: {self.threshold:.3f}")
        
        # Setup transforms
        self.transform = A.Compose([
            A.Resize(self.image_size, self.image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
    # def preprocess_image(self, image_path: Union[str, Path]) -> torch.Tensor:
    #     """Load and preprocess a single image"""
    #     image = cv2.imread(str(image_path))
    #     image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
    #     transformed = self.transform(image=image)
    #     image_tensor = transformed['image'].unsqueeze(0)
        
    #     return image_tensor

    def preprocess_image(self, image_path: Union[str, Path]) -> torch.Tensor:
    """Load and preprocess a single image"""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Resize while preserving aspect ratio (same as training)
    h, w = image.shape[:2]
    target_size = self.image_size
    
    if h > w:
        new_h = target_size
        new_w = int(w * (target_size / h))
    else:
        new_w = target_size
        new_h = int(h * (target_size / w))
    
    # Ensure divisible by 32
    new_h = max(32, (new_h // 32) * 32)
    new_w = max(32, (new_w // 32) * 32)
    
    # Resize
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    
    # Pad to square (white background for documents)
    max_dim = max(new_h, new_w)
    padded = np.ones((max_dim, max_dim, 3), dtype=np.uint8) * 255
    padded[:new_h, :new_w] = image
    image = padded
    
    # Apply transforms
    transformed = self.transform(image=image)
    image_tensor = transformed['image'].unsqueeze(0)
    
    return image_tensor
    
    @torch.no_grad()
    def predict_single(self, image_path: Union[str, Path]) -> dict:
        """Predict on a single image"""
        start_time = time.time()
        
        # Preprocess
        image_tensor = self.preprocess_image(image_path).to(self.device)
        
        # Inference
        outputs = self.model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        invoice_prob = probs[0, 1].item()
        
        # Classification
        if invoice_prob >= self.threshold:
            prediction = "invoice"
            confidence = "high"
        elif invoice_prob >= self.uncertain_threshold:
            prediction = "uncertain"
            confidence = "medium"
        else:
            prediction = "other"
            confidence = "high"
        
        inference_time = time.time() - start_time
        
        result = {
            'image_path': str(image_path),
            'prediction': prediction,
            'confidence': confidence,
            'invoice_probability': invoice_prob,
            'other_probability': 1 - invoice_prob,
            'inference_time_ms': inference_time * 1000
        }
        
        return result
    
    @torch.no_grad()
    def predict_batch(self, image_paths: List[Union[str, Path]]) -> List[dict]:
        """Predict on a batch of images"""
        batch_size = self.config['data']['batch_size']
        results = []
        
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            
            # Preprocess batch
            batch_tensors = []
            for path in batch_paths:
                tensor = self.preprocess_image(path)
                batch_tensors.append(tensor)
            
            batch_tensor = torch.cat(batch_tensors, dim=0).to(self.device)
            
            # Inference
            start_time = time.time()
            outputs = self.model(batch_tensor)
            probs = torch.softmax(outputs, dim=1)
            inference_time = time.time() - start_time
            
            # Process results
            for j, path in enumerate(batch_paths):
                invoice_prob = probs[j, 1].item()
                
                if invoice_prob >= self.threshold:
                    prediction = "invoice"
                    confidence = "high"
                elif invoice_prob >= self.uncertain_threshold:
                    prediction = "uncertain"
                    confidence = "medium"
                else:
                    prediction = "other"
                    confidence = "high"
                
                results.append({
                    'image_path': str(path),
                    'prediction': prediction,
                    'confidence': confidence,
                    'invoice_probability': invoice_prob,
                    'other_probability': 1 - invoice_prob,
                    'inference_time_ms': (inference_time / len(batch_paths)) * 1000
                })
        
        return results
    
    def predict_directory(self, directory_path: Union[str, Path]) -> List[dict]:
        """Predict on all images in a directory"""
        directory = Path(directory_path)
        image_paths = []
        
        for ext in ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']:
            image_paths.extend(directory.glob(ext))
        
        if not image_paths:
            print(f"No images found in {directory}")
            return []
        
        print(f"Found {len(image_paths)} images")
        results = self.predict_batch(image_paths)
        
        # Summary
        invoices = sum(1 for r in results if r['prediction'] == 'invoice')
        uncertain = sum(1 for r in results if r['prediction'] == 'uncertain')
        others = sum(1 for r in results if r['prediction'] == 'other')
        
        print(f"\nResults Summary:")
        print(f"  Invoices: {invoices}")
        print(f"  Uncertain: {uncertain}")
        print(f"  Other: {others}")
        print(f"  Avg inference time: {np.mean([r['inference_time_ms'] for r in results]):.2f}ms")
        
        return results
    
    def export_to_onnx(self, output_path='models/invoice_classifier.onnx'):
        """Export model to ONNX format for faster inference"""
        dummy_input = torch.randn(1, 3, self.image_size, self.image_size).to(self.device)
        
        torch.onnx.export(
            self.model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )
        
        print(f"✓ Model exported to {output_path}")


class ONNXInference:
    """Faster inference using ONNX Runtime"""
    def __init__(self, onnx_path: str, config_path='config.yaml'):
        import onnxruntime as ort
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.threshold = self.config['inference']['precision_threshold']
        self.uncertain_threshold = self.config['inference']['confidence_threshold_uncertain']
        self.image_size = self.config['data']['image_size']
        
        # Load ONNX model
        self.session = ort.InferenceSession(onnx_path)
        
        # Setup transforms
        self.transform = A.Compose([
            A.Resize(self.image_size, self.image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
        
        print(f"✓ ONNX model loaded")
    
    def predict_single(self, image_path: Union[str, Path]) -> dict:
        """Predict using ONNX"""
        # Preprocess
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        transformed = self.transform(image=image)
        image_tensor = transformed['image'].unsqueeze(0).numpy()
        
        # Inference
        start_time = time.time()
        outputs = self.session.run(None, {'input': image_tensor})[0]
        
        # Softmax
        exp_outputs = np.exp(outputs - np.max(outputs, axis=1, keepdims=True))
        probs = exp_outputs / np.sum(exp_outputs, axis=1, keepdims=True)
        invoice_prob = probs[0, 1]
        
        inference_time = time.time() - start_time
        
        # Classification
        if invoice_prob >= self.threshold:
            prediction = "invoice"
            confidence = "high"
        elif invoice_prob >= self.uncertain_threshold:
            prediction = "uncertain"
            confidence = "medium"
        else:
            prediction = "other"
            confidence = "high"
        
        return {
            'image_path': str(image_path),
            'prediction': prediction,
            'confidence': confidence,
            'invoice_probability': float(invoice_prob),
            'other_probability': float(1 - invoice_prob),
            'inference_time_ms': inference_time * 1000
        }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Invoice Classification Inference')
    parser.add_argument('--image', type=str, help='Path to single image')
    parser.add_argument('--directory', type=str, help='Path to directory of images')
    parser.add_argument('--onnx', action='store_true', help='Use ONNX for inference')
    parser.add_argument('--export-onnx', action='store_true', help='Export model to ONNX')
    
    args = parser.parse_args()
    
    if args.export_onnx:
        inference = InvoiceInference()
        inference.export_to_onnx()
    elif args.onnx:
        inference = ONNXInference('models/invoice_classifier.onnx')
        if args.image:
            result = inference.predict_single(args.image)
            print(f"\nResult: {result}")
    else:
        inference = InvoiceInference()
        
        if args.image:
            result = inference.predict_single(args.image)
            print(f"\nResult:")
            print(f"  Prediction: {result['prediction']}")
            print(f"  Confidence: {result['confidence']}")
            print(f"  Invoice Probability: {result['invoice_probability']:.4f}")
            print(f"  Inference Time: {result['inference_time_ms']:.2f}ms")
        
        elif args.directory:
            results = inference.predict_directory(args.directory)
            
            # Save results
            import json
            output_path = 'results/predictions.json'
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\n✓ Results saved to {output_path}")