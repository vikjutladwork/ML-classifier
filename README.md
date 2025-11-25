# Invoice Classification System

High-precision binary classification system for identifying invoices in scanned images.

## Quick Start

### 1. Installation
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Data
```
data/raw/
├── invoices/       # Put invoice images here
└── other/          # Put non-invoice images here
```

### 3. Preprocess Data
```bash
python src/data_preprocessing.py
```

### 4. Train Model

**Single Model:**
```bash
python src/train.py
```

**Ensemble (Recommended for maximum precision):**
```bash
python src/train_ensemble.py
```

### 5. Evaluate
```bash
python src/evaluate.py
```

### 6. Inference

**Single Image:**
```bash
python src/inference.py --image path/to/image.png
```

**Directory:**
```bash
python src/inference.py --directory path/to/images/
```

**Ensemble Inference (Best Precision):**
```bash
python src/inference_ensemble.py --image path/to/image.png --aggregation mean
```

**ONNX Export (Faster Inference):**
```bash
# Export
python src/inference.py --export-onnx

# Use ONNX
python src/inference.py --onnx --image path/to/image.png
```

## Configuration

Edit `config.yaml` to customize:
- Model architecture
- Training hyperparameters
- Data augmentation
- Precision threshold
- Hardware settings

## Expected Performance

With proper training data (1000+ invoices, 1000+ other):
- **Precision:** 95-99%
- **Recall:** 85-95%
- **Inference Time:** 50-200ms per image
- **F1-Score:** 0.90-0.95

## Monitoring Training
```bash
tensorboard --logdir runs/
```

## Project Structure
```
invoice-classifier/
├── data/                    # Data storage
├── models/checkpoints/      # Saved models
├── src/                     # Source code
├── results/                 # Evaluation results
├── config.yaml             # Configuration
└── requirements.txt        # Dependencies
```

## Tips for Maximum Precision

1. **Increase threshold** in config.yaml (0.90-0.95)
2. **Use ensemble** of 3-5 models
3. **Balance dataset** or adjust class weights
4. **Add more training data** especially edge cases
5. **Fine-tune threshold** using evaluate.py results

## Troubleshooting

**Low precision:**
- Increase `inference.precision_threshold`
- Train ensemble models
- Add more diverse training data

**Low recall:**
- Decrease `inference.precision_threshold`
- Add more invoice variations to training

**Out of memory:**
- Reduce `data.batch_size`
- Use smaller model (efficientnetv2_m instead of _l)
- Reduce `data.image_size`

## Production Deployment

See `production_deployment.md` for Docker, API, and scaling guides.