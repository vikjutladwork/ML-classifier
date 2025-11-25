# Complete Step-by-Step Guide for Your Dell Laptop (Ubuntu, CPU-only)

Great! Let's get you running from scratch. I'll update the config for CPU and guide you through each step.

## **Step 1: Update Configuration for CPU**

First, update your `config.yaml` for CPU-only training:

```yaml
# Data Configuration
data:
  raw_data_path: "data/raw"
  processed_data_path: "data/processed"
  image_size: 224  # Reduced from 384 for faster CPU training
  train_split: 0.7
  val_split: 0.15
  test_split: 0.15
  batch_size: 8  # Reduced for CPU
  num_workers: 2  # Reduced for CPU

# Model Configuration
model:
  architecture: "efficientnetv2_rw_s"  # Smaller, faster model for CPU
  pretrained: true
  num_classes: 2
  dropout: 0.3
  use_ensemble: false  # Start with single model
  num_ensemble_models: 3

# Training Configuration
training:
  epochs: 30  # Reduced from 50
  learning_rate: 1e-4
  head_learning_rate: 1e-3
  weight_decay: 0.01
  warmup_epochs: 2
  label_smoothing: 0.1
  gradient_clip: 1.0
  mixed_precision: false  # Disable for CPU
  early_stopping_patience: 7
  
# Loss Configuration
loss:
  type: "focal"
  focal_alpha: 0.25
  focal_gamma: 2.0
  class_weights: [1.0, 1.0]

# Optimization
optimization:
  optimizer: "adamw"
  scheduler: "cosine"
  min_lr: 1e-7

# Augmentation
augmentation:
  rotation_limit: 10
  brightness_limit: 0.2
  contrast_limit: 0.2
  blur_limit: 3
  noise_std: 0.01

# Inference Configuration
inference:
  precision_threshold: 0.90
  confidence_threshold_uncertain: 0.70
  batch_inference: true
  use_tta: false

# Paths
paths:
  checkpoint_dir: "models/checkpoints"
  tensorboard_dir: "runs"
  results_dir: "results"

# Hardware
hardware:
  device: "cpu"  # Changed from cuda
  gpu_ids: []
```

## **Step 2: Prepare Your Data**

### Create sample data structure (if you don't have real data yet):

```bash
# Create directories
mkdir -p data/raw/invoices
mkdir -p data/raw/other

# For testing, you can download some sample images or use your own
# You need at least:
# - 50+ invoice images in data/raw/invoices/
# - 50+ non-invoice images in data/raw/other/
```

**If you need sample images for testing:**

```bash
# Download some sample PDFs/images and convert them to PNG
# Place invoice samples in data/raw/invoices/
# Place other document samples (receipts, letters, etc.) in data/raw/other/
```

## **Step 3: Preprocess Data**

```bash
# Activate your virtual environment first
source venv/bin/activate  # If you created one

# Run preprocessing
python src/data_preprocessing.py
```

**Expected output:**
```
Preparing dataset...
Found X invoice images
Found Y other images
Copying train files: 100%|████████████| ...
Copying val files: 100%|████████████| ...
Copying test files: 100%|████████████| ...
Dataset preparation complete!
```

## **Step 4: Train Your Model**

```bash
# Start training
python src/train.py
```

**What to expect:**
- Training will be slower on CPU (expect 5-30 minutes per epoch depending on dataset size)
- You'll see progress bars for each epoch
- Training metrics will be displayed

**Expected output:**
```
Creating dataloaders...
Found X images in data/processed/train
Found Y images in data/processed/val
Found Z images in data/processed/test
Setting up scheduler...
Starting training...
Epoch 1 [Train]: 100%|████████████| loss: 0.4523
Epoch 1 [Val]: 100%|████████████| 

Epoch 1/30
Train Loss: 0.4523 | Precision: 0.8234 | Recall: 0.7891 | F1: 0.8059
Val Loss: 0.3821 | Precision: 0.8567 | Recall: 0.8234 | F1: 0.8398
...
```

**To monitor training in another terminal:**
```bash
# Open a new terminal
cd /path/to/invoice-classifier
source venv/bin/activate
tensorboard --logdir runs/
# Then open browser to http://localhost:6006
```

## **Step 5: Evaluate Your Model**

After training completes:

```bash
python src/evaluate.py
```

**Expected output:**
```
Loaded model with precision: 0.9234
Predicting: 100%|████████████| 

Finding optimal threshold...

Optimal threshold: 0.920
At threshold 0.920:
  Precision: 0.9567
  Recall: 0.8823
  F1-Score: 0.9181

Evaluating on test set...
Test Set Results:
              precision    recall  f1-score   support

       Other       0.89      0.96      0.92        45
     Invoice       0.96      0.88      0.92        42

    accuracy                           0.92        87
   macro avg       0.92      0.92      0.92        87
weighted avg       0.92      0.92      0.92        87

Generating plots...
Saved threshold analysis to results/threshold_analysis.png
Saved confusion matrix to results/confusion_matrix.png
Saved ROC curve to results/roc_curve.png

Recommended threshold for inference: 0.920
Update this in config.yaml under inference.precision_threshold
```

**Action:** Update `config.yaml` with the recommended threshold:
```yaml
inference:
  precision_threshold: 0.920  # Use the value from evaluation output
```

## **Step 6: Test Inference**

### Test on a single image:

```bash
# Test on a single image
python src/inference.py --image data/processed/test/invoices/sample_invoice.png
```

**Expected output:**
```
✓ Model loaded (Training precision: 0.9234)
✓ Using threshold: 0.920

Result:
  Prediction: invoice
  Confidence: high
  Invoice Probability: 0.9456
  Inference Time: 234.56ms
```

### Test on a directory:

```bash
# Test on all test images
python src/inference.py --directory data/processed/test/invoices/
```

**Expected output:**
```
✓ Model loaded (Training precision: 0.9234)
✓ Using threshold: 0.920
Found 42 images

Results Summary:
  Invoices: 38
  Uncertain: 2
  Other: 2
  Avg inference time: 198.45ms

✓ Results saved to results/predictions.json
```

## **Step 7: Export to ONNX (Optional - for faster inference)**

```bash
python src/inference.py --export-onnx
```

**Expected output:**
```
✓ Model loaded (Training precision: 0.9234)
✓ Using threshold: 0.920
✓ Model exported to models/invoice_classifier.onnx
```

### Test ONNX inference:

```bash
python src/inference.py --onnx --image data/processed/test/invoices/sample_invoice.png
```

## **Step 8: Start the API (Optional)**

```bash
# Install FastAPI dependencies if not already installed
pip install fastapi uvicorn python-multipart

# Start the API server
python src/api.py
```

**Expected output:**
```
✓ Model loaded (Training precision: 0.9234)
✓ Using threshold: 0.920
INFO:     Started server process [12345]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### Test the API:

**In another terminal:**
```bash
# Test health endpoint
curl http://localhost:8000/health

# Test prediction
curl -X POST "http://localhost:8000/predict" \
  -F "file=@data/processed/test/invoices/sample_invoice.png"
```

**Or use a browser:**
- Open http://localhost:8000/docs
- You'll see interactive API documentation
- Click "POST /predict" → "Try it out" → Upload a file → Execute

## **Complete Workflow Script**

Create a file `run_complete_workflow.sh`:

```bash
#!/bin/bash

echo "=========================================="
echo "Invoice Classifier - Complete Workflow"
echo "=========================================="

# Check if virtual environment is activated
if [ -z "$VIRTUAL_ENV" ]; then
    echo "⚠ Virtual environment not activated"
    echo "Run: source venv/bin/activate"
    exit 1
fi

# Step 1: Preprocess data
echo ""
echo "Step 1: Preprocessing data..."
python src/data_preprocessing.py
if [ $? -ne 0 ]; then
    echo "❌ Preprocessing failed"
    exit 1
fi
echo "✓ Preprocessing complete"

# Step 2: Train model
echo ""
echo "Step 2: Training model..."
echo "This will take some time on CPU (30-60 minutes for small dataset)"
python src/train.py
if [ $? -ne 0 ]; then
    echo "❌ Training failed"
    exit 1
fi
echo "✓ Training complete"

# Step 3: Evaluate model
echo ""
echo "Step 3: Evaluating model..."
python src/evaluate.py
if [ $? -ne 0 ]; then
    echo "❌ Evaluation failed"
    exit 1
fi
echo "✓ Evaluation complete"

# Step 4: Export to ONNX
echo ""
echo "Step 4: Exporting to ONNX..."
python src/inference.py --export-onnx
if [ $? -ne 0 ]; then
    echo "⚠ ONNX export failed (optional)"
else
    echo "✓ ONNX export complete"
fi

# Step 5: Test inference
echo ""
echo "Step 5: Testing inference..."
TEST_IMAGE=$(find data/processed/test -name "*.png" | head -n 1)
if [ -z "$TEST_IMAGE" ]; then
    echo "⚠ No test images found"
else
    python src/inference.py --image "$TEST_IMAGE"
    echo "✓ Inference test complete"
fi

echo ""
echo "=========================================="
echo "✓ Complete workflow finished!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Check results in results/ directory"
echo "2. Update inference.precision_threshold in config.yaml"
echo "3. Test on your own images"
echo "4. Start API: python src/api.py"
```

Make it executable and run:

```bash
chmod +x run_complete_workflow.sh
./run_complete_workflow.sh
```

## **Troubleshooting Common Issues**

### Issue 1: "No images found"
```bash
# Check your data structure
ls -R data/raw/
# Should show:
# data/raw/invoices/*.png
# data/raw/other/*.png
```

### Issue 2: "Out of memory"
Update `config.yaml`:
```yaml
data:
  batch_size: 4  # Reduce from 8
  num_workers: 1  # Reduce from 2
```

### Issue 3: Training is too slow
```yaml
model:
  architecture: "efficientnet_b0"  # Even smaller model
training:
  epochs: 20  # Fewer epochs
data:
  image_size: 224  # Keep at 224
```

### Issue 4: ModuleNotFoundError
```bash
# Make sure you're in the project root directory
pwd
# Should show: /path/to/invoice-classifier

# Reinstall dependencies
pip install -r requirements.txt
```

### Issue 5: "Permission denied"
```bash
# Make sure directories are writable
chmod -R u+w data/ models/ results/ runs/
```

## **Quick Test with Minimal Data**

If you want to test the system quickly with minimal data:

```bash
# Create minimal test dataset (10 images each)
mkdir -p data/raw/invoices data/raw/other

# You need to add at least 10 PNG images to each folder
# Then run:
python src/data_preprocessing.py
python src/train.py  # Will train quickly on small dataset
python src/evaluate.py
```

## **Expected Timeline on CPU**

- **Data preprocessing:** 1-2 minutes
- **Training (100 images, 30 epochs):** 20-40 minutes
- **Training (1000 images, 30 epochs):** 2-4 hours
- **Evaluation:** 2-5 minutes
- **Inference (single image):** 200-500ms
- **Inference (100 images batch):** 20-50 seconds

## **Monitoring Progress**

While training, you can monitor in real-time:

**Terminal 1:**
```bash
python src/train.py
```

**Terminal 2:**
```bash
# Watch training progress
watch -n 5 'ls -lh models/checkpoints/'

# Or monitor with tensorboard
tensorboard --logdir runs/
```

## **What Files to Check After Each Step**

After preprocessing:
```bash
ls data/processed/train/invoices/  # Should have images
ls data/processed/val/invoices/    # Should have images
ls data/processed/test/invoices/   # Should have images
```

After training:
```bash
ls models/checkpoints/  # Should have best_model.pth
```

After evaluation:
```bash
ls results/  # Should have PNG plots and analysis
```

---

## **Ready-to-Run Checklist**

- [ ] `config.yaml` updated with CPU settings
- [ ] At least 20 images in `data/raw/invoices/` (PNG format)
- [ ] At least 20 images in `data/raw/other/` (PNG format)
- [ ] Virtual environment activated
- [ ] All dependencies installed: `pip install -r requirements.txt`
- [ ] In project root directory: `pwd` shows `.../invoice-classifier`

**Then run:**
```bash
python src/data_preprocessing.py
python src/train.py
python src/evaluate.py
python src/inference.py --image data/processed/test/invoices/YOUR_IMAGE.png
```

That's it! Let me know if you hit any issues and I'll help you debug. 🚀