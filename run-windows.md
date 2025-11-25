Perfect! Let me guide you through running this on your Windows laptop with CPU. I'll help you configure everything for CPU and walk through each step.

## **Step 1: Update config.yaml for CPU (Windows)**

Replace your `config.yaml` with this CPU-optimized version:

```yaml
# Data Configuration
data:
  raw_data_path: "data/raw"
  processed_data_path: "data/processed"
  image_size: 224  # Reduced for CPU - faster training
  train_split: 0.7
  val_split: 0.15
  test_split: 0.15
  batch_size: 4  # Smaller batch for CPU
  num_workers: 0  # IMPORTANT: Set to 0 on Windows to avoid multiprocessing issues

# Model Configuration
model:
  architecture: "efficientnetv2_rw_s"  # Smaller, faster model for CPU
  pretrained: true
  num_classes: 2
  dropout: 0.3
  use_ensemble: false  # Start with single model on CPU
  num_ensemble_models: 3

# Training Configuration
training:
  epochs: 30  # Reduced for faster training
  learning_rate: 1e-4
  head_learning_rate: 1e-3
  weight_decay: 0.01
  warmup_epochs: 2
  label_smoothing: 0.1
  gradient_clip: 1.0
  mixed_precision: false  # Disable on CPU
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
  device: "cpu"  # CPU for your laptop
  gpu_ids: []
```

## **Step 2: Prepare Your Data**

Create the directory structure and add your images:

```
data/
└── raw/
    ├── invoices/     # Put 50-100+ invoice images here (PNG/JPG)
    └── other/        # Put 50-100+ non-invoice images here (PNG/JPG)
```

**For testing purposes**, if you don't have real data yet, I'll show you how to work with a small dataset.

## **Step 3: Run Data Preprocessing**

Open Command Prompt or PowerShell in your project directory:

```bash
# Activate virtual environment
venv\Scripts\activate

# Run preprocessing
python src/data_preprocessing.py
```

**Expected Output:**
```
Preparing dataset...
Found X invoice images
Found Y other images
Copying train files: 100%|████████████| XX/XX
Copying val files: 100%|████████████| XX/XX
Copying test files: 100%|████████████| XX/XX
Dataset preparation complete!
```

**If you get an error**, it means you need to add images to the folders first.

## **Step 4: Train the Model**

```bash
python src/train.py
```

**What to expect:**
- Training will be slower on CPU (expect 2-5 minutes per epoch depending on data size)
- You'll see progress bars showing loss and metrics
- Training will take 1-3 hours total for 30 epochs

**Expected Output:**
```
Creating dataloaders...
Found X images in data\processed\train
Found Y images in data\processed\val
Found Z images in data\processed\test
Setting up scheduler...
Starting training...

Epoch 1 [Train]: 100%|██████████| 10/10 [02:15<00:00]
Epoch 1 [Val]: 100%|██████████| 3/3 [00:30<00:00]

Epoch 1/30
Train Loss: 0.6234 | Precision: 0.7123 | Recall: 0.6891 | F1: 0.7005
Val Loss: 0.5891 | Precision: 0.7456 | Recall: 0.7234 | F1: 0.7343
Confusion Matrix:
[[15  3]
 [ 4 12]]
✓ Saved best model with precision: 0.7456
```

**While training**, you can monitor progress:

```bash
# In another terminal
tensorboard --logdir runs
```

Then open http://localhost:6006 in your browser.

## **Step 5: Evaluate the Model**

After training completes:

```bash
python src/evaluate.py
```

**Expected Output:**
```
Loaded model with precision: 0.9234
Creating dataloaders...
Evaluating on validation set...
Predicting: 100%|██████████| 10/10

Finding optimal threshold...
Optimal threshold: 0.912

At threshold 0.912:
  Precision: 0.9567
  Recall: 0.8234
  F1-Score: 0.8851

Evaluating on test set...
Test Set Results:
              precision    recall  f1-score   support
       Other       0.89      0.94      0.91        18
     Invoice       0.96      0.88      0.92        16

Generating plots...
Saved threshold analysis to results\threshold_analysis.png
Saved confusion matrix to results\confusion_matrix.png
Saved ROC curve to results\roc_curve.png

Recommended threshold for inference: 0.912
Update this in config.yaml under inference.precision_threshold
```

**Action:** Update your `config.yaml` with the recommended threshold:

```yaml
inference:
  precision_threshold: 0.912  # Use the value from evaluation
```

## **Step 6: Test Inference on Single Images**

Test on a single image:

```bash
python src/inference.py --image data/processed/test/invoices/invoice_001.png
```

**Expected Output:**
```
✓ Model loaded (Training precision: 0.9234)
✓ Using threshold: 0.912

Result:
  Prediction: invoice
  Confidence: high
  Invoice Probability: 0.9567
  Inference Time: 234.56ms
```

Test on a directory:

```bash
python src/inference.py --directory data/processed/test/invoices
```

**Expected Output:**
```
✓ Model loaded (Training precision: 0.9234)
✓ Using threshold: 0.912
Found 10 images
Processing: 100%|██████████| 10/10

Results Summary:
  Invoices: 8
  Uncertain: 1
  Other: 1
  Avg inference time: 245.67ms

✓ Results saved to results\predictions.json
```

## **Step 7: Run the API (Optional)**

For production use:

```bash
# Install API dependencies
pip install fastapi uvicorn python-multipart

# Run the API
python src/api.py
```

**Expected Output:**
```
✓ Model loaded (Training precision: 0.9234)
✓ Using threshold: 0.912
INFO:     Started server process
INFO:     Uvicorn running on http://0.0.0.0:8000
```

**Test the API:**

Open another terminal:

```bash
# Test health endpoint
curl http://localhost:8000/health

# Test prediction (Windows PowerShell)
curl -X POST "http://localhost:8000/predict" -F "file=@data/test_image.png"
```

Or open http://localhost:8000/docs in your browser for interactive API documentation.

## **Complete Workflow - Quick Start**

Here's the complete sequence of commands:

```bash
# 1. Activate environment
venv\Scripts\activate

# 2. Prepare data (add images to data/raw/invoices and data/raw/other first)
python src/data_preprocessing.py

# 3. Train model (takes 1-3 hours on CPU)
python src/train.py

# 4. Evaluate and find optimal threshold
python src/evaluate.py

# 5. Update config.yaml with recommended threshold

# 6. Test inference
python src/inference.py --image data/processed/test/invoices/test_invoice.png

# 7. Run API (optional)
python src/api.py
```

## **Troubleshooting Common Issues**

### **Issue 1: "No images found" during preprocessing**

**Solution:**
```bash
# Check if images exist
dir data\raw\invoices
dir data\raw\other

# You need at least a few images in each folder
# Minimum: 20 invoices + 20 other documents
```

### **Issue 2: "RuntimeError: DataLoader worker exited unexpectedly"**

**Solution:** Already fixed in the CPU config! Make sure `num_workers: 0` in config.yaml

### **Issue 3: Training is very slow**

**Optimizations:**
- Use smaller images: `image_size: 224` (already set)
- Reduce batch size: `batch_size: 2` (if still slow)
- Use fewer epochs: `epochs: 20`
- Use smaller model: Already using `efficientnetv2_rw_s`

### **Issue 4: "Out of memory"**

**Solutions:**
```yaml
# In config.yaml, reduce:
data:
  batch_size: 2  # or even 1
  image_size: 192  # smaller images
```

### **Issue 5: Import errors**

```bash
# Reinstall specific package
pip install --upgrade timm
pip install --upgrade torch torchvision
```

## **Quick Test with Minimal Data**

If you want to test the system before collecting real data:

1. **Create dummy data** (for testing only):

```python
# create_dummy_data.py
from PIL import Image
import numpy as np
from pathlib import Path

# Create directories
Path("data/raw/invoices").mkdir(parents=True, exist_ok=True)
Path("data/raw/other").mkdir(parents=True, exist_ok=True)

# Create 30 dummy invoice images (mostly white with some text-like rectangles)
for i in range(30):
    img = Image.new('RGB', (800, 1000), color='white')
    pixels = np.array(img)
    # Add some random rectangles to simulate text
    pixels[100:150, 100:700] = [0, 0, 0]
    pixels[200:230, 100:600] = [0, 0, 0]
    img = Image.fromarray(pixels)
    img.save(f"data/raw/invoices/invoice_{i:03d}.png")

# Create 30 dummy other images (mostly light gray)
for i in range(30):
    img = Image.new('RGB', (600, 800), color='lightgray')
    pixels = np.array(img)
    # Add different pattern
    pixels[300:350, 200:400] = [100, 100, 100]
    img = Image.fromarray(pixels)
    img.save(f"data/raw/other/other_{i:03d}.png")

print("Created 60 dummy images for testing")
```

Run it:
```bash
python create_dummy_data.py
```

Then proceed with the normal workflow.

## **Performance Expectations on CPU**

On an Acer laptop (typical i5/i7):
- **Preprocessing:** 1-2 minutes
- **Training:** 1-3 hours (30 epochs, 100-200 images)
- **Evaluation:** 2-5 minutes
- **Single inference:** 200-500ms per image
- **Batch inference:** 150-300ms per image

## **Next Steps After First Run**

1. **Check results:** Look at plots in `results/` folder
2. **Review errors:** Check which images were misclassified
3. **Collect more data:** Add more diverse examples
4. **Retrain:** Run training again with more data
5. **Deploy:** Use the API or inference scripts in production

## **Need Help?**

If you encounter any specific error, share:
1. The exact error message
2. Which step you're on
3. Your directory structure (`dir /s data`)

Now run these commands and let me know what happens! 🚀