# Performance Optimization Guide

## For Maximum Precision (95%+)

1. **Threshold Tuning**
   - Run `evaluate.py` to find optimal threshold
   - Typical range: 0.90-0.95 for high precision
   - Higher threshold = higher precision, lower recall

2. **Ensemble Method**
   - Train 3-5 models with different seeds
   - Use mean probability aggregation
   - Reduces variance and improves precision
   - Expected gain: +2-3% precision

3. **Data Quality**
   - Minimum 1000 invoices, 1000 other documents
   - Include edge cases: damaged, rotated, poor quality
   - Balance dataset or use class weights
   - Add challenging negatives (receipts, quotes, POs)

4. **Model Selection**
   - **Best for Documents:** ViT-Large (recommended)
   - **Best Speed/Accuracy:** EfficientNetV2-L
   - **Best Speed:** EfficientNetV2-M
   - Larger models generally achieve higher precision

5. **Training Techniques**
   - Use Focal Loss (better for hard examples)
   - Label smoothing: 0.1
   - Progressive learning rate unfreezing
   - Heavy dropout in classification head (0.3-0.5)

## For Faster Inference

1. **ONNX Export**
```bash
   python src/inference.py --export-onnx
```
   - 2-3x faster than PyTorch
   - Lower memory usage
   - Same accuracy

2. **Model Quantization**
```python
   # INT8 quantization (4x faster, 1-2% accuracy drop)
   from torch.quantization import quantize_dynamic
   quantized_model = quantize_dynamic(
       model, {nn.Linear}, dtype=torch.qint8
   )
```

3. **Batch Processing**
   - Always use batch inference for multiple images
   - Typical speedup: 3-5x vs sequential
   - Adjust batch_size based on GPU memory

4. **Image Resolution**
   - 224x224: Fastest, 92-95% precision
   - 384x384: Balanced, 95-97% precision (recommended)
   - 512x512: Slowest, 96-98% precision

5. **GPU Optimization**
   - Use mixed precision training
   - Enable TensorFloat-32 on Ampere GPUs
   - Use GPU with more VRAM for larger batches

## For Production Scaling

1. **Horizontal Scaling**
   - Deploy multiple API instances
   - Use load balancer (nginx, AWS ALB)
   - Each instance handles 10-50 req/sec

2. **Caching**
   - Cache predictions for duplicate documents
   - Use Redis for distributed caching
   - Hash images for duplicate detection

3. **Async Processing**
   - Use message queue (RabbitMQ, Kafka)
   - Async workers process images
   - Return job ID, poll for results

4. **Monitoring**
   - Track prediction distribution
   - Monitor inference latency
   - Alert on precision drift
   - Log uncertain predictions for review

## Troubleshooting

### Low Precision
- **Symptom:** Too many false positives
- **Solutions:**
  - Increase threshold (0.92-0.95)
  - Train ensemble models
  - Add more diverse "other" documents
  - Use Focal Loss with higher alpha

### Low Recall
- **Symptom:** Missing real invoices
- **Solutions:**
  - Decrease threshold (0.85-0.90)
  - Add more invoice variations to training
  - Check for data leakage/overfitting
  - Use class weights to favor invoice class

### Slow Inference
- **Symptom:** >500ms per image
- **Solutions:**
  - Export to ONNX
  - Reduce image size to 224x224
  - Use smaller model (EfficientNetV2-M)
  - Enable batch processing
  - Use GPU instead of CPU

### Poor Generalization
- **Symptom:** Good training metrics, poor test metrics
- **Solutions:**
  - More aggressive augmentation
  - Increase dropout (0.4-0.5)
  - More training data
  - Reduce model complexity
  - Add regularization (weight decay)

### High Uncertainty
- **Symptom:** Many predictions in "uncertain" range
- **Solutions:**
  - More training epochs
  - Better data quality
  - Ensemble models (reduces uncertainty)
  - Temperature scaling for calibration