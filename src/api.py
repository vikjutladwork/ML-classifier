from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
import io
import numpy as np
from typing import List
import yaml

from inference import InvoiceInference
from inference_ensemble import EnsembleInference

# Load config
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Initialize inference
if config['model']['use_ensemble']:
    inference_engine = EnsembleInference()
else:
    inference_engine = InvoiceInference()

# Create FastAPI app
app = FastAPI(
    title="Invoice Classification API",
    description="High-precision invoice detection API",
    version="1.0.0"
)


@app.get("/")
async def root():
    return {
        "message": "Invoice Classification API",
        "version": "1.0.0",
        "endpoints": {
            "/predict": "Single image classification",
            "/predict/batch": "Batch image classification",
            "/health": "Health check"
        }
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": True,
        "threshold": config['inference']['precision_threshold']
    }


@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    """
    Classify a single image
    
    Returns:
        prediction: "invoice", "other", or "uncertain"
        confidence: "high" or "medium"
        invoice_probability: float between 0 and 1
    """
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Save temporarily
        temp_path = f"/tmp/{file.filename}"
        image.save
        image.save(temp_path)
        
        # Predict
        result = inference_engine.predict_single(temp_path)
        
        # Cleanup
        import os
        os.remove(temp_path)
        
        return JSONResponse(content=result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    """
    Classify multiple images
    
    Returns:
        List of predictions for each image
    """
    try:
        results = []
        temp_paths = []
        
        # Save all images temporarily
        for file in files:
            contents = await file.read()
            image = Image.open(io.BytesIO(contents))
            temp_path = f"/tmp/{file.filename}"
            image.save(temp_path)
            temp_paths.append(temp_path)
        
        # Batch prediction
        if hasattr(inference_engine, 'predict_batch'):
            results = inference_engine.predict_batch(temp_paths)
        else:
            # Fallback to single predictions
            for path in temp_paths:
                result = inference_engine.predict_single(path)
                results.append(result)
        
        # Cleanup
        import os
        for path in temp_paths:
            os.remove(path)
        
        return JSONResponse(content={"results": results, "total": len(results)})
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/config")
async def get_config():
    """Get current configuration"""
    return {
        "model_architecture": config['model']['architecture'],
        "precision_threshold": config['inference']['precision_threshold'],
        "uncertain_threshold": config['inference']['confidence_threshold_uncertain'],
        "image_size": config['data']['image_size'],
        "use_ensemble": config['model']['use_ensemble']
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)