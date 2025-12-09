from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, FileResponse
import shutil
import os
import sys
import uuid

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from inference.core import DamageInference

app = FastAPI(title="Car Damage Detection API")

# Initialize Inference Engine
inference_engine = DamageInference()

UPLOAD_DIR = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/predict")
async def predict(reference_image: UploadFile = File(...), current_image: UploadFile = File(...)):
    try:
        # Generate unique ID for this request
        request_id = str(uuid.uuid4())
        request_dir = os.path.join(UPLOAD_DIR, request_id)
        os.makedirs(request_dir, exist_ok=True)
        
        # Save uploaded files
        ref_path = os.path.join(request_dir, "reference.jpg")
        curr_path = os.path.join(request_dir, "current.jpg")
        
        with open(ref_path, "wb") as buffer:
            shutil.copyfileobj(reference_image.file, buffer)
        with open(curr_path, "wb") as buffer:
            shutil.copyfileobj(current_image.file, buffer)
            
        # Run Inference
        output_dir = os.path.join(request_dir, "output")
        _, _, results = inference_engine.process(ref_path, curr_path, output_dir)
        
        # Add paths to results (relative to server)
        results["annotated_image_url"] = f"/files/{request_id}/output/annotated.jpg"
        results["heatmap_url"] = f"/files/{request_id}/output/heatmap.jpg"
        
        return JSONResponse(content=results)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Serve static files for results
from fastapi.staticfiles import StaticFiles
app.mount("/files", StaticFiles(directory=UPLOAD_DIR), name="files")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
