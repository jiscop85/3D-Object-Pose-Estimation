"""
FastAPI backend for Unified 3D Pose Estimator
"""
import os
import yaml
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from src.unified_inference import UnifiedPoseEstimator

# Load configuration
config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

app = FastAPI(title="Unified 3D Pose Estimator API")

# CORS configuration for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.get('cors', {}).get('origins', ['*']),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize estimator
estimator = UnifiedPoseEstimator(config)

@app.get("/")
async def root():
    return {"message": "Unified 3D Pose Estimator API"}

@app.post("/estimate/human")
async def estimate_human_pose(file: UploadFile = File(...)):
    """Estimate human 3D pose from image"""
    try:
        contents = await file.read()
        result = estimator.estimate_human_pose(contents)
        return JSONResponse(content=result)
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/estimate/object")
async def estimate_object_pose(file: UploadFile = File(...)):
    """Estimate object 3D pose from image"""
    try:
        contents = await file.read()
        result = estimator.estimate_object_pose(contents)
        return JSONResponse(content=result)
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/estimate/unified")
async def estimate_unified_pose(file: UploadFile = File(...)):
    """Unified estimation for both human and object poses"""
    try:
        contents = await file.read()
        result = estimator.estimate_unified(contents)
        return JSONResponse(content=result)
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.get("/config")
async def get_config():
    """Return configuration"""
    return config

if __name__ == "__main__":
    host = config.get('server', {}).get('host', '0.0.0.0')
    port = config.get('server', {}).get('port', 8000)
    uvicorn.run(app, host=host, port=port)
