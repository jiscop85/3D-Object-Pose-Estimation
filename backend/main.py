"""FastAPI backend for the Unified 3D Pose Estimator."""
import logging
import os
from pathlib import Path

import uvicorn
import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.unified_inference import UnifiedPoseEstimator

log = logging.getLogger("pose-api")


def load_config(path=None) -> dict:
    path = Path(path or os.environ.get("POSE_CONFIG") or Path(__file__).with_name("config.yaml"))
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def create_app(config: dict = None) -> FastAPI:
    config = load_config() if config is None else config
    estimator = UnifiedPoseEstimator(config)
    max_bytes = int((config.get("inference") or {}).get("max_upload_mb", 10)) * 1024 * 1024

    app = FastAPI(title="Unified 3D Pose Estimator API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=(config.get("cors") or {}).get("origins", []),
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    def read_upload(file: UploadFile) -> bytes:
        if file.content_type and not file.content_type.startswith("image/"):
            raise HTTPException(status_code=415, detail="Upload an image file")
        data = file.file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(status_code=413, detail=f"Image larger than {max_bytes // 2**20} MB")
        return data

    def run(fn, file: UploadFile):
        data = read_upload(file)
        try:
            return fn(data)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception:
            log.exception("inference failed")
            raise HTTPException(status_code=500, detail="Inference failed; see server log")

    @app.get("/")
    def root():
        return {"message": "Unified 3D Pose Estimator API", "docs": "/docs"}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/estimate/human")
    def estimate_human(file: UploadFile = File(...)):
        """Human keypoints (COCO-17) from an image."""
        return run(estimator.estimate_human_pose, file)

    @app.post("/estimate/object")
    def estimate_object(file: UploadFile = File(...)):
        """6-DoF object pose (ArUco markers) from an image."""
        return run(estimator.estimate_object_pose, file)

    @app.post("/estimate/unified")
    def estimate_unified(file: UploadFile = File(...)):
        """Human and object pose from one image."""
        return run(estimator.estimate_unified, file)

    @app.get("/config")
    def get_config():
        return config

    return app


app = create_app()

if __name__ == "__main__":
    server = load_config().get("server") or {}
    uvicorn.run(app, host=os.environ.get("POSE_HOST", server.get("host", "127.0.0.1")),
                port=int(os.environ.get("POSE_PORT", server.get("port", 8000))))
