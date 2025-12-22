# Unified 3D Pose Estimator

A unified system for human and object 3D pose estimation using MMPose and FoundationPose frameworks.

## Project Structure

```
unified-3d-pose-estimator/
├── backend/          # Python FastAPI backend
├── frontend/         # React web interface
└── [configuration files]
```

## Setup

### Backend
```bash
cd backend
pip install -r ../requirements.txt
python main.py
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

## Features

- Human 3D pose estimation
- Object 3D pose estimation
- Unified inference pipeline
- Web-based visualization
