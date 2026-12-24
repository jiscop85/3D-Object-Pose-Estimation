# Unified 3D Pose Estimator

[![CI](https://github.com/jiscop85/3D-Object-Pose-Estimation/actions/workflows/ci.yml/badge.svg)](https://github.com/jiscop85/3D-Object-Pose-Estimation/actions/workflows/ci.yml)

FastAPI backend + React UI for **human keypoints** and **6-DoF object pose** from a single image.

| Task | Backend | Status |
|---|---|---|
| Object pose (rotation + translation, 3D box) | ArUco markers + PnP (IPPE-square), CPU | Real, unit-tested against a pinhole model |
| Human pose (COCO-17 keypoints) | [MMPose](https://github.com/open-mmlab/mmpose) | Real when installed (optional, not run in CI) |
| Human pose fallback | Deterministic demo skeleton | Always flagged `"backend": "mock"` + `warning` in the response |

> Not included yet: monocular 3D human lifting and model-free object pose (FoundationPose needs depth + a CAD mesh + CUDA). See the roadmap.

## Benchmark

[`benchmark/`](benchmark) evaluates detection, segmentation and 6D pose methods in a reproducible way: BOP and COCO metrics checked against the reference implementations, a C++ core, a PyTorch baseline against a classical method, and a regression check in CI.

[![Scenes and estimated poses](benchmark/figures/examples.jpg)](benchmark)

## Quick start

```bash
# backend (CPU only)
pip install -r requirements.txt
cd backend && python main.py            # http://127.0.0.1:8000/docs

# frontend
cd frontend && npm install && npm run dev   # http://localhost:5173
```

Real human pose (optional, install PyTorch for your platform first):

```bash
pip install -r requirements-mmpose.txt   # then set models.human_pose.backend: mmpose in backend/config.yaml
```

## API

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | `{"status": "ok"}` |
| POST | `/estimate/human` | `{success, human_pose, image_size}` |
| POST | `/estimate/object` | `{success, object_pose, image_size}` |
| POST | `/estimate/unified` | both in one response |

```bash
curl -F "file=@photo.jpg" http://127.0.0.1:8000/estimate/object
```

Object pose result (per marker, sorted nearest first): `rotation_matrix`, `rotation_vector`, `translation` (metres, camera frame), `corners_3d`, `corners_2d`, `reprojection_error_px`. Errors: `400` invalid image, `413` too large, `415` not an image.

## Configuration (`backend/config.yaml`)

- `models.object_pose.marker_length_m` - physical side length of your printed marker (metres).
- `models.object_pose.camera` - `fx, fy, cx, cy, dist_coeffs`. **Calibrate your camera for metric accuracy**; the default focal length is `max(width, height)`.
- `models.human_pose.backend` - `auto` (default) | `mmpose` | `mock`.
- Env overrides: `POSE_CONFIG`, `POSE_HOST`, `POSE_PORT`, frontend `VITE_API_URL`.

## Development

```bash
pip install -r requirements-dev.txt
cd backend && ruff check . && pytest -q
cd ../frontend && npm run build
```

`frontend/components/index.js` is an early UI prototype with simulated data; the app uses `frontend/src/`.

## Roadmap

- [ ] 3D human lifting (MMPose `human3d`)
- [ ] Model-free object pose with FoundationPose (RGB-D + mesh)
- [ ] Webcam / video streaming over WebSocket
- [ ] Docker image
