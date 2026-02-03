# Scannon.ai – Privacy Redaction MVP

This is a minimal, runnable MVP for image privacy redaction. It provides a FastAPI backend that auto-detects faces and license plates and applies blur/pixelation, plus a simple static frontend to upload and preview results.

Note: This MVP uses OpenCV Haar cascades for speed and simplicity. Future versions can swap to YOLO/ONNX models and add video redaction with tracking.

## Structure

- backend/
  - app/
    - main.py – FastAPI app with `/health` and `/redact/image`
- frontend/
  - index.html – Static test page to upload an image and get a redacted result
- requirements.txt – Python dependencies

## Prerequisites

- Python 3.10+
- Windows (tested), should also work on macOS/Linux

## Setup (Windows PowerShell)

1) Create a virtual environment (recommended):

```powershell
python -m venv .venv
. .venv\Scripts\Activate.ps1
```

2) Install dependencies:

```powershell
pip install -r requirements.txt
```

3) Run the backend server:

```powershell
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

4) Open the frontend:

- Open `frontend/index.html` in your browser (double-click or drag-drop into a tab).
- Choose an image, pick blur method/strength, click "Redact Image".

## Notes & Tips

- If license plate cascade is unavailable in your OpenCV package, the backend will blur faces only (fails open with plates disabled). You can still demo the core flow.
- If blurs seem too tight, increase the `Expand` control (e.g., 1.5) to reduce leakage.
- Gaussian blur requires an odd kernel size. The backend adjusts if you pass an even number.

## Next Steps (Roadmap)

- Replace Haar cascades with YOLOv8 face and plate detectors (ONNX Runtime for CPU speed).
- Add video redaction endpoint with tracking (SORT/ByteTrack) and progress updates.
- Add manual brush overlays on the frontend with a canvas.
- Add export controls and simple audit metadata JSON.
