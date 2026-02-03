from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, JSONResponse
import cv2
import numpy as np
from typing import Tuple, List
import json
from io import BytesIO
import time
from datetime import datetime, timedelta
from sqlalchemy.orm import Session

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import easyocr
    HAS_OCR = True
except ImportError:
    HAS_OCR = False

from .database import get_db, ProcessingHistory

# Global cache for EasyOCR reader (loaded once, reused)
_ocr_reader = None

def get_ocr_reader():
    """Get cached OCR reader - loads only once"""
    global _ocr_reader
    if _ocr_reader is None and HAS_OCR:
        try:
            _ocr_reader = easyocr.Reader(['en'], gpu=False)
        except Exception:
            _ocr_reader = None
    return _ocr_reader

app = FastAPI(title="Scannon.ai - Privacy Redaction API", version="0.1.0")

# CORS for local frontend usage
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _expand_box(x: int, y: int, w: int, h: int, scale: float, max_w: int, max_h: int) -> Tuple[int, int, int, int]:
    cx = x + w / 2
    cy = y + h / 2
    nw = int(w * scale)
    nh = int(h * scale)
    nx = int(max(0, cx - nw / 2))
    ny = int(max(0, cy - nh / 2))
    nx = min(nx, max_w - 1)
    ny = min(ny, max_h - 1)
    nw = min(nw, max_w - nx)
    nh = min(nh, max_h - ny)
    return nx, ny, nw, nh


def _apply_blur(img: np.ndarray, rect: Tuple[int, int, int, int], method: str = "gaussian", ksize: int = 35) -> None:
    x, y, w, h = rect
    roi = img[y:y+h, x:x+w]
    if roi.size == 0:
        return
    if method == "pixelate":
        # Downscale then upscale for pixelation
        p = max(4, ksize // 6)
        small = cv2.resize(roi, (max(1, w // p), max(1, h // p)), interpolation=cv2.INTER_LINEAR)
        pix = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        img[y:y+h, x:x+w] = pix
    else:
        k = ksize if ksize % 2 == 1 else ksize + 1
        blurred = cv2.GaussianBlur(roi, (k, k), 0)
        img[y:y+h, x:x+w] = blurred


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/history")
async def get_history(limit: int = 50, db: Session = Depends(get_db)):
    """Get recent image processing history"""
    history = db.query(ProcessingHistory).order_by(ProcessingHistory.created_at.desc()).limit(limit).all()
    return [
        {
            "id": h.id,
            "filename": h.filename,
            "file_size": h.file_size,
            "method": h.method,
            "blur_strength": h.blur_strength,
            "expand": h.expand,
            "faces_detected": h.faces_detected,
            "text_detected": h.text_detected,
            "processing_time": round(h.processing_time, 2),
            "created_at": h.created_at.isoformat()
        }
        for h in history
    ]


@app.get("/history/stats")
async def get_stats(db: Session = Depends(get_db)):
    """Get processing statistics"""
    history = db.query(ProcessingHistory).all()
    if not history:
        return {
            "total_processed": 0,
            "average_processing_time": 0,
            "total_faces_detected": 0,
            "most_used_method": None
        }
    
    total = len(history)
    avg_time = sum(h.processing_time for h in history) / total
    total_faces = sum(h.faces_detected for h in history)
    
    # Most used method
    methods = [h.method for h in history]
    most_used = max(set(methods), key=methods.count) if methods else None
    
    return {
        "total_processed": total,
        "average_processing_time": round(avg_time, 2),
        "total_faces_detected": total_faces,
        "most_used_method": most_used
    }


@app.delete("/history")
async def clear_history(db: Session = Depends(get_db)):
    """Delete all processing history"""
    db.query(ProcessingHistory).delete()
    db.commit()
    return {"message": "History cleared"}


@app.post("/redact/image")
async def redact_image(
    file: UploadFile = File(...),
    method: str = "gaussian",
    blur_strength: int = 35,
    expand: float = 1.3,
    boxes: UploadFile | None = File(default=None),
    db: Session = Depends(get_db)
):
    start_time = time.time()
    try:
        # Read file
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Empty file")
        
        # Try OpenCV first
        npimg = np.frombuffer(content, np.uint8)
        img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
        
        # Fallback to PIL if OpenCV fails
        if img is None and HAS_PIL:
            try:
                pil_img = Image.open(BytesIO(content)).convert('RGB')
                img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            except Exception:
                img = None
        
        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode image - please upload JPEG, PNG, BMP, GIF, WEBP or other common image formats")

        # Handle different image formats
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        
        # Optimize: Resize large images to reduce processing time
        original_h, original_w = img.shape[:2]
        max_dimension = 1600
        if original_h > max_dimension or original_w > max_dimension:
            scale = max_dimension / max(original_h, original_w)
            new_h, new_w = int(original_h * scale), int(original_w * scale)
            img = cv2.resize(img, (new_w, new_h))
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = img.shape[:2]

        # Use Haar cascades for reliable detection
        face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        altface_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml'
        altface_alt_tree_path = cv2.data.haarcascades + 'haarcascade_frontalface_alt_tree.xml'
        plate_cascade_path = cv2.data.haarcascades + 'haarcascade_russian_plate_number.xml'

        face_cascade = cv2.CascadeClassifier(face_cascade_path)
        altface_cascade = cv2.CascadeClassifier(altface_cascade_path)
        altface_alt_tree = cv2.CascadeClassifier(altface_alt_tree_path)
        plate_cascade = cv2.CascadeClassifier(plate_cascade_path)

        # Detect faces with multiple cascades for maximum coverage
        faces = []
        
        if not face_cascade.empty():
            detected = face_cascade.detectMultiScale(gray, scaleFactor=1.02, minNeighbors=1, minSize=(10, 10))
            faces.extend(detected)
        
        if not altface_cascade.empty():
            detected = altface_cascade.detectMultiScale(gray, scaleFactor=1.02, minNeighbors=1, minSize=(10, 10))
            faces.extend(detected)
        
        if not altface_alt_tree.empty():
            detected = altface_alt_tree.detectMultiScale(gray, scaleFactor=1.02, minNeighbors=1, minSize=(10, 10))
            faces.extend(detected)

        # Detect license plates
        plates = []
        if not plate_cascade.empty():
            plates = plate_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=2, minSize=(24, 10))

        # Apply blur to all detected faces (only face region, minimal expansion to avoid body blur)
        for (x, y, fw, fh) in faces:
            bx = _expand_box(x, y, fw, fh, expand * 1.2, w, h)
            _apply_blur(img, bx, method=method, ksize=blur_strength)

        # Apply blur to license plates
        for (x, y, pw, ph) in plates:
            bx = _expand_box(x, y, pw, ph, expand, w, h)
            _apply_blur(img, bx, method=method, ksize=blur_strength)

        # Detect and blur text using OCR if available (use cached reader for performance)
        if HAS_OCR:
            try:
                reader = get_ocr_reader()
                if reader:
                    results = reader.readtext(img)
                    for detection in results:
                        if len(detection) >= 2:
                            pts = detection[0]
                            if isinstance(pts, list) and len(pts) >= 4:
                                coords = np.array(pts, dtype=np.int32)
                                x_min, y_min = coords.min(axis=0)
                                x_max, y_max = coords.max(axis=0)
                            text_w = max(1, int(x_max - x_min))
                            text_h = max(1, int(y_max - y_min))
                            bx = _expand_box(int(x_min), int(y_min), text_w, text_h, 1.1, w, h)
                            _apply_blur(img, bx, method=method, ksize=blur_strength)
            except Exception:
                # Continue without OCR if it fails
                pass

        # Optional manual boxes provided by client (JSON array of {x,y,w,h} in image pixel coords)
        if boxes is not None:
            try:
                raw = await boxes.read()
                data = json.loads(raw.decode("utf-8"))
                if isinstance(data, list):
                    for item in data:
                        x = int(item.get("x", 0))
                        y = int(item.get("y", 0))
                        bw = int(item.get("w", 0))
                        bh = int(item.get("h", 0))
                        if bw > 0 and bh > 0:
                            xi, yi, wi, hi = _expand_box(x, y, bw, bh, 1.0, w, h)
                            _apply_blur(img, (xi, yi, wi, hi), method=method, ksize=blur_strength)
            except Exception:
                # Ignore malformed boxes input to avoid breaking processing
                pass

        # Encode as PNG
        ok, buf = cv2.imencode('.png', img)
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode image")
        
        # Save to database
        processing_time = time.time() - start_time
        history = ProcessingHistory(
            filename=file.filename or "unknown",
            file_size=len(content),
            method=method,
            blur_strength=blur_strength,
            expand=expand,
            faces_detected=len(faces),
            text_detected=HAS_OCR,
            processing_time=processing_time
        )
        db.add(history)
        db.commit()
        
        return Response(content=buf.tobytes(), media_type="image/png")

    except HTTPException:
        raise
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
