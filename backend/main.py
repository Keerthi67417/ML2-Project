from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
from PIL import Image
import io
from scipy import ndimage

app = FastAPI()

# Allow CORS for the React frontend
origins = [
    "http://localhost:3000",
    "http://localhost:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained model
model = joblib.load("knn_model.joblib")

def preprocess_image(contents: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(contents)).convert('RGBA')
    bg = Image.new('RGBA', img.size, (255, 255, 255, 255))
    img = Image.alpha_composite(bg, img).convert('L')

    arr = np.array(img).astype(np.uint8)
    # Invert to get white digit on black background
    arr = 255 - arr

    # Normalize to [0,1]
    arr = arr / 255.0

    # Threshold to find bounding box
    thresh = 0.1
    mask = arr > thresh
    coords = np.argwhere(mask)
    if coords.size == 0:
        return np.zeros((28 * 28,), dtype=np.float32)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    cropped = arr[y0:y1, x0:x1]

    # Resize longest side to 20, keep aspect
    h, w = cropped.shape
    if h > w:
        new_h = 20
        new_w = int(w * (20 / h))
        new_w = max(1, new_w)
    else:
        new_w = 20
        new_h = int(h * (20 / w))
        new_h = max(1, new_h)
    resized = np.array(Image.fromarray((cropped * 255).astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)) / 255.0

    # Pad to 28x28 centered
    canvas = np.zeros((28, 28), dtype=np.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized

    # Center by center of mass
    cy, cx = ndimage.center_of_mass(canvas)
    if np.isnan(cy) or np.isnan(cx):
        return canvas.flatten()
    shift_y = int(round(14 - cy))
    shift_x = int(round(14 - cx))
    centered = ndimage.shift(canvas, shift=(shift_y, shift_x), mode='constant', cval=0.0)

    return centered.flatten().astype(np.float32)


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    vec = preprocess_image(contents).reshape(1, -1)
    prediction = model.predict(vec)
    # Optional: probability/confidence (if model supports it)
    try:
        proba = model.predict_proba(vec)
        confidence = float(np.max(proba))
    except Exception:
        confidence = None
    return {"prediction": int(prediction[0]), "confidence": confidence}


@app.get("/")
async def root():
    return {"status": "ok", "message": "API is running. Use POST /predict/"}

@app.get("/health")
async def health():
    return {"status": "ok"}