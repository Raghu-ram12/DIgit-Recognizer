from contextlib import asynccontextmanager
from pathlib import Path
import io
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import numpy as np
import onnxruntime as ort

ort_session = None
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model.onnx"

@asynccontextmanager
async def lifespan(app: FastAPI):
    global ort_session
    ort_session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"],
    )
    yield
    ort_session = None


app = FastAPI(lifespan=lifespan)

# Allow frontend apps (e.g., HTML canvas or React) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def preprocess(img: Image.Image) -> np.ndarray | None:
    img = img.convert("L")
    ys, xs = np.nonzero(np.array(img) > 30)
    if len(xs) == 0:
        return None

    digit = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    scale = 20 / max(digit.size)
    w, h = (max(1, round(s * scale)) for s in digit.size)
    digit = digit.resize((w, h), Image.LANCZOS)

    d = np.array(digit, dtype=float)
    yy, xx = np.indices(d.shape)
    cx, cy = (xx * d).sum() / d.sum(), (yy * d).sum() / d.sum()

    final = Image.new("L", (28, 28), 0)
    final.paste(digit, (round(14 - cx), round(14 - cy)))

    x = np.array(final, dtype=np.float32) / 255.0
    x = (x - 0.1307) / 0.3081
    return x.reshape(1, 1, 28, 28).astype(np.float32)


@app.get("/api")
def home():
    return {"health": "ok"}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    x = preprocess(Image.open(io.BytesIO(await file.read())))
    if x is None:
        return {"digit": None, "confidence": 0.0}

    logits = ort_session.run(["output"], {"input": x})[0][0]

    exp_logits = np.exp(logits - np.max(logits))
    p = exp_logits / np.sum(exp_logits)

    return {
        "digit": int(np.argmax(p)),
        "confidence": float(np.max(p)),
    }
