"""
Back-end PyTorch — versão mínima para testar o modelo multitask do professor.

Diferença pro back-end original (ONNX):
  - aqui o modelo .pt prevê author, project e type de uma vez só (1 forward).
  - normalização correta do treino: (x - 0.5) / 0.5.
  - quality continua mock (não há modelo treinado pra isso ainda).

Contrato mantido idêntico ao original, pros plugins funcionarem sem alteração:
  POST /api/v1/analyze/image
  Header: X-Api-Key
  Body:  {project, hash, image(base64 PNG 128x128)}
  Resp:  {hash, predict: [{target, predictions: [{class, confidence}]}]}
"""
import base64
import io
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from PIL import Image
from pydantic import BaseModel

from mock_data import mock_predictions
from predictor import MinimapPredictor

load_dotenv()

API_KEY = os.environ.get("API_KEY")

# Artefatos do modelo. Por padrão lê de model/multitask/, mas dá pra apontar
# direto pra pasta assets/ via variáveis de ambiente (útil em teste local).
CHECKPOINT_PATH = os.environ.get("MODEL_CHECKPOINT", "model/multitask/best_model.pt")
LABEL_ENCODERS_PATH = os.environ.get("MODEL_LABELS", "model/multitask/label_encoders.json")

# Ordem em que os targets aparecem na resposta (mantém compatibilidade visual
# com o que os plugins já exibiam).
RESPONSE_TARGET_ORDER = ["type", "project", "author", "quality"]

ml = {}


def verify_api_key(x_api_key: str = Header()):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Token inválido")


class ImageRequest(BaseModel):
    project: str
    hash: str
    image: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml["predictor"] = MinimapPredictor.from_artifacts(
        checkpoint_path=CHECKPOINT_PATH,
        label_encoders_path=LABEL_ENCODERS_PATH,
    )
    yield
    ml.clear()


app = FastAPI(title="Minimap Back-end (PyTorch)", lifespan=lifespan)


def _decode_image(image_b64: str) -> Image.Image:
    try:
        image_bytes = base64.b64decode(image_b64)
    except Exception:
        raise HTTPException(status_code=400, detail="Base64 inválido")

    img = Image.open(io.BytesIO(image_bytes))
    if img.size != (128, 128):
        raise HTTPException(status_code=400, detail="Imagem deve ser 128x128")
    return img


def _build_response(req_hash: str, model_result: dict) -> dict:
    """
    Junta as predições reais do modelo (type, project, author) com o mock de
    quality e ordena os targets no formato que os plugins esperam.
    """
    by_target = {
        target: {"target": target, "predictions": preds}
        for target, preds in model_result.items()
    }
    by_target["quality"] = mock_predictions("quality")

    predict = [by_target[t] for t in RESPONSE_TARGET_ORDER if t in by_target]
    return {"hash": req_hash, "predict": predict}


@app.get("/")
def home():
    return {"status": "online", "engine": "pytorch-multitask"}


@app.post("/api/v1/analyze/image")
def analyze_minimap_image(request: ImageRequest, _=Depends(verify_api_key)):
    img = _decode_image(request.image)
    model_result = ml["predictor"].predict(img, top_k=3)
    return _build_response(request.hash, model_result)


# Alias mais curto, caso queira testar com /analyze diretamente.
@app.post("/analyze")
def analyze_alias(request: ImageRequest, _=Depends(verify_api_key)):
    return analyze_minimap_image(request)
