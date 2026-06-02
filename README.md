# MinimapSignatures — PyTorch Backend

Minimal FastAPI service that exposes the multitask convolutional model trained
in the `minimap-signatures-trainer` repository. The service receives a source
code minimap (a 128x128 grayscale PNG) and returns, in a single forward pass,
ranked predictions for three targets: programming language (`type`), source
project (`project`), and author (`author`). A fourth target, `quality`, is
returned as a placeholder because no model has been trained for it yet.

This component is part of the MinimapSignatures ecosystem
(https://github.com/minimap-project). The visual signature concept and the
training pipeline are documented in the `minimap-signatures-trainer` repository;
the IDE clients that produce minimaps and consume this API live in the
`intellij-plugin` and `vscode-plugin` repositories.

## Position in the ecosystem

```
intellij-plugin  ─┐
                  ├─► (HTTP, JSON, base64 PNG) ─► back-end-pytorch ─► best_model.pt
vscode-plugin    ─┘                                   (this repo)
```

The IDE plugins render a minimap from the active source file, encode it as a
base64 PNG, and send it to this backend. The encoding used by the plugins must
match the encoding used to generate the training dataset; otherwise the model
receives out-of-distribution images and predictions degrade.

## Repository layout

```
back-end-pytorch/
├── main.py                  # FastAPI application and HTTP contract
├── predictor.py             # checkpoint loading and inference
├── mock_data.py             # placeholder predictions for the quality target
├── requirements.txt         # Python dependencies
├── .env.example             # template for the required environment variables
├── minimap_multitask/       # minimal vendored package from the trainer
│   ├── __init__.py
│   ├── model.py             #   network architecture (copied verbatim)
│   └── config.py            #   config dataclasses (required to unpickle the checkpoint)
└── model/multitask/
    ├── best_model.pt        # trained checkpoint
    └── label_encoders.json  # class index to label mapping
```

### Why `model.py` and `config.py` are vendored

`best_model.pt` is a `torch.save` checkpoint that stores not only the model
weights but also pickled Python objects (the training configuration and the
optimizer state). To deserialize it, `torch.load` must be able to import the
same classes under the same module path used during training
(`minimap_multitask.*`). Only the two modules strictly required for loading and
reconstructing the network are copied here, which avoids pulling in the full
training stack (pandas, scikit-learn, PyYAML, matplotlib).

The files are intentionally identical to their counterparts in
`minimap-signatures-trainer/src/minimap_multitask/`. If the architecture in the
trainer changes, update `model.py` here accordingly.

## Requirements

- Python 3.10 or newer.
- The dependencies listed in `requirements.txt` (FastAPI, Uvicorn, Pydantic,
  Pillow, NumPy, PyTorch, python-dotenv).
- CPU is sufficient for inference. A GPU is used automatically if available.

## Setup

Clone the repository and create an isolated environment from the project root:

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create the environment file from the provided template and set the API key:

```bash
cp .env.example .env
```

Edit `.env` and set `API_KEY` to any non-empty string. Every request to the
analysis endpoint must send this value in the `X-Api-Key` header.

## Running

```bash
uvicorn main:app --reload
```

The service listens on `http://127.0.0.1:8000`. Interactive documentation is
available at `http://127.0.0.1:8000/docs`. A health check is exposed at the root
path:

```
GET /  ->  {"status": "online", "engine": "pytorch-multitask"}
```

## API contract

```
POST /api/v1/analyze/image
Header: X-Api-Key: <value from .env>
Content-Type: application/json
```

Request body:

```json
{
  "project": "string identifier of the source project",
  "hash": "client-side identifier of the file or image",
  "image": "base64-encoded 128x128 grayscale PNG"
}
```

Response body:

```json
{
  "hash": "echoed back from the request",
  "predict": [
    {"target": "type",    "predictions": [{"class": "java", "confidence": 0.98}]},
    {"target": "project", "predictions": [{"class": "elasticsearch", "confidence": 0.81}]},
    {"target": "author",  "predictions": [{"class": "...", "confidence": 0.42}]},
    {"target": "quality", "predictions": [{"class": "good", "confidence": 0.40}]}
  ]
}
```

Each `predictions` array contains the top three classes for the target, sorted
by descending confidence. The `type`, `project`, and `author` targets are
produced by the trained model; `quality` is a placeholder until a model is
trained for it.

The request validates that the decoded image is exactly 128x128. Non-square or
differently sized images are rejected with HTTP 400. A missing or incorrect
`X-Api-Key` header is rejected with HTTP 403.

## Configuration reference

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `API_KEY` | yes | none | Shared secret expected in the `X-Api-Key` header. |
| `MODEL_CHECKPOINT` | no | `model/multitask/best_model.pt` | Path to the trained checkpoint. |
| `MODEL_LABELS` | no | `model/multitask/label_encoders.json` | Path to the class mapping. |

## Input encoding

The model is sensitive to how the minimap is generated. Each source character
maps to one grayscale pixel using the same rule applied when the training
dataset was produced:

| Character class | ASCII range | Pixel value |
| --- | --- | --- |
| Control characters | below 32 | 0 |
| Digits | 48 to 57 | 53 |
| Uppercase letters | 65 to 90 | 77 |
| Lowercase letters | 97 to 122 | 109 |
| Everything else (space, punctuation, symbols) | remaining | raw ASCII value |

In addition, the dataset images use a fixed eight-pixel top and left padding:
the source content starts at pixel (8, 8) rather than (0, 0). Clients that
generate minimaps must reproduce both the pixel mapping and the padding to keep
inputs in distribution.

## Exporting to ONNX

The companion repository `back-end` runs the same model through ONNX Runtime
instead of PyTorch, which removes the heavy PyTorch dependency from production.
The ONNX artifact is generated from this repository's checkpoint with:

```bash
python export_onnx.py
```

This produces `model/multitask/best_model.onnx`. Because the network returns a
dictionary of per-target logits, the export wraps the model so it emits a fixed
tuple of outputs (`author`, `project`, `type`); that order must match the output
handling on the ONNX backend. The export-only dependencies (`onnx`,
`onnxscript`) are listed at the end of `requirements.txt` and are not required
to run the service itself.

## Notes

- The trained checkpoint (`model/multitask/best_model.pt`) is committed so the
  service runs without external downloads.
- The `.env` file holds a secret and is not committed; use `.env.example` as the
  template.
