"""
Carregador e executor do modelo PyTorch multitask.

Inspirado em minimap-signatures-trainer/src/minimap_multitask/inference.py,
mas enxuto: recebe a imagem já como objeto PIL (não um caminho de arquivo),
porque no back-end a imagem chega via base64 no corpo da requisição.

Responsabilidades:
  - carregar best_model.pt + label_encoders.json
  - reconstruir a MultiTaskMinimapCNN com os hiperparâmetros do checkpoint
  - pré-processar a imagem EXATAMENTE como no treino: (x - 0.5) / 0.5
  - rodar inferência e devolver top-k por target (author, project, type)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from minimap_multitask.model import MultiTaskMinimapCNN


def _safe_torch_load(path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    """
    O checkpoint contém objetos pickleados (AppConfig, optimizer state), então
    precisamos de weights_only=False. Em versões antigas do torch esse argumento
    não existe, por isso o fallback.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


class MinimapPredictor:
    def __init__(
        self,
        model: MultiTaskMinimapCNN,
        classes_by_target: dict[str, list[str]],
        image_size: int,
        device: torch.device,
    ):
        self.model = model.to(device).eval()
        self.classes_by_target = classes_by_target
        self.image_size = image_size
        self.device = device

    @classmethod
    def from_artifacts(
        cls,
        checkpoint_path: str | Path,
        label_encoders_path: str | Path,
        device: str | None = None,
    ) -> "MinimapPredictor":
        checkpoint_path = Path(checkpoint_path)
        label_encoders_path = Path(label_encoders_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint não encontrado: {checkpoint_path}")
        if not label_encoders_path.exists():
            raise FileNotFoundError(f"Label encoders não encontrados: {label_encoders_path}")

        resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = _safe_torch_load(checkpoint_path, map_location=str(resolved_device))

        with label_encoders_path.open("r", encoding="utf-8") as f:
            encoders_raw = json.load(f)
        classes_by_target = encoders_raw["classes"]

        model = MultiTaskMinimapCNN(
            num_classes=checkpoint["num_classes"],
            embedding_dim=checkpoint.get("embedding_dim", 256),
            dropout=checkpoint.get("dropout", 0.0),
            in_channels=checkpoint.get("channels", 1),
        )
        model.load_state_dict(checkpoint["model_state_dict"])

        image_size = checkpoint.get("image_size", 128)
        return cls(model, classes_by_target, image_size, resolved_device)

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        """Mesma transformação do treino (transforms.MinimapTransform)."""
        if image.mode != "L":
            image = image.convert("L")

        if image.size != (self.image_size, self.image_size):
            image = image.resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            )

        array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).unsqueeze(0)  # (1, H, W)
        tensor = (tensor - 0.5) / 0.5                  # normaliza para [-1, 1]
        return tensor.unsqueeze(0).to(self.device)     # (1, 1, H, W)

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k: int = 3) -> dict[str, list[dict[str, Any]]]:
        tensor = self._preprocess(image)
        outputs = self.model(tensor)

        result: dict[str, list[dict[str, Any]]] = {}
        for target, logits in outputs.items():
            probs = torch.softmax(logits, dim=1).squeeze(0)
            k = min(top_k, probs.numel())
            values, indices = torch.topk(probs, k=k)

            classes = self.classes_by_target[target]
            result[target] = [
                {"class": classes[int(idx)], "confidence": round(float(prob), 4)}
                for idx, prob in zip(indices.cpu().numpy(), values.cpu().numpy())
            ]
        return result
