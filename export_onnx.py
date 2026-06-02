"""
Exporta o modelo PyTorch multitask (best_model.pt) para ONNX.

Por que precisa de um wrapper?
O MultiTaskMinimapCNN.forward devolve um dict {target: logits}. O exportador ONNX
não lida bem com dict de saída, então embrulhamos o modelo num módulo que devolve
uma TUPLA numa ordem fixa. Essa ordem é registrada em OUTPUT_ORDER e precisa ser a
mesma usada pelo back-end ONNX ao mapear as saídas de volta pros targets.

Uso:
    venv/bin/python export_onnx.py

Gera:
    model/multitask/best_model.onnx
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from minimap_multitask.model import MultiTaskMinimapCNN
from predictor import _safe_torch_load

CHECKPOINT = "model/multitask/best_model.pt"
OUTPUT_ONNX = "model/multitask/best_model.onnx"

# Ordem em que as saídas saem do ONNX. É a mesma ordem de model.target_names
# (a ordem das chaves de num_classes no checkpoint).
OUTPUT_ORDER = ["author", "project", "type"]


class OnnxWrapper(nn.Module):
    """Embrulha o modelo multitask pra devolver uma tupla em vez de dict."""

    def __init__(self, model: MultiTaskMinimapCNN, output_order: list[str]):
        super().__init__()
        self.model = model
        self.output_order = output_order

    def forward(self, x: torch.Tensor):
        out = self.model(x)
        return tuple(out[target] for target in self.output_order)


def main() -> None:
    checkpoint = _safe_torch_load(CHECKPOINT)

    # Confirma que OUTPUT_ORDER bate com a ordem real do checkpoint.
    real_order = list(checkpoint["num_classes"].keys())
    if real_order != OUTPUT_ORDER:
        raise SystemExit(
            f"OUTPUT_ORDER {OUTPUT_ORDER} != ordem do checkpoint {real_order}. "
            "Ajuste OUTPUT_ORDER."
        )

    model = MultiTaskMinimapCNN(
        num_classes=checkpoint["num_classes"],
        embedding_dim=checkpoint.get("embedding_dim", 256),
        dropout=checkpoint.get("dropout", 0.0),
        in_channels=checkpoint.get("channels", 1),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    wrapper = OnnxWrapper(model, OUTPUT_ORDER).eval()

    image_size = checkpoint.get("image_size", 128)
    channels = checkpoint.get("channels", 1)
    dummy = torch.randn(1, channels, image_size, image_size)

    Path(OUTPUT_ONNX).parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        wrapper,
        dummy,
        OUTPUT_ONNX,
        input_names=["input"],
        output_names=OUTPUT_ORDER,
        dynamic_axes={
            "input": {0: "batch"},
            **{target: {0: "batch"} for target in OUTPUT_ORDER},
        },
        opset_version=17,
    )

    print(f"ONNX exportado: {OUTPUT_ONNX}")
    print(f"Ordem das saídas: {OUTPUT_ORDER}")


if __name__ == "__main__":
    main()
