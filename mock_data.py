"""
Mock para o target `quality`.

O modelo multitask prevê author, project e type de verdade. `quality` ainda não
tem modelo treinado (não existe rotulagem pra isso), então devolvemos um mock
com o mesmo formato da resposta real pra não quebrar o contrato dos plugins.
"""
import random

QUALITIES = ["good", "moderate", "poor"]


def mock_predictions(target: str) -> dict:
    names = random.sample(QUALITIES, 3)

    valores = [random.random() for _ in range(3)]
    total = sum(valores)
    confiancas = [round(v / total, 4) for v in valores]

    return {
        "target": target,
        "predictions": [
            {"class": names[0], "confidence": confiancas[0]},
            {"class": names[1], "confidence": confiancas[1]},
            {"class": names[2], "confidence": confiancas[2]},
        ],
    }
