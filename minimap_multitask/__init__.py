"""
Pacote mínimo "vendorizado" do projeto minimap-signatures-trainer.

Só contém o que o back-end precisa pra:
  1. desempacotar o checkpoint best_model.pt (config.py)
  2. reconstruir a rede neural (model.py)

A fonte original (treino completo, métricas, datasets) fica em:
  minimap-signatures-trainer/src/minimap_multitask/
"""

__version__ = "0.1.0"
