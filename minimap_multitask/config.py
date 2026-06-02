"""
Dataclasses de configuração do treino.

Versão enxuta de:
  minimap-signatures-trainer/src/minimap_multitask/config.py

Por que isso existe aqui?
O best_model.pt foi salvo com torch.save guardando, além dos pesos, um objeto
AppConfig pickleado (a config usada no treino). Para o torch.load conseguir
desempacotar o checkpoint, essas classes precisam ser importáveis pelo MESMO
caminho de módulo do treino: "minimap_multitask.config".

Mantemos só as dataclasses (sem o load_config baseado em yaml), porque o
back-end nunca lê YAML, só precisa que o unpickle encontre os tipos.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PathsConfig:
    dataset_root: str
    catalog_csv: str
    output_dir: str


@dataclass
class DataConfig:
    image_column: str = "image"
    target_columns: list[str] = field(default_factory=lambda: ["author", "project", "type"])
    optional_meta_columns: list[str] = field(default_factory=lambda: ["file_path", "file_name"])
    image_size: int = 128
    channels: int = 1
    allow_resize_during_training: bool = True
    drop_invalid_images_before_training: bool = True
    recursive_search_for_missing_images: bool = False
    validate_image_content_before_training: bool = True
    save_invalid_image_report: bool = True


@dataclass
class SplitConfig:
    train_size: float = 0.70
    val_size: float = 0.15
    test_size: float = 0.15
    random_state: int = 42
    stratify_by: list[str] = field(default_factory=lambda: ["author", "project", "type"])
    rare_strata_min_count: int = 2


@dataclass
class TrainingConfig:
    epochs: int = 30
    batch_size: int = 256
    num_workers: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.30
    use_amp: bool = True
    use_class_weights: bool = False
    early_stopping_patience: int = 6
    save_every_epoch: bool = False
    seed: int = 42


@dataclass
class ModelConfig:
    embedding_dim: int = 256


@dataclass
class EvaluationConfig:
    min_group_support_for_meta_metrics: int = 30
    confusion_matrix_top_n: int = 30
    save_predictions_csv: bool = True


@dataclass
class AppConfig:
    paths: PathsConfig
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    @property
    def dataset_root_path(self) -> Path:
        return Path(self.paths.dataset_root).expanduser().resolve()

    @property
    def catalog_csv_path(self) -> Path:
        return Path(self.paths.catalog_csv).expanduser().resolve()

    @property
    def output_dir_path(self) -> Path:
        return Path(self.paths.output_dir).expanduser().resolve()
