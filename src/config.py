import yaml
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any


@dataclass
class TrainConfig:
    """Training configuration."""
    epochs: int = 1
    batch_size: int = 128
    lr: float = 1e-3
    output_path: str = 'models/mnist_cnn.pt'


@dataclass
class EmbedConfig:
    """Embedding configuration."""
    docs_dir: str = 'data/docs'
    index_path: str = 'models/faiss.index'
    model_name: str = 'all-MiniLM-L6-v2'


@dataclass
class ExperimentConfig:
    """Full experiment configuration."""
    name: str = 'default'
    train: TrainConfig = None
    embed: EmbedConfig = None
    
    def __post_init__(self):
        if self.train is None:
            self.train = TrainConfig()
        if self.embed is None:
            self.embed = EmbedConfig()


def load_config(config_path: str) -> ExperimentConfig:
    """Load experiment config from YAML."""
    with open(config_path, 'r') as f:
        data = yaml.safe_load(f)
    
    train_cfg = TrainConfig(**data.get('train', {}))
    embed_cfg = EmbedConfig(**data.get('embed', {}))
    return ExperimentConfig(
        name=data.get('name', 'default'),
        train=train_cfg,
        embed=embed_cfg
    )


def save_config(cfg: ExperimentConfig, path: str):
    """Save experiment config to YAML."""
    data = {
        'name': cfg.name,
        'train': asdict(cfg.train),
        'embed': asdict(cfg.embed),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False)
