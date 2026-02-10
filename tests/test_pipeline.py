import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config, ExperimentConfig, TrainConfig, EmbedConfig, save_config
from src.metrics import ExperimentTracker


def test_config_load():
    """Test loading a baseline config."""
    cfg = load_config('configs/baseline.yaml')
    assert cfg.name == 'baseline_experiment'
    assert cfg.train.epochs == 1
    assert cfg.embed.model_name == 'all-MiniLM-L6-v2'


def test_config_save_and_load():
    """Test saving and loading configs."""
    original = ExperimentConfig(
        name='test',
        train=TrainConfig(epochs=2, batch_size=64),
        embed=EmbedConfig(model_name='test-model')
    )
    path = '/tmp/test_config.yaml'
    save_config(original, path)
    loaded = load_config(path)
    assert loaded.name == original.name
    assert loaded.train.epochs == original.train.epochs
    Path(path).unlink()


def test_experiment_tracker():
    """Test experiment tracking."""
    tracker = ExperimentTracker('test_exp', '/tmp')
    tracker.log_metric('loss', 0.5, step=0)
    tracker.log_metric('loss', 0.3, step=1)
    tracker.log_artifact('model', 'models/test.pt')
    tracker.save()
    
    # Check that metadata file was created
    assert (tracker.run_dir / 'metadata.json').exists()
