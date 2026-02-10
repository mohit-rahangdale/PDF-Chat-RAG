import argparse
import sys
from pathlib import Path
from src.config import load_config, ExperimentConfig
from src.metrics import ExperimentTracker
from src.train import train
from src.embed import build_index
import torch


class ExperimentRunner:
    """Orchestrates an end-to-end ML experiment: train + embed."""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.tracker = ExperimentTracker(config.name)
    
    def run(self):
        """Execute the full pipeline."""
        print(f"Starting experiment: {self.config.name}")
        print(f"Run directory: {self.tracker.run_dir}")
        
        # Step 1: Train
        print("\n[Step 1/2] Training model...")
        try:
            self._run_training()
            self.tracker.log_artifact('model', self.config.train.output_path)
        except Exception as e:
            print(f"Training failed: {e}")
            return False
        
        # Step 2: Build embeddings
        print("\n[Step 2/2] Building embeddings index...")
        try:
            self._run_embedding()
            self.tracker.log_artifact('embeddings', self.config.embed.index_path)
        except Exception as e:
            print(f"Embedding failed: {e}")
            return False
        
        self.tracker.save()
        print(f"\nExperiment completed successfully!")
        return True
    
    def _run_training(self):
        """Run training with config."""
        # Convert ExperimentConfig to argparse-like object for train()
        class Args:
            epochs = self.config.train.epochs
            batch_size = self.config.train.batch_size
            out = self.config.train.output_path
        
        train(Args())
    
    def _run_embedding(self):
        """Run embedding with config."""
        class Args:
            docs_dir = self.config.embed.docs_dir
            index_path = self.config.embed.index_path
        
        build_index(Args().docs_dir, Args().index_path, self.config.embed.model_name)


def main():
    parser = argparse.ArgumentParser(description='Run a full ML experiment')
    parser.add_argument('--config', type=str, required=True, help='Path to experiment config YAML')
    args = parser.parse_args()
    
    if not Path(args.config).exists():
        print(f"Config file not found: {args.config}")
        sys.exit(1)
    
    cfg = load_config(args.config)
    runner = ExperimentRunner(cfg)
    success = runner.run()
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
