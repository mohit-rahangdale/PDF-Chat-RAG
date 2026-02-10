import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional


class ExperimentTracker:
    """Simple experiment tracker that logs to JSON metadata."""
    
    def __init__(self, experiment_name: str, output_dir: str = 'experiments'):
        self.experiment_name = experiment_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Create a timestamped run dir
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.run_dir = self.output_dir / f"{experiment_name}_{timestamp}"
        self.run_dir.mkdir(exist_ok=True)
        
        self.metadata = {
            'name': experiment_name,
            'created': datetime.now().isoformat(),
            'metrics': {},
            'artifacts': {}
        }
    
    def log_metric(self, key: str, value: float, step: Optional[int] = None):
        """Log a scalar metric."""
        if key not in self.metadata['metrics']:
            self.metadata['metrics'][key] = []
        self.metadata['metrics'][key].append({'step': step, 'value': value})
    
    def log_artifact(self, artifact_type: str, path: str):
        """Log an artifact location (model, embedding, etc)."""
        self.metadata['artifacts'][artifact_type] = path
    
    def save(self):
        """Save metadata to JSON."""
        meta_path = self.run_dir / 'metadata.json'
        with open(meta_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)
        print(f"Experiment logged to {meta_path}")
    
    def get_run_dir(self) -> Path:
        """Return the run directory path."""
        return self.run_dir
