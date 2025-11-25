import yaml
import torch
from pathlib import Path
from train import Trainer


class EnsembleTrainer:
    def __init__(self, config_path='config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.num_models = self.config['model']['num_ensemble_models']
    
    def train_ensemble(self):
        """Train multiple models for ensemble"""
        print(f"Training ensemble of {self.num_models} models...")
        
        for model_idx in range(self.num_models):
            print(f"\n{'='*60}")
            print(f"Training Model {model_idx + 1}/{self.num_models}")
            print(f"{'='*60}\n")
            
            # Create separate checkpoint directory for each model
            checkpoint_dir = Path(self.config['paths']['checkpoint_dir']) / f'model_{model_idx}'
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            
            # Update config for this model
            temp_config = self.config.copy()
            temp_config['paths']['checkpoint_dir'] = str(checkpoint_dir)
            temp_config['paths']['tensorboard_dir'] = f"{self.config['paths']['tensorboard_dir']}/model_{model_idx}"
            
            # Save temporary config
            temp_config_path = f'config_model_{model_idx}.yaml'
            with open(temp_config_path, 'w') as f:
                yaml.dump(temp_config, f)
            
            # Train model
            trainer = Trainer(config_path=temp_config_path)
            
            # Use different random seed for each model
            torch.manual_seed(42 + model_idx)
            
            trainer.train()
            
            # Cleanup temporary config
            Path(temp_config_path).unlink()
        
        print(f"\n{'='*60}")
        print(f"Ensemble training complete!")
        print(f"{'='*60}")


if __name__ == "__main__":
    ensemble_trainer = EnsembleTrainer()
    ensemble_trainer.train_ensemble()