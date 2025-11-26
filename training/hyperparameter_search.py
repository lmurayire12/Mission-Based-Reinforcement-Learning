"""
Hyperparameter Search Script using Optuna
Runs 10+ experiments per algorithm with different hyperparameter combinations
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import json
from datetime import datetime
import numpy as np
from typing import Dict, Any

# Import trainers
from training.dqn_training import DQNTrainer
from training.reinforce_training import REINFORCETrainer
from training.pg_training import PolicyGradientTrainer


class HyperparameterSearch:
    """Hyperparameter search using Optuna for all algorithms."""
    
    def __init__(self, algorithm: str, n_trials: int = 10):
        """
        Initialize hyperparameter search.
        
        Args:
            algorithm: One of 'dqn', 'reinforce', 'ppo', 'a2c'
            n_trials: Number of trials to run
        """
        assert algorithm in ['dqn', 'reinforce', 'ppo', 'a2c'], \
            "Algorithm must be one of: dqn, reinforce, ppo, a2c"
        
        self.algorithm = algorithm
        self.n_trials = n_trials
        
        # Results storage
        self.results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                                       'results', 'hyperparameter_search')
        os.makedirs(self.results_dir, exist_ok=True)
        
        self.study_name = f"{algorithm}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.study_path = os.path.join(self.results_dir, f"{self.study_name}.json")
        
        print(f"\nHyperparameter Search initialized")
        print(f"  Algorithm: {algorithm}")
        print(f"  Number of trials: {n_trials}")
        print(f"  Study name: {self.study_name}")
    
    def objective_dqn(self, trial: optuna.Trial) -> float:
        """Objective function for DQN hyperparameter optimization."""
        # Sample hyperparameters
        config = {
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
            'buffer_size': trial.suggest_categorical('buffer_size', [50000, 100000, 200000]),
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128]),
            'gamma': trial.suggest_float('gamma', 0.95, 0.999),
            'tau': trial.suggest_float('tau', 0.001, 1.0, log=True),
            'target_update_interval': trial.suggest_categorical('target_update_interval', [500, 1000, 2000]),
            'exploration_fraction': trial.suggest_float('exploration_fraction', 0.1, 0.5),
            'exploration_final_eps': trial.suggest_float('exploration_final_eps', 0.01, 0.1),
            'network_arch': trial.suggest_categorical('network_arch', 
                                                     [[128, 128], [256, 256], [256, 128]]),
            'learning_starts': 1000,
            'train_freq': 4,
            'gradient_steps': 1,
            'exploration_initial_eps': 1.0,
            'total_timesteps': 100000,  # Reduced for faster search
            'eval_freq': 10000,
            'checkpoint_freq': 50000
        }
        
        # Train model
        trainer = DQNTrainer(config)
        model, model_path = trainer.train()
        
        # Evaluate
        results = trainer.evaluate(model_path, n_episodes=5)
        
        # Store model path in trial attributes
        trial.set_user_attr('model_path', model_path)
        trial.set_user_attr('mean_reward', results['mean_reward'])
        trial.set_user_attr('std_reward', results['std_reward'])
        
        return results['mean_reward']
    
    def objective_reinforce(self, trial: optuna.Trial) -> float:
        """Objective function for REINFORCE hyperparameter optimization."""
        config = {
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
            'gamma': trial.suggest_float('gamma', 0.95, 0.999),
            'network_arch': trial.suggest_categorical('network_arch', 
                                                     [[128, 128], [256, 256], [256, 128]]),
            'normalize_returns': trial.suggest_categorical('normalize_returns', [True, False]),
            'grad_clip': trial.suggest_float('grad_clip', 0.5, 2.0),
            'total_episodes': 500,  # Reduced for faster search
            'log_freq': 50,
            'checkpoint_freq': 200
        }
        
        trainer = REINFORCETrainer(config)
        policy, model_path = trainer.train()
        
        results = trainer.evaluate(model_path, n_episodes=5)
        
        # Store model path in trial attributes
        trial.set_user_attr('model_path', model_path)
        trial.set_user_attr('mean_reward', results['mean_reward'])
        trial.set_user_attr('std_reward', results['std_reward'])
        
        return results['mean_reward']
    
    def objective_ppo(self, trial: optuna.Trial) -> float:
        """Objective function for PPO hyperparameter optimization."""
        config = {
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
            'n_steps': trial.suggest_categorical('n_steps', [512, 1024, 2048]),
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128]),
            'n_epochs': trial.suggest_int('n_epochs', 3, 15),
            'gamma': trial.suggest_float('gamma', 0.95, 0.999),
            'gae_lambda': trial.suggest_float('gae_lambda', 0.9, 0.99),
            'clip_range': trial.suggest_float('clip_range', 0.1, 0.3),
            'ent_coef': trial.suggest_float('ent_coef', 0.0, 0.1),
            'vf_coef': trial.suggest_float('vf_coef', 0.3, 0.7),
            'max_grad_norm': trial.suggest_float('max_grad_norm', 0.3, 1.0),
            'network_arch': trial.suggest_categorical('network_arch', 
                                                     [[128, 128], [256, 256], [256, 128]]),
            'clip_range_vf': None,
            'n_envs': 4,
            'total_timesteps': 100000,  # Reduced for faster search
            'eval_freq': 10000,
            'checkpoint_freq': 50000
        }
        
        trainer = PolicyGradientTrainer('ppo', config)
        model, model_path = trainer.train()
        
        results = trainer.evaluate(model_path, n_episodes=5)
        
        # Store model path in trial attributes
        trial.set_user_attr('model_path', model_path)
        trial.set_user_attr('mean_reward', results['mean_reward'])
        trial.set_user_attr('std_reward', results['std_reward'])
        
        return results['mean_reward']
    
    def objective_a2c(self, trial: optuna.Trial) -> float:
        """Objective function for A2C hyperparameter optimization."""
        config = {
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
            'n_steps': trial.suggest_categorical('n_steps', [5, 10, 20]),
            'gamma': trial.suggest_float('gamma', 0.95, 0.999),
            'gae_lambda': trial.suggest_float('gae_lambda', 0.9, 1.0),
            'ent_coef': trial.suggest_float('ent_coef', 0.0, 0.1),
            'vf_coef': trial.suggest_float('vf_coef', 0.3, 0.7),
            'max_grad_norm': trial.suggest_float('max_grad_norm', 0.3, 1.0),
            'network_arch': trial.suggest_categorical('network_arch', 
                                                     [[128, 128], [256, 256], [256, 128]]),
            'rms_prop_eps': 1e-5,
            'use_rms_prop': True,
            'n_envs': 4,
            'total_timesteps': 100000,  # Reduced for faster search
            'eval_freq': 10000,
            'checkpoint_freq': 50000
        }
        
        trainer = PolicyGradientTrainer('a2c', config)
        model, model_path = trainer.train()
        
        results = trainer.evaluate(model_path, n_episodes=5)
        
        # Store model path in trial attributes
        trial.set_user_attr('model_path', model_path)
        trial.set_user_attr('mean_reward', results['mean_reward'])
        trial.set_user_attr('std_reward', results['std_reward'])
        
        return results['mean_reward']
    
    def run_search(self):
        """Run hyperparameter search."""
        print("\n" + "=" * 70)
        print(f"STARTING HYPERPARAMETER SEARCH FOR {self.algorithm.upper()}")
        print("=" * 70)
        
        # Select objective function
        objective_funcs = {
            'dqn': self.objective_dqn,
            'reinforce': self.objective_reinforce,
            'ppo': self.objective_ppo,
            'a2c': self.objective_a2c
        }
        
        objective = objective_funcs[self.algorithm]
        
        # Create study
        study = optuna.create_study(
            direction='maximize',
            sampler=TPESampler(seed=42),
            pruner=MedianPruner(n_startup_trials=3, n_warmup_steps=5)
        )
        
        # Run optimization
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=True)
        
        # Results
        print("\n" + "=" * 70)
        print("HYPERPARAMETER SEARCH COMPLETED")
        print("=" * 70)
        print(f"\nBest trial:")
        print(f"  Value (mean reward): {study.best_trial.value:.2f}")
        print(f"  Params:")
        for key, value in study.best_trial.params.items():
            print(f"    {key}: {value}")
        
        # Copy best model to final location
        best_model_path = study.best_trial.user_attrs.get('model_path')
        final_best_path = None
        if best_model_path and os.path.exists(best_model_path):
            import shutil
            final_model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                                          'models', 'best')
            os.makedirs(final_model_dir, exist_ok=True)
            
            # Determine file extension
            ext = '.pth' if self.algorithm == 'reinforce' else '.zip'
            final_best_path = os.path.join(final_model_dir, f'{self.algorithm}_best{ext}')
            
            shutil.copy2(best_model_path, final_best_path)
            print(f"\n✓ Best model copied to: {final_best_path}")
        
        # Save results with model paths (convert numpy types to native Python types)
        def convert_to_serializable(obj):
            """Convert numpy types to Python native types for JSON serialization."""
            if hasattr(obj, 'item'):  # numpy scalar
                return obj.item()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            return obj
        
        results = {
            'algorithm': self.algorithm,
            'n_trials': self.n_trials,
            'best_value': float(study.best_trial.value) if study.best_trial.value is not None else None,
            'best_params': convert_to_serializable(study.best_trial.params),
            'best_model_path': final_best_path,
            'all_trials': [
                {
                    'number': int(trial.number),
                    'value': float(trial.value) if trial.value is not None else None,
                    'params': convert_to_serializable(trial.params),
                    'state': trial.state.name,
                    'model_path': trial.user_attrs.get('model_path'),
                    'mean_reward': float(trial.user_attrs.get('mean_reward')) if trial.user_attrs.get('mean_reward') is not None else None,
                    'std_reward': float(trial.user_attrs.get('std_reward')) if trial.user_attrs.get('std_reward') is not None else None
                }
                for trial in study.trials
            ]
        }
        
        with open(self.study_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        print(f"\n✓ Results saved to: {self.study_path}")
        
        # Print summary table
        print(f"\n{'=' * 70}")
        print("TOP 5 TRIALS")
        print("="* 70)
        print(f"{'Trial':<8} {'Reward':<12} {'Key Hyperparameters'}")
        print("-" * 70)
        
        sorted_trials = sorted(study.trials, key=lambda t: t.value if t.value is not None else -np.inf, reverse=True)
        for trial in sorted_trials[:5]:
            if trial.value is not None:
                key_params = self._get_key_params(trial.params)
                print(f"{trial.number:<8} {trial.value:<12.2f} {key_params}")
        
        print(f"\n{'=' * 70}")
        print("MODEL LOCATIONS")
        print("="* 70)
        print(f"Best model: {final_best_path}")
        print(f"All trial models saved in their respective training directories")
        
        return study
    
    def _get_key_params(self, params: Dict) -> str:
        """Extract key parameters for display."""
        key_names = ['learning_rate', 'gamma', 'batch_size', 'n_steps']
        key_params = {k: v for k, v in params.items() if k in key_names}
        return ', '.join([f"{k}={v}" for k, v in list(key_params.items())[:3]])


def run_all_algorithms(n_trials_per_algo: int = 10):
    """Run hyperparameter search for all algorithms."""
    algorithms = ['dqn', 'reinforce', 'ppo', 'a2c']
    
    all_results = {}
    
    for algo in algorithms:
        print(f"\n\n{'#' * 70}")
        print(f"# ALGORITHM: {algo.upper()}")
        print(f"{'#' * 70}\n")
        
        searcher = HyperparameterSearch(algo, n_trials=n_trials_per_algo)
        study = searcher.run_search()
        
        all_results[algo] = {
            'best_value': study.best_trial.value,
            'best_params': study.best_trial.params
        }
    
    # Summary
    print("\n\n" + "=" * 70)
    print("FINAL SUMMARY - ALL ALGORITHMS")
    print("=" * 70)
    
    for algo, results in all_results.items():
        print(f"\n{algo.upper()}:")
        print(f"  Best reward: {results['best_value']:.2f}")
        print(f"  Best params: {results['best_params']}")
    
    # Save summary
    summary_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                               'results', 'hyperparameter_search_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=4)
    
    print(f"\n✓ Summary saved to: {summary_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Hyperparameter Search for RL Algorithms")
    parser.add_argument('--algorithm', type=str, choices=['dqn', 'reinforce', 'ppo', 'a2c', 'all'],
                       default='all', help='Algorithm to optimize')
    parser.add_argument('--n-trials', type=int, default=10,
                       help='Number of trials per algorithm')
    
    args = parser.parse_args()
    
    if args.algorithm == 'all':
        run_all_algorithms(n_trials_per_algo=args.n_trials)
    else:
        searcher = HyperparameterSearch(args.algorithm, n_trials=args.n_trials)
        searcher.run_search()
