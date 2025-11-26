"""
DQN Training Script for Water Network Environment
Uses Stable-Baselines3 for Deep Q-Network implementation
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.custom_env import WaterNetworkEnv
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import torch
import numpy as np
from typing import Dict, Any
import json
from datetime import datetime


class DQNTrainer:
    """Trainer class for DQN algorithm on Water Network Environment."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize DQN trainer with configuration.
        
        Args:
            config: Dictionary containing hyperparameters
        """
        self.config = config
        self.model_name = f"dqn_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Paths
        self.model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                                     'models', 'dqn')
        self.log_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                                   'logs', 'dqn', self.model_name)
        
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Save configuration
        with open(os.path.join(self.log_dir, 'config.json'), 'w') as f:
            json.dump(config, f, indent=4)
        
        print(f"DQN Trainer initialized")
        print(f"  Model: {self.model_name}")
        print(f"  Log dir: {self.log_dir}")
    
    def create_env(self, seed: int = 0):
        """Create and wrap environment."""
        env = WaterNetworkEnv(render_mode=None)
        env = Monitor(env, self.log_dir)
        env = DummyVecEnv([lambda: env])
        env = VecNormalize(env, norm_obs=True, norm_reward=True)
        env.seed(seed)
        return env
    
    def train(self):
        """Train DQN model."""
        print("\n" + "=" * 60)
        print("TRAINING DQN MODEL")
        print("=" * 60)
        print(f"\nHyperparameters:")
        for key, value in self.config.items():
            print(f"  {key}: {value}")
        
        # Create environments
        print("\nCreating environments...")
        train_env = self.create_env(seed=0)
        eval_env = self.create_env(seed=100)
        
        # Create model
        print("Creating DQN model...")
        model = DQN(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=self.config['learning_rate'],
            buffer_size=self.config['buffer_size'],
            learning_starts=self.config['learning_starts'],
            batch_size=self.config['batch_size'],
            tau=self.config['tau'],
            gamma=self.config['gamma'],
            train_freq=self.config['train_freq'],
            gradient_steps=self.config['gradient_steps'],
            target_update_interval=self.config['target_update_interval'],
            exploration_fraction=self.config['exploration_fraction'],
            exploration_initial_eps=self.config['exploration_initial_eps'],
            exploration_final_eps=self.config['exploration_final_eps'],
            policy_kwargs=dict(net_arch=self.config['network_arch']),
            tensorboard_log=os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                                        'logs', 'tensorboard'),
            verbose=1,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        
        print(f"✓ Model created on device: {model.device}")
        print(f"  Network architecture: {self.config['network_arch']}")
        
        # Callbacks
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=os.path.join(self.model_dir, self.model_name),
            log_path=self.log_dir,
            eval_freq=self.config['eval_freq'],
            n_eval_episodes=10,
            deterministic=True,
            render=False
        )
        
        checkpoint_callback = CheckpointCallback(
            save_freq=self.config['checkpoint_freq'],
            save_path=os.path.join(self.model_dir, self.model_name, 'checkpoints'),
            name_prefix='dqn_checkpoint'
        )
        
        # Train
        print(f"\nStarting training for {self.config['total_timesteps']} timesteps...")
        print("=" * 60)
        
        model.learn(
            total_timesteps=self.config['total_timesteps'],
            callback=[eval_callback, checkpoint_callback],
            tb_log_name=self.model_name,
            progress_bar=False
        )
        
        # Save final model
        final_model_path = os.path.join(self.model_dir, f"{self.model_name}_final")
        model.save(final_model_path)
        train_env.save(os.path.join(self.model_dir, f"{self.model_name}_vecnormalize.pkl"))
        
        print("\n" + "=" * 60)
        print("TRAINING COMPLETED")
        print("=" * 60)
        print(f"  Final model saved: {final_model_path}")
        print(f"  Best model saved: {os.path.join(self.model_dir, self.model_name)}")
        
        # Cleanup
        train_env.close()
        eval_env.close()
        
        return model, final_model_path
    
    def evaluate(self, model_path: str, n_episodes: int = 10):
        """Evaluate trained model."""
        print("\n" + "=" * 60)
        print("EVALUATING DQN MODEL")
        print("=" * 60)
        
        # Load model
        env = self.create_env(seed=42)
        model = DQN.load(model_path, env=env)
        
        episode_rewards = []
        episode_lengths = []
        
        for episode in range(n_episodes):
            obs = env.reset()
            done = False
            episode_reward = 0
            episode_length = 0
            
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                episode_reward += reward[0]
                episode_length += 1
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            
            print(f"  Episode {episode + 1}/{n_episodes}: "
                  f"Reward = {episode_reward:.2f}, Length = {episode_length}")
        
        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)
        print(f"  Mean reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
        print(f"  Mean length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
        
        env.close()
        
        return {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_length': np.mean(episode_lengths),
            'std_length': np.std(episode_lengths)
        }


def get_default_config() -> Dict[str, Any]:
    """Get default hyperparameter configuration."""
    return {
        'learning_rate': 1e-4,
        'buffer_size': 100000,
        'learning_starts': 1000,
        'batch_size': 64,
        'tau': 1.0,
        'gamma': 0.99,
        'train_freq': 4,
        'gradient_steps': 1,
        'target_update_interval': 1000,
        'exploration_fraction': 0.3,
        'exploration_initial_eps': 1.0,
        'exploration_final_eps': 0.05,
        'network_arch': [256, 256],
        'total_timesteps': 500000,
        'eval_freq': 10000,
        'checkpoint_freq': 50000
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train DQN on Water Network Environment")
    parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    parser.add_argument('--gamma', type=float, default=None, help='Discount factor')
    parser.add_argument('--buffer-size', type=int, default=None, help='Replay buffer size')
    parser.add_argument('--batch-size', type=int, default=None, help='Batch size')
    parser.add_argument('--timesteps', type=int, default=None, help='Total training timesteps')
    parser.add_argument('--eval-only', action='store_true', help='Only evaluate existing model')
    parser.add_argument('--model-path', type=str, default=None, help='Path to model for evaluation')
    
    args = parser.parse_args()
    
    # Get configuration
    config = get_default_config()
    
    # Override with command-line arguments
    if args.lr is not None:
        config['learning_rate'] = args.lr
    if args.gamma is not None:
        config['gamma'] = args.gamma
    if args.buffer_size is not None:
        config['buffer_size'] = args.buffer_size
    if args.batch_size is not None:
        config['batch_size'] = args.batch_size
    if args.timesteps is not None:
        config['total_timesteps'] = args.timesteps
    
    # Create trainer
    trainer = DQNTrainer(config)
    
    if args.eval_only:
        if args.model_path is None:
            print("Error: --model-path required for evaluation")
            sys.exit(1)
        trainer.evaluate(args.model_path)
    else:
        # Train model
        model, model_path = trainer.train()
        
        # Evaluate
        print("\nEvaluating trained model...")
        results = trainer.evaluate(model_path)
