"""
PPO and A2C Training Scripts for Water Network Environment
Uses Stable-Baselines3 for both policy gradient methods
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.custom_env import WaterNetworkEnv
from stable_baselines3 import PPO, A2C
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
import torch
import numpy as np
from typing import Dict, Any
import json
from datetime import datetime


class PolicyGradientTrainer:
    """Unified trainer class for PPO and A2C algorithms."""
    
    def __init__(self, algorithm: str, config: Dict[str, Any]):
        """
        Initialize trainer with configuration.
        
        Args:
            algorithm: Either 'ppo' or 'a2c'
            config: Dictionary containing hyperparameters
        """
        assert algorithm in ['ppo', 'a2c'], "Algorithm must be 'ppo' or 'a2c'"
        
        self.algorithm = algorithm
        self.config = config
        self.model_name = f"{algorithm}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Paths
        self.model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                                     'models', 'pg', algorithm)
        self.log_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                                   'logs', algorithm, self.model_name)
        
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Save configuration
        with open(os.path.join(self.log_dir, 'config.json'), 'w') as f:
            json.dump(config, f, indent=4)
        
        print(f"{algorithm.upper()} Trainer initialized")
        print(f"  Model: {self.model_name}")
        print(f"  Log dir: {self.log_dir}")
    
    def create_env(self, seed: int = 0, n_envs: int = 1):
        """Create and wrap environment(s)."""
        if n_envs == 1:
            env = WaterNetworkEnv(render_mode=None)
            env = Monitor(env, self.log_dir)
            env = DummyVecEnv([lambda: env])
        else:
            # Parallel environments for faster training
            def make_env(rank):
                def _init():
                    env = WaterNetworkEnv(render_mode=None)
                    env = Monitor(env, self.log_dir)
                    return env
                return _init
            
            env = SubprocVecEnv([make_env(i) for i in range(n_envs)])
        
        env = VecNormalize(env, norm_obs=True, norm_reward=True)
        env.seed(seed)
        return env
    
    def train(self):
        """Train model using specified algorithm."""
        print("\n" + "=" * 60)
        print(f"TRAINING {self.algorithm.upper()} MODEL")
        print("=" * 60)
        print(f"\nHyperparameters:")
        for key, value in self.config.items():
            print(f"  {key}: {value}")
        
        # Create environments
        print("\nCreating environments...")
        n_envs = self.config.get('n_envs', 4)
        train_env = self.create_env(seed=0, n_envs=n_envs)
        eval_env = self.create_env(seed=100, n_envs=1)
        
        # Create model
        print(f"Creating {self.algorithm.upper()} model...")
        
        if self.algorithm == 'ppo':
            model = PPO(
                policy="MlpPolicy",
                env=train_env,
                learning_rate=self.config['learning_rate'],
                n_steps=self.config['n_steps'],
                batch_size=self.config['batch_size'],
                n_epochs=self.config['n_epochs'],
                gamma=self.config['gamma'],
                gae_lambda=self.config['gae_lambda'],
                clip_range=self.config['clip_range'],
                clip_range_vf=self.config.get('clip_range_vf', None),
                ent_coef=self.config['ent_coef'],
                vf_coef=self.config['vf_coef'],
                max_grad_norm=self.config['max_grad_norm'],
                policy_kwargs=dict(net_arch=self.config['network_arch']),
                tensorboard_log=os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                                            'logs', 'tensorboard'),
                verbose=1,
                device='cuda' if torch.cuda.is_available() else 'cpu'
            )
        else:  # A2C
            model = A2C(
                policy="MlpPolicy",
                env=train_env,
                learning_rate=self.config['learning_rate'],
                n_steps=self.config['n_steps'],
                gamma=self.config['gamma'],
                gae_lambda=self.config['gae_lambda'],
                ent_coef=self.config['ent_coef'],
                vf_coef=self.config['vf_coef'],
                max_grad_norm=self.config['max_grad_norm'],
                rms_prop_eps=self.config.get('rms_prop_eps', 1e-5),
                use_rms_prop=self.config.get('use_rms_prop', True),
                policy_kwargs=dict(net_arch=self.config['network_arch']),
                tensorboard_log=os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                                            'logs', 'tensorboard'),
                verbose=1,
                device='cuda' if torch.cuda.is_available() else 'cpu'
            )
        
        print(f"✓ Model created on device: {model.device}")
        print(f"  Network architecture: {self.config['network_arch']}")
        print(f"  Using {n_envs} parallel environments")
        
        # Callbacks
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=os.path.join(self.model_dir, self.model_name),
            log_path=self.log_dir,
            eval_freq=self.config['eval_freq'] // n_envs,  # Adjust for parallel envs
            n_eval_episodes=10,
            deterministic=True,
            render=False
        )
        
        checkpoint_callback = CheckpointCallback(
            save_freq=self.config['checkpoint_freq'] // n_envs,
            save_path=os.path.join(self.model_dir, self.model_name, 'checkpoints'),
            name_prefix=f'{self.algorithm}_checkpoint'
        )
        
        # Train
        print(f"\nStarting training for {self.config['total_timesteps']} timesteps...")
        print("=" * 60)
        
        model.learn(
            total_timesteps=self.config['total_timesteps'],
            callback=[eval_callback, checkpoint_callback],
            tb_log_name=self.model_name,
            progress_bar=True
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
        print(f"EVALUATING {self.algorithm.upper()} MODEL")
        print("=" * 60)
        
        # Load model
        env = self.create_env(seed=42, n_envs=1)
        
        if self.algorithm == 'ppo':
            model = PPO.load(model_path, env=env)
        else:
            model = A2C.load(model_path, env=env)
        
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


def get_default_config_ppo() -> Dict[str, Any]:
    """Get default hyperparameter configuration for PPO."""
    return {
        'learning_rate': 3e-4,
        'n_steps': 2048,
        'batch_size': 64,
        'n_epochs': 10,
        'gamma': 0.99,
        'gae_lambda': 0.95,
        'clip_range': 0.2,
        'clip_range_vf': None,
        'ent_coef': 0.01,
        'vf_coef': 0.5,
        'max_grad_norm': 0.5,
        'network_arch': [256, 256],
        'n_envs': 4,
        'total_timesteps': 500000,
        'eval_freq': 10000,
        'checkpoint_freq': 50000
    }


def get_default_config_a2c() -> Dict[str, Any]:
    """Get default hyperparameter configuration for A2C."""
    return {
        'learning_rate': 7e-4,
        'n_steps': 5,
        'gamma': 0.99,
        'gae_lambda': 1.0,
        'ent_coef': 0.01,
        'vf_coef': 0.5,
        'max_grad_norm': 0.5,
        'rms_prop_eps': 1e-5,
        'use_rms_prop': True,
        'network_arch': [256, 256],
        'n_envs': 4,
        'total_timesteps': 500000,
        'eval_freq': 10000,
        'checkpoint_freq': 50000
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train PPO or A2C on Water Network Environment")
    parser.add_argument('--algorithm', type=str, required=True, choices=['ppo', 'a2c'],
                       help='Algorithm to use: ppo or a2c')
    parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    parser.add_argument('--gamma', type=float, default=None, help='Discount factor')
    parser.add_argument('--n-steps', type=int, default=None, help='Number of steps per update')
    parser.add_argument('--batch-size', type=int, default=None, help='Batch size (PPO only)')
    parser.add_argument('--timesteps', type=int, default=None, help='Total training timesteps')
    parser.add_argument('--n-envs', type=int, default=None, help='Number of parallel environments')
    parser.add_argument('--eval-only', action='store_true', help='Only evaluate existing model')
    parser.add_argument('--model-path', type=str, default=None, help='Path to model for evaluation')
    
    args = parser.parse_args()
    
    # Get configuration
    if args.algorithm == 'ppo':
        config = get_default_config_ppo()
    else:
        config = get_default_config_a2c()
    
    # Override with command-line arguments
    if args.lr is not None:
        config['learning_rate'] = args.lr
    if args.gamma is not None:
        config['gamma'] = args.gamma
    if args.n_steps is not None:
        config['n_steps'] = args.n_steps
    if args.batch_size is not None and args.algorithm == 'ppo':
        config['batch_size'] = args.batch_size
    if args.timesteps is not None:
        config['total_timesteps'] = args.timesteps
    if args.n_envs is not None:
        config['n_envs'] = args.n_envs
    
    # Create trainer
    trainer = PolicyGradientTrainer(args.algorithm, config)
    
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
