"""
REINFORCE (Policy Gradient) Training Script for Water Network Environment
Custom PyTorch implementation of vanilla policy gradient
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.custom_env import WaterNetworkEnv
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
from typing import Dict, Any, List, Tuple
import json
from datetime import datetime
from collections import deque
from torch.utils.tensorboard import SummaryWriter


class PolicyNetwork(nn.Module):
    """Policy network for REINFORCE algorithm with stability improvements."""
    
    def __init__(self, state_dim: int, num_actions: int, hidden_dims: List[int] = [256, 256]):
        """
        Initialize policy network.
        
        Args:
            state_dim: Dimension of state space
            num_actions: Number of discrete actions
            hidden_dims: List of hidden layer dimensions
        """
        super(PolicyNetwork, self).__init__()
        
        self.num_actions = num_actions
        
        # Shared layers with layer normalization for stability
        layers = []
        prev_dim = state_dim
        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))  # Add layer norm
            layers.append(nn.Tanh())  # Use Tanh instead of ReLU for bounded outputs
            prev_dim = hidden_dim
        
        self.shared_layers = nn.Sequential(*layers)
        
        # Single output head for Discrete action space
        self.action_head = nn.Linear(prev_dim, num_actions)
        
        # Initialize weights for stability
        self._initialize_weights()
        
        # Initialize weights for stability
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights with small values to prevent exploding gradients."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through network with numerical stability.
        
        Returns:
            Action logits
        """
        # Clip input to prevent extreme values
        state = torch.clamp(state, -10.0, 10.0)
        
        features = self.shared_layers(state)
        action_logits = self.action_head(features)
        
        # Clip logits to prevent NaN in softmax
        action_logits = torch.clamp(action_logits, -20.0, 20.0)
        
        return action_logits
    
    def get_action(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[int, torch.Tensor]:
        """
        Sample action from policy with NaN checks.
        
        Returns:
            action: Integer action
            log_prob: Log probability of the action
        """
        action_logits = self.forward(state)
        
        # Check for NaN and replace with zeros if found
        if torch.isnan(action_logits).any():
            print("⚠️  Warning: NaN detected in logits, using uniform distribution")
            action_logits = torch.zeros_like(action_logits)
        
        dist = Categorical(logits=action_logits)
        
        if deterministic:
            action = torch.argmax(action_logits, dim=-1)
        else:
            action = dist.sample()
        
        log_prob = dist.log_prob(action)
        
        # Check for NaN in log_prob
        if torch.isnan(log_prob):
            log_prob = torch.tensor(0.0, device=log_prob.device)
        
        return action.item(), log_prob


class REINFORCETrainer:
    """Trainer class for REINFORCE algorithm."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize REINFORCE trainer with configuration."""
        self.config = config
        self.model_name = f"reinforce_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Paths
        self.model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                                     'models', 'pg')
        self.log_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                                   'logs', 'reinforce', self.model_name)
        
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Save configuration
        with open(os.path.join(self.log_dir, 'config.json'), 'w') as f:
            json.dump(config, f, indent=4)
        
        # TensorBoard
        self.writer = SummaryWriter(log_dir=self.log_dir)
        
        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"REINFORCE Trainer initialized")
        print(f"  Model: {self.model_name}")
        print(f"  Log dir: {self.log_dir}")
        print(f"  Device: {self.device}")
    
    def train(self):
        """Train REINFORCE model."""
        print("\n" + "=" * 60)
        print("TRAINING REINFORCE MODEL")
        print("=" * 60)
        print(f"\nHyperparameters:")
        for key, value in self.config.items():
            print(f"  {key}: {value}")
        
        # Create environment
        env = WaterNetworkEnv(render_mode=None)
        
        # Create policy network
        state_dim = env.observation_space.shape[0]
        num_actions = env.action_space.n
        
        policy = PolicyNetwork(
            state_dim=state_dim,
            num_actions=num_actions,
            hidden_dims=self.config['network_arch']
        ).to(self.device)
        
        optimizer = torch.optim.Adam(policy.parameters(), lr=self.config['learning_rate'])
        
        print(f"\n✓ Policy network created")
        print(f"  State dim: {state_dim}")
        print(f"  Num actions: {num_actions}")
        print(f"  Network: {self.config['network_arch']}")
        
        # Training metrics
        episode_rewards = deque(maxlen=100)
        episode_lengths = deque(maxlen=100)
        best_mean_reward = -np.inf
        
        episode = 0
        total_timesteps = 0
        
        print(f"\nStarting training for {self.config['total_episodes']} episodes...")
        print("=" * 60)
        
        while episode < self.config['total_episodes']:
            # Collect trajectory
            states, actions, rewards, log_probs_list = self.collect_trajectory(env, policy)
            
            # Calculate returns
            returns = self.calculate_returns(rewards, self.config['gamma'])
            
            # Normalize returns (optional, helps stability)
            if self.config['normalize_returns'] and len(returns) > 1:
                returns_std = returns.std()
                if returns_std > 1e-6:  # Only normalize if std is not too small
                    returns = (returns - returns.mean()) / (returns_std + 1e-8)
                    returns = torch.clamp(returns, -10.0, 10.0)  # Clip normalized returns
            
            # Policy gradient update
            policy_loss = self.update_policy(log_probs_list, returns, optimizer, policy)
            
            # Metrics
            episode_reward = sum(rewards)
            episode_length = len(rewards)
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            total_timesteps += episode_length
            
            # Logging
            if episode % self.config['log_freq'] == 0:
                mean_reward = np.mean(episode_rewards)
                mean_length = np.mean(episode_lengths)
                
                print(f"Episode {episode}/{self.config['total_episodes']} | "
                      f"Timesteps: {total_timesteps} | "
                      f"Reward: {episode_reward:.2f} | "
                      f"Mean(100): {mean_reward:.2f} | "
                      f"Length: {episode_length} | "
                      f"Loss: {policy_loss:.4f}")
                
                # TensorBoard logging
                self.writer.add_scalar('train/episode_reward', episode_reward, episode)
                self.writer.add_scalar('train/mean_reward_100', mean_reward, episode)
                self.writer.add_scalar('train/episode_length', episode_length, episode)
                self.writer.add_scalar('train/policy_loss', policy_loss, episode)
                
                # Save best model
                if mean_reward > best_mean_reward:
                    best_mean_reward = mean_reward
                    best_model_path = os.path.join(self.model_dir, f"{self.model_name}_best.pt")
                    torch.save({
                        'episode': episode,
                        'policy_state_dict': policy.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'mean_reward': mean_reward,
                        'config': self.config
                    }, best_model_path)
                    print(f"  ✓ New best model saved! Mean reward: {mean_reward:.2f}")
            
            # Checkpoint
            if episode % self.config['checkpoint_freq'] == 0 and episode > 0:
                checkpoint_path = os.path.join(self.model_dir, f"{self.model_name}_ep{episode}.pt")
                torch.save({
                    'episode': episode,
                    'policy_state_dict': policy.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'config': self.config
                }, checkpoint_path)
            
            episode += 1
        
        # Save final model
        final_model_path = os.path.join(self.model_dir, f"{self.model_name}_final.pt")
        torch.save({
            'episode': episode,
            'policy_state_dict': policy.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'config': self.config
        }, final_model_path)
        
        print("\n" + "=" * 60)
        print("TRAINING COMPLETED")
        print("=" * 60)
        print(f"  Final model saved: {final_model_path}")
        print(f"  Best model saved: {os.path.join(self.model_dir, f'{self.model_name}_best.pt')}")
        print(f"  Best mean reward: {best_mean_reward:.2f}")
        
        env.close()
        self.writer.close()
        
        return policy, final_model_path
    
    def collect_trajectory(self, env, policy: PolicyNetwork) -> Tuple[List, List, List, List]:
        """Collect a full trajectory (episode)."""
        states = []
        actions = []
        rewards = []
        log_probs_list = []
        
        state, _ = env.reset()
        done = False
        
        while not done:
            # Convert state to tensor
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            
            # Get action from policy (NO torch.no_grad() - we need gradients for REINFORCE)
            action, log_prob = policy.get_action(state_tensor)
            
            # Take step in environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Store transition
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            log_probs_list.append(log_prob)
            
            state = next_state
        
        return states, actions, rewards, log_probs_list
    
    def calculate_returns(self, rewards: List[float], gamma: float) -> torch.Tensor:
        """Calculate discounted returns with numerical stability."""
        returns = []
        G = 0
        
        for reward in reversed(rewards):
            # Clip individual rewards
            reward = np.clip(reward, -10.0, 10.0)
            G = reward + gamma * G
            # Clip accumulated return
            G = np.clip(G, -100.0, 100.0)
            returns.insert(0, G)
        
        returns = torch.FloatTensor(returns).to(self.device)
        
        # Additional safety check
        if torch.isnan(returns).any() or torch.isinf(returns).any():
            print("⚠️  Warning: NaN/Inf in returns, replacing with zeros")
            returns = torch.zeros_like(returns)
        
        return returns
    
    def update_policy(self, log_probs_list: List[torch.Tensor], 
                     returns: torch.Tensor, optimizer, policy) -> float:
        """Update policy using REINFORCE gradient with stability checks."""
        optimizer.zero_grad()
        
        policy_loss = []
        
        for t, log_prob in enumerate(log_probs_list):
            # Check for NaN in log_prob or return
            if torch.isnan(log_prob) or torch.isnan(returns[t]):
                continue
            
            # REINFORCE gradient: -log_prob * G_t
            policy_loss.append(-log_prob * returns[t])
        
        if len(policy_loss) == 0:
            print("⚠️  Warning: No valid gradients, skipping update")
            return 0.0
        
        # Total loss
        loss = torch.stack(policy_loss).mean()  # Use mean instead of sum
        
        # Check for NaN loss
        if torch.isnan(loss) or torch.isinf(loss):
            print("⚠️  Warning: NaN/Inf in loss, skipping update")
            return 0.0
        
        # Backpropagation
        loss.backward()
        
        # Gradient clipping (more aggressive)
        grad_clip = min(self.config.get('grad_clip', 0.5), 0.5)
        torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
        
        # Check for NaN gradients
        has_nan_grad = False
        for param in policy.parameters():
            if param.grad is not None and (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
                has_nan_grad = True
                break
        
        if has_nan_grad:
            print("⚠️  Warning: NaN/Inf in gradients, skipping update")
            return 0.0
        
        optimizer.step()
        
        return loss.item()
    
    def evaluate(self, model_path: str, n_episodes: int = 10):
        """Evaluate trained model."""
        print("\n" + "=" * 60)
        print("EVALUATING REINFORCE MODEL")
        print("=" * 60)
        
        # Load model
        checkpoint = torch.load(model_path, map_location=self.device)
        
        env = WaterNetworkEnv(render_mode=None)
        state_dim = env.observation_space.shape[0]
        num_actions = env.action_space.n
        
        policy = PolicyNetwork(
            state_dim=state_dim,
            num_actions=num_actions,
            hidden_dims=checkpoint['config']['network_arch']
        ).to(self.device)
        
        policy.load_state_dict(checkpoint['policy_state_dict'])
        policy.eval()
        
        episode_rewards = []
        episode_lengths = []
        
        for episode in range(n_episodes):
            state, _ = env.reset()
            done = False
            episode_reward = 0
            episode_length = 0
            
            while not done:
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    action, _ = policy.get_action(state_tensor, deterministic=True)
                
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                episode_reward += reward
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
        'learning_rate': 3e-4,
        'gamma': 0.99,
        'network_arch': [256, 256],
        'total_episodes': 2000,
        'normalize_returns': True,
        'grad_clip': 1.0,
        'log_freq': 10,
        'checkpoint_freq': 200
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train REINFORCE on Water Network Environment")
    parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    parser.add_argument('--gamma', type=float, default=None, help='Discount factor')
    parser.add_argument('--episodes', type=int, default=None, help='Total training episodes')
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
    if args.episodes is not None:
        config['total_episodes'] = args.episodes
    
    # Create trainer
    trainer = REINFORCETrainer(config)
    
    if args.eval_only:
        if args.model_path is None:
            print("Error: --model-path required for evaluation")
            sys.exit(1)
        trainer.evaluate(args.model_path)
    else:
        # Train model
        policy, model_path = trainer.train()
        
        # Evaluate
        print("\nEvaluating trained model...")
        results = trainer.evaluate(model_path)
