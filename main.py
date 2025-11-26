"""
Main entry point for the Smart Water Network Monitoring System
Loads and runs trained RL models with visualization
"""

import sys
import os
import argparse
import time

from environment.custom_env import WaterNetworkEnv
from stable_baselines3 import DQN, PPO, A2C
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import torch
import numpy as np


def load_model(algorithm: str, model_path: str, env):
    """
    Load a trained model.
    
    Args:
        algorithm: Algorithm name ('dqn', 'ppo', 'a2c', 'reinforce')
        model_path: Path to the saved model
        env: Environment to load model for
    
    Returns:
        Loaded model
    """
    print(f"Loading {algorithm.upper()} model from: {model_path}")
    
    if algorithm == 'dqn':
        model = DQN.load(model_path, env=env)
    elif algorithm == 'ppo':
        model = PPO.load(model_path, env=env)
    elif algorithm == 'a2c':
        model = A2C.load(model_path, env=env)
    elif algorithm == 'reinforce':
        # Custom REINFORCE implementation
        from training.reinforce_training import PolicyNetwork
        
        checkpoint = torch.load(model_path, map_location='cpu')
        
        # Get environment dimensions
        base_env = env.envs[0].env if hasattr(env, 'envs') else env
        state_dim = base_env.observation_space.shape[0]
        num_actions = base_env.action_space.n
        
        # Get network architecture from checkpoint
        if 'config' in checkpoint and 'network_arch' in checkpoint['config']:
            hidden_dims = checkpoint['config']['network_arch']
        else:
            hidden_dims = [256, 256]  # default
        
        # Create and load policy
        policy = PolicyNetwork(
            state_dim=state_dim,
            num_actions=num_actions,
            hidden_dims=hidden_dims
        )
        policy.load_state_dict(checkpoint['policy_state_dict'])
        policy.eval()
        
        return policy
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    
    print(f"✓ Model loaded successfully")
    return model


def run_demo(algorithm: str, model_path: str, n_episodes: int = 3, render: bool = True):
    """
    Run demonstration of trained agent.
    
    Args:
        algorithm: Algorithm name
        model_path: Path to saved model
        n_episodes: Number of episodes to run
        render: Whether to render visualization
    """
    print("\n" + "=" * 70)
    print("SMART WATER NETWORK MONITORING SYSTEM - DEMO")
    print("=" * 70)
    print(f"\nAlgorithm: {algorithm.upper()}")
    print(f"Episodes: {n_episodes}")
    print(f"Render: {render}")
    
    # Create environment
    render_mode = "human" if render else None
    env = WaterNetworkEnv(render_mode=render_mode)
    
    # Wrap environment (for SB3 models)
    if algorithm != 'reinforce':
        env_wrapped = DummyVecEnv([lambda: env])
        
        # Try to load VecNormalize stats
        vecnorm_path = model_path.replace('_final.zip', '_vecnormalize.pkl').replace('_best.zip', '_vecnormalize.pkl')
        if os.path.exists(vecnorm_path):
            print(f"Loading VecNormalize stats from: {vecnorm_path}")
            env_wrapped = VecNormalize.load(vecnorm_path, env_wrapped)
            env_wrapped.training = False
            env_wrapped.norm_reward = False
    else:
        env_wrapped = env
    
    # Load model
    model = load_model(algorithm, model_path, env_wrapped)
    
    print("\n" + "=" * 70)
    print("RUNNING DEMONSTRATION")
    print("=" * 70)
    
    # Run episodes
    episode_rewards = []
    episode_lengths = []
    
    for episode in range(n_episodes):
        print(f"\nEpisode {episode + 1}/{n_episodes}")
        print("-" * 70)
        
        if algorithm != 'reinforce':
            obs = env_wrapped.reset()
        else:
            obs, _ = env.reset()
        
        done = False
        episode_reward = 0
        episode_length = 0
        
        start_time = time.time()
        
        while not done:
            # Get action from model
            if algorithm == 'reinforce':
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                with torch.no_grad():
                    action, _ = model.get_action(obs_tensor, deterministic=True)
                    # Convert to int if it's a tensor
                    if hasattr(action, 'item'):
                        action = action.item()
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            else:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, info = env_wrapped.step(action)
                reward = reward[0]
                info = info[0]
            
            episode_reward += reward
            episode_length += 1
            
            # Render
            if render:
                env.render()
            
            # Print info every 100 steps
            if episode_length % 100 == 0:
                print(f"  Step {episode_length}: "
                      f"Reward = {episode_reward:.2f}, "
                      f"Leaks = {info['active_leaks']}, "
                      f"Water Level = {info['avg_water_level']:.1f}%")
        
        episode_time = time.time() - start_time
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        print(f"\nEpisode {episode + 1} completed:")
        print(f"  Total reward: {episode_reward:.2f}")
        print(f"  Episode length: {episode_length} steps")
        print(f"  Time: {episode_time:.2f} seconds")
        print(f"  Final water level: {info['avg_water_level']:.1f}%")
        print(f"  Total leaks: {info['active_leaks']}")
        print(f"  Water leaked: {info['total_water_leaked']:.1f} L")
        print(f"  Demand satisfaction: {info['avg_demand_satisfaction'] * 100:.1f}%")
    
    # Summary
    print("\n" + "=" * 70)
    print("DEMONSTRATION SUMMARY")
    print("=" * 70)
    print(f"  Algorithm: {algorithm.upper()}")
    print(f"  Episodes: {n_episodes}")
    print(f"  Mean reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"  Mean length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
    print(f"  Best episode reward: {max(episode_rewards):.2f}")
    print(f"  Worst episode reward: {min(episode_rewards):.2f}")
    
    # Cleanup
    env.close()
    if algorithm != 'reinforce':
        env_wrapped.close()
    
    return {
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths
    }


def run_comparison(model_paths: dict, n_episodes: int = 5):
    """
    Run comparison of multiple algorithms.
    
    Args:
        model_paths: Dictionary mapping algorithm names to model paths
        n_episodes: Number of episodes per algorithm
    """
    print("\n" + "=" * 70)
    print("ALGORITHM COMPARISON")
    print("=" * 70)
    
    results = {}
    
    for algorithm, model_path in model_paths.items():
        print(f"\n\nTesting {algorithm.upper()}...")
        result = run_demo(algorithm, model_path, n_episodes=n_episodes, render=False)
        results[algorithm] = result
    
    # Print comparison table
    print("\n\n" + "=" * 70)
    print("COMPARISON RESULTS")
    print("=" * 70)
    print(f"\n{'Algorithm':<15} {'Mean Reward':<15} {'Std Reward':<15} {'Mean Length':<15}")
    print("-" * 70)
    
    for algorithm, result in results.items():
        print(f"{algorithm.upper():<15} "
              f"{result['mean_reward']:<15.2f} "
              f"{result['std_reward']:<15.2f} "
              f"{np.mean(result['episode_lengths']):<15.1f}")
    
    # Determine best algorithm
    best_algo = max(results.items(), key=lambda x: x[1]['mean_reward'])
    print(f"\n🏆 Best Algorithm: {best_algo[0].upper()} "
          f"(Mean Reward: {best_algo[1]['mean_reward']:.2f})")
    
    return results


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Smart Water Network Monitoring System - Trained Agent Demo"
    )
    
    parser.add_argument('--algorithm', type=str, 
                       choices=['dqn', 'reinforce', 'ppo', 'a2c'],
                       help='Algorithm to use')
    parser.add_argument('--model-path', type=str,
                       help='Path to trained model')
    parser.add_argument('--episodes', type=int, default=3,
                       help='Number of episodes to run')
    parser.add_argument('--no-render', action='store_true',
                       help='Disable visualization')
    parser.add_argument('--compare', action='store_true',
                       help='Compare all algorithms (requires model paths in code)')
    
    args = parser.parse_args()
    
    if args.compare:
        # Example: Compare all algorithms
        # Update these paths with your trained models
        model_paths = {
            'dqn': 'models/dqn/dqn_best.zip',
            'reinforce': 'models/pg/reinforce_best.pt',
            'ppo': 'models/pg/ppo/ppo_best.zip',
            'a2c': 'models/pg/a2c/a2c_best.zip'
        }
        
        # Filter only existing models
        existing_models = {k: v for k, v in model_paths.items() if os.path.exists(v)}
        
        if not existing_models:
            print("Error: No trained models found. Please train models first.")
            print("Run: python training/dqn_training.py")
            print("     python training/reinforce_training.py")
            print("     python training/pg_training.py --algorithm ppo")
            print("     python training/pg_training.py --algorithm a2c")
            return
        
        run_comparison(existing_models, n_episodes=args.episodes)
    
    elif args.algorithm and args.model_path:
        # Run single algorithm demo
        if not os.path.exists(args.model_path):
            print(f"Error: Model not found: {args.model_path}")
            return
        
        run_demo(
            algorithm=args.algorithm,
            model_path=args.model_path,
            n_episodes=args.episodes,
            render=not args.no_render
        )
    
    else:
        print("Error: Either specify --algorithm and --model-path, or use --compare")
        print("\nExamples:")
        print("  python main.py --algorithm ppo --model-path models/pg/ppo/ppo_best.zip")
        print("  python main.py --compare --episodes 5")
        parser.print_help()


if __name__ == "__main__":
    main()
