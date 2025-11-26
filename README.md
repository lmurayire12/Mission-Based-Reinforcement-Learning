# Smart Water Network Monitoring System
## Mission-Based Reinforcement Learning

A reinforcement learning project tackling water scarcity and inefficient usage through IoT-based smart water monitoring and predictive analytics. This system uses RL agents to optimize water allocation, reduce waste, and ensure sustainable water use.

##  Mission Statement

Design an intelligent water distribution network that:
- **Optimizes water allocation** across demand zones
- **Reduces water waste** through leak detection and response
- **Maintains system stability** with pressure management
- **Ensures sustainability** through conservation strategies
- **Responds to dynamic challenges** (leaks, equipment failures, demand spikes)

## Project Structure

```
Mission-Based-Reinforcement-Learning/
├── environment/
│   ├── custom_env.py           # Water Network Environment (Gymnasium-compatible)
│   ├── rendering.py            # Pygame visualization system
│   └── __init__.py
├── training/
│   ├── dqn_training.py         # Deep Q-Network training
│   ├── reinforce_training.py   # REINFORCE (Policy Gradient)
│   ├── pg_training.py          # PPO and A2C training
│   ├── hyperparameter_search.py # Optuna-based hyperparameter tuning
│   └── __init__.py
├── models/
│   ├── dqn/                    # Saved DQN models
│   └── pg/                     # Saved policy gradient models (REINFORCE, PPO, A2C)
├── logs/                       # Training logs and TensorBoard data
├── results/                    # Experiment results and analysis
├── main.py                     # Entry point for running trained models
├── demo_random_agent.py        # Random agent demonstration
├── requirements.txt            # Project dependencies
└── README.md                   # This file
```

##  Environment Description

### Water Network Grid (10×10)

The environment simulates a smart water distribution network with:

**Infrastructure Components:**
- **Reservoirs (2)**: Primary water sources with unlimited capacity
- **Pumping Stations (5)**: Active control points for pressure management
- **Demand Zones (8)**: Residential/commercial areas with varying consumption
- **Water Nodes (75)**: Junction points in the distribution network
- **Control Points (10)**: 5 pumping stations + 5 key valve positions

### State Space (610-dimensional)

**Per-Cell Features (600 dimensions):**
- Water levels (0-100%)
- Pressure readings (0-150 PSI)
- Flow rates (-50 to +50 L/s)
- Demand levels (0-100)
- Pipe health (0-1)
- Leak indicators (0=none, >0=severity)

**Global Features (10 dimensions):**
- Time of day (hour)
- Day of week
- Average water level
- Average pressure
- Average demand
- Active leaks count
- Cumulative water consumed
- Cumulative water leaked
- Average pipe health
- Equipment failures count

### Action Space (MultiDiscrete)

10 control points, each with 5 possible actions:
- **0**: No change (maintain current state)
- **1**: Increase flow (+10%)
- **2**: Decrease flow (-10%)
- **3**: Activate pump / Increase pressure
- **4**: Emergency shutdown (isolate section)

### Reward Function

Multi-objective reward balancing:

```python
reward = conservation_reward (30%) 
       + satisfaction_reward (35%)
       + leak_response (20%)
       + stability_reward (10%)
       + efficiency_reward (5%)
       + critical_penalties
```

**Components:**
1. **Water Conservation**: Reward for reducing consumption below baseline
2. **Demand Satisfaction**: Reward for meeting zone demand (target >95%)
3. **Leak Response**: Penalty for active leaks, bonus for quick response (<3 steps)
4. **Pressure Stability**: Reward for maintaining stable pressure (low variance)
5. **Energy Efficiency**: Penalty for excessive pump usage

**Critical Penalties:**
- Pressure too low (<30 PSI): -100
- Demand not met (<50%): -30
- Water shortage (<20% average): -50

### Dynamic Obstacles

**Leaks:**
- Spawn probability: 2% per step
- Grow over time: +3% severity per step if unaddressed
- Visual: Pulsating red circles with spray particle effects

**Equipment Failures:**
- Pump failures: 0.5% chance per step
- Duration: 50 timesteps for recovery
- Effect: 70% pressure reduction

**Demand Patterns:**
- Morning peak (7-9 AM): +40% demand
- Evening peak (6-9 PM): +50% demand
- Night low (10 PM - 5 AM): -40% demand
- Random spikes: +100-200% local demand

**Pipe Degradation:**
- Gradual health reduction based on usage
- Affects flow efficiency

##  Implemented Algorithms

### 1. DQN (Deep Q-Network) - Value-Based
- Experience replay buffer
- Target network for stability
- Epsilon-greedy exploration
- Network: [256, 256] MLP

**Key Hyperparameters:**
- Learning rate: 1e-4
- Gamma: 0.99
- Buffer size: 100,000
- Batch size: 64
- Target update interval: 1000

### 2. REINFORCE - Policy Gradient
- Custom PyTorch implementation
- Monte Carlo returns
- Multi-head architecture for MultiDiscrete actions
- Return normalization

**Key Hyperparameters:**
- Learning rate: 3e-4
- Gamma: 0.99
- Gradient clipping: 1.0
- Network: [256, 256] MLP

### 3. PPO (Proximal Policy Optimization)
- Stable-Baselines3 implementation
- Clipped surrogate objective
- GAE (Generalized Advantage Estimation)
- 4 parallel environments

**Key Hyperparameters:**
- Learning rate: 3e-4
- N_steps: 2048
- Batch size: 64
- N_epochs: 10
- Clip range: 0.2
- GAE lambda: 0.95

### 4. A2C (Advantage Actor-Critic)
- Stable-Baselines3 implementation
- Synchronous updates
- 4 parallel environments
- RMSProp optimizer

**Key Hyperparameters:**
- Learning rate: 7e-4
- N_steps: 5
- GAE lambda: 1.0
- Entropy coefficient: 0.01

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- CUDA (optional, for GPU acceleration)

### Setup

1. **Clone the repository:**
```bash
git clone https://github.com/lmurayire12/Mission-Based-Reinforcement-Learning.git
cd Mission-Based-Reinforcement-Learning
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Verify installation:**
```bash
python demo_random_agent.py --test-only
```

## 📊 Usage

### 1. Run Random Agent Demo (No Training)

Visualize the environment with a random agent:
```bash
python demo_random_agent.py
```

### 2. Train Individual Algorithms

**DQN:**
```bash
python training/dqn_training.py
```

**REINFORCE:**
```bash
python training/reinforce_training.py
```

**PPO:**
```bash
python training/pg_training.py --algorithm ppo
```

**A2C:**
```bash
python training/pg_training.py --algorithm a2c
```


### 3. Evaluate Trained Models

Run trained model with visualization:
```bash
python main.py --algorithm ppo --model-path models/pg/ppo/ppo_best.zip --episodes 3
```

Compare all algorithms:
```bash
python main.py --compare --episodes 5
```

### 5. Monitor Training with TensorBoard

```bash
tensorboard --logdir logs/tensorboard
```

##  Performance Metrics

### Primary Metrics
1. **Demand Satisfaction Rate (DSR)**: Percentage of demand met across zones (target >95%)
2. **Water Conservation Efficiency (WCE)**: Reduction in consumption vs. baseline (target >15%)
3. **Leak Response Time (LRT)**: Average timesteps from detection to mitigation (target <5)
4. **Pressure Stability Index (PSI)**: 1 - (std/mean) of pressure readings (target >0.9)
5. **System Uptime**: Percentage of time without critical failures (target >98%)

### Episode Metrics
- Cumulative reward
- Episode length
- Total water consumed
- Total water leaked
- Number of active leaks
- Equipment failures

##  Visualization Features

### Real-time Display
- **Water levels**: Color-coded cells (blue gradient)
- **Leaks**: Pulsating red circles with particle spray
- **Demand heat map**: Green (low) → Yellow → Red (high)
- **Infrastructure icons**: Reservoirs, pumping stations, demand zones
- **Animated water flow**: Particle system along pipes
- **HUD panel**: Real-time metrics and system status

### Color Scheme
- Water optimal: Bright blue
- Water low: Light blue
- Water critical: Amber
- Leaks: Red with glow effect
- Pumping stations: Green (rotating gear icon)
- Demand zones: Purple (house icon)
- Reservoirs: Dark blue

##  Experimental Results

### Hyperparameter Tuning
- **40+ experiments** (10 per algorithm)
- Search space: Learning rate, network architecture, exploration parameters, batch sizes
- Optimization: Optuna with TPE sampler
- Results saved in `results/hyperparameter_search/`

### Algorithm Comparison
Comparative analysis on 5 test scenarios:
1. Normal operation
2. High-demand peak
3. Multiple simultaneous leaks
4. Equipment failure cascade
5. Rare contamination event

### Generalization Testing
- 50 unseen initial states per scenario
- Performance metrics across diverse conditions
- Statistical significance testing

##  Report Structure

Following the template provided:
1. **Project Overview**: Mission description and approach
2. **Environment Description**: Agent, actions, observations, rewards, visualization
3. **System Analysis & Design**: DQN and Policy Gradient architectures
4. **Implementation**: Hyperparameter tables (10 rows per algorithm)
5. **Results Discussion**: Cumulative rewards, training stability, convergence, generalization
6. **Conclusion**: Algorithm comparison and recommendations


## 🔧 Troubleshooting

**Pygame not displaying:**
- Ensure you're not running in a headless environment
- Try `--no-render` flag for evaluation

**CUDA out of memory:**
- Reduce batch size or network architecture
- Use CPU: Models will train slower but still work

**Training too slow:**
- Use parallel environments (`--n-envs 4`)
- Reduce `total_timesteps` for testing
- Enable GPU if available

**Import errors:**
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Check Python version: Requires 3.8+

## 📚 References

- Stable-Baselines3: https://stable-baselines3.readthedocs.io/
- Gymnasium: https://gymnasium.farama.org/
- Optuna: https://optuna.org/
- Pygame: https://www.pygame.org/

##  Author

**Lievin Murayire**
- GitHub: [@lmurayire12](https://github.com/lmurayire12)
- Project: Mission-Based Reinforcement Learning for Smart Water Management

## 📄 License

This project is created for academic purposes as part of the Machine Learning Techniques II course.

---

**Status**: ✅ Implementation Complete | 🔄 Training & Experimentation In Progress | 📊 Report Pending

Last Updated: November 20, 2025