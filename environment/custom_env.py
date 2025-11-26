"""
Custom Water Network Environment for Reinforcement Learning
Implements a 10x10 grid-based IoT water distribution network with dynamic obstacles
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Tuple, Dict, Any, Optional


class WaterNetworkEnv(gym.Env):
    """
    A custom environment for smart water monitoring and distribution optimization.
    
    The environment simulates a 10x10 grid water distribution network with:
    - Water nodes with varying levels and pressure
    - Pumping stations for water distribution
    - Demand zones with time-varying consumption
    - Reservoirs as water sources
    - Dynamic obstacles: leaks, equipment failures, demand spikes
    
    Mission: Optimize water allocation, reduce waste, respond to leaks,
    and maintain stable pressure while satisfying demand.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    
    # Grid dimensions
    GRID_SIZE = 10
    
    # Cell types
    EMPTY = 0
    WATER_NODE = 1
    PUMPING_STATION = 2
    DEMAND_ZONE = 3
    RESERVOIR = 4
    PIPE = 5
    
    # Number of control points (pumping stations + key valves)
    NUM_CONTROL_POINTS = 10
    
    # Actions per control point
    ACTIONS_PER_POINT = 5  # No change, increase flow, decrease flow, activate pump, shutdown
    
    def __init__(self, render_mode: Optional[str] = None, max_timesteps: int = 1000):
        super().__init__()
        
        self.render_mode = render_mode
        self.max_timesteps = max_timesteps
        
        # Define action space: Discrete action space (flattened from MultiDiscrete)
        # Total actions = ACTIONS_PER_POINT ^ NUM_CONTROL_POINTS, but we simplify to combinatorial
        # Use a single discrete action representing all combinations (5^10 = 9,765,625 is too large)
        # Instead, use a simpler discrete action space: 50 discrete actions representing
        # combinations of common control patterns
        self.action_space = spaces.Discrete(50)
        
        # Define observation space (610-dimensional continuous)
        # Grid features: 10x10 grid with 6 features per cell = 600
        # Global features: 10 additional features
        self.observation_space = spaces.Box(
            low=-100, high=200, shape=(610,), dtype=np.float32
        )
        
        # Initialize grid layout
        self._init_grid_layout()
        
        # State variables
        self.timestep = 0
        self.water_levels = np.zeros((self.GRID_SIZE, self.GRID_SIZE))
        self.pressure_readings = np.zeros((self.GRID_SIZE, self.GRID_SIZE))
        self.flow_rates = np.zeros((self.GRID_SIZE, self.GRID_SIZE))
        self.demand_levels = np.zeros((self.GRID_SIZE, self.GRID_SIZE))
        self.pipe_health = np.ones((self.GRID_SIZE, self.GRID_SIZE))
        self.leak_indicators = np.zeros((self.GRID_SIZE, self.GRID_SIZE))
        
        # Dynamic obstacles
        self.active_leaks = []
        self.equipment_failures = []
        
        # Metrics tracking
        self.total_water_consumed = 0
        self.total_water_leaked = 0
        self.demand_satisfaction_history = []
        
        # Rendering
        self.renderer = None
        if self.render_mode == "human":
            from environment.rendering import WaterNetworkRenderer
            self.renderer = WaterNetworkRenderer(self)
    
    def _init_grid_layout(self):
        """Initialize the fixed layout of the water network grid."""
        self.grid_layout = np.zeros((self.GRID_SIZE, self.GRID_SIZE), dtype=np.int32)
        
        # Place reservoirs (water sources) - top corners
        self.reservoirs = [(0, 2), (0, 7)]
        for pos in self.reservoirs:
            self.grid_layout[pos] = self.RESERVOIR
        
        # Place pumping stations (control points)
        self.pumping_stations = [(2, 2), (2, 7), (5, 4), (7, 2), (7, 7)]
        for pos in self.pumping_stations:
            self.grid_layout[pos] = self.PUMPING_STATION
        
        # Place demand zones (residential/commercial areas)
        self.demand_zones = [
            (3, 1), (3, 4), (3, 8),
            (6, 1), (6, 5), (6, 8),
            (9, 3), (9, 6)
        ]
        for pos in self.demand_zones:
            self.grid_layout[pos] = self.DEMAND_ZONE
        
        # Remaining cells are water nodes
        for i in range(self.GRID_SIZE):
            for j in range(self.GRID_SIZE):
                if self.grid_layout[i, j] == self.EMPTY:
                    self.grid_layout[i, j] = self.WATER_NODE
        
        # Define control point positions (10 total: 5 pumping stations + 5 key valves)
        self.control_points = self.pumping_stations + [
            (4, 0), (4, 5), (4, 9), (8, 3), (8, 7)  # Key valve positions
        ]
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)
        
        self.timestep = 0
        
        # Initialize water levels (reservoirs full, others varying)
        self.water_levels = np.random.uniform(40, 70, (self.GRID_SIZE, self.GRID_SIZE))
        for pos in self.reservoirs:
            self.water_levels[pos] = 100.0
        
        # Initialize pressure readings (normal range)
        self.pressure_readings = np.random.uniform(50, 80, (self.GRID_SIZE, self.GRID_SIZE))
        
        # Initialize flow rates (small initial flows)
        self.flow_rates = np.random.uniform(-5, 5, (self.GRID_SIZE, self.GRID_SIZE))
        
        # Initialize demand levels based on time of day
        hour = self.timestep % 24
        self.demand_levels = self._calculate_demand_pattern(hour)
        
        # Initialize pipe health (all healthy initially)
        self.pipe_health = np.ones((self.GRID_SIZE, self.GRID_SIZE))
        
        # No leaks initially
        self.leak_indicators = np.zeros((self.GRID_SIZE, self.GRID_SIZE))
        self.active_leaks = []
        self.equipment_failures = []
        
        # Reset metrics
        self.total_water_consumed = 0
        self.total_water_leaked = 0
        self.demand_satisfaction_history = []
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one timestep within the environment."""
        self.timestep += 1
        
        # Apply actions to control points
        self._apply_actions(action)
        
        # Update environment dynamics
        self._update_water_flow()
        self._update_demand()
        self._update_dynamic_obstacles()
        
        # Calculate reward
        reward = self._calculate_reward()
        
        # Check terminal conditions
        terminated = self._check_terminal_conditions()
        truncated = self.timestep >= self.max_timesteps
        
        # Get observation and info
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def _apply_actions(self, action: int):
        """Apply agent actions to control points.
        Convert single discrete action into control patterns."""
        # Map discrete action to control patterns
        # Action patterns: different strategies for water distribution
        
        # Extract control decisions from action number
        # Use modulo arithmetic to distribute action across control points
        for i, control_point in enumerate(self.control_points):
            # Each control point gets a specific action based on the discrete action
            action_type = (action + i) % self.ACTIONS_PER_POINT
            row, col = control_point
            
            if action_type == 0:  # No change
                pass
            elif action_type == 1:  # Increase flow
                self.flow_rates[row, col] = np.clip(self.flow_rates[row, col] + 5, -50, 50)
            elif action_type == 2:  # Decrease flow
                self.flow_rates[row, col] = np.clip(self.flow_rates[row, col] - 5, -50, 50)
            elif action_type == 3:  # Activate pump (increase pressure)
                if (row, col) in self.pumping_stations:
                    self.pressure_readings[row, col] = np.clip(self.pressure_readings[row, col] + 10, 0, 150)
            elif action_type == 4:  # Emergency shutdown (isolate section)
                self.flow_rates[row, col] = 0
                self.pressure_readings[row, col] *= 0.5
    
    def _update_water_flow(self):
        """Update water flow dynamics across the network."""
        # Simple diffusion model for water distribution
        new_water_levels = self.water_levels.copy()
        new_pressure = self.pressure_readings.copy()
        
        for i in range(self.GRID_SIZE):
            for j in range(self.GRID_SIZE):
                if self.grid_layout[i, j] == self.RESERVOIR:
                    # Reservoirs maintain high levels
                    new_water_levels[i, j] = 100.0
                    continue
                
                # Water flows from high pressure to low pressure neighbors
                neighbors = self._get_neighbors(i, j)
                pressure_diff = sum(self.pressure_readings[n] - self.pressure_readings[i, j] 
                                  for n in neighbors) / len(neighbors) if neighbors else 0
                
                flow_contribution = pressure_diff * 0.1 * self.pipe_health[i, j]
                new_water_levels[i, j] += flow_contribution + self.flow_rates[i, j] * 0.5
                
                # Apply demand consumption
                if self.grid_layout[i, j] == self.DEMAND_ZONE:
                    consumption = self.demand_levels[i, j] * 0.3
                    new_water_levels[i, j] -= consumption
                    self.total_water_consumed += consumption
                
                # Apply leak losses
                if self.leak_indicators[i, j] > 0:
                    leak_loss = self.leak_indicators[i, j] * 0.5
                    new_water_levels[i, j] -= leak_loss
                    self.total_water_leaked += leak_loss
                
                # Clip water levels
                new_water_levels[i, j] = np.clip(new_water_levels[i, j], 0, 100)
                
                # Update pressure based on water level
                new_pressure[i, j] = new_water_levels[i, j] * 0.8 + 20
        
        self.water_levels = new_water_levels
        self.pressure_readings = new_pressure
    
    def _update_demand(self):
        """Update demand patterns based on time of day."""
        hour = self.timestep % 24
        base_demand = self._calculate_demand_pattern(hour)
        
        # Add some randomness for realism
        noise = np.random.uniform(-5, 5, (self.GRID_SIZE, self.GRID_SIZE))
        self.demand_levels = np.clip(base_demand + noise, 0, 100)
    
    def _calculate_demand_pattern(self, hour: int) -> np.ndarray:
        """Calculate demand pattern based on time of day."""
        demand = np.ones((self.GRID_SIZE, self.GRID_SIZE)) * 30  # Base demand
        
        # Morning peak (7-9 AM)
        if 7 <= hour <= 9:
            demand *= 1.4
        # Evening peak (6-9 PM)
        elif 18 <= hour <= 21:
            demand *= 1.5
        # Night low demand
        elif 22 <= hour or hour <= 5:
            demand *= 0.6
        
        # Higher demand at demand zones
        for pos in self.demand_zones:
            demand[pos] *= 1.5
        
        return demand
    
    def _update_dynamic_obstacles(self):
        """Update dynamic obstacles (leaks, failures, etc.)."""
        # Spawn new leaks with small probability
        if np.random.random() < 0.02:  # 2% chance per step
            leak_pos = (np.random.randint(0, self.GRID_SIZE), np.random.randint(0, self.GRID_SIZE))
            if leak_pos not in self.reservoirs:  # Don't leak from reservoirs
                severity = np.random.uniform(5, 20)  # Leak severity
                self.active_leaks.append({'pos': leak_pos, 'severity': severity, 'age': 0})
                self.leak_indicators[leak_pos] = severity
        
        # Update existing leaks (grow over time if not addressed)
        for leak in self.active_leaks:
            leak['age'] += 1
            leak['severity'] *= 1.03  # Grow 3% per step
            self.leak_indicators[leak['pos']] = leak['severity']
        
        # Equipment failures (pumping stations)
        if np.random.random() < 0.005:  # 0.5% chance per step
            if self.pumping_stations:
                failed_station = self.pumping_stations[np.random.randint(0, len(self.pumping_stations))]
                self.equipment_failures.append({'pos': failed_station, 'duration': 50})
                self.pressure_readings[failed_station] *= 0.3  # Reduce pressure significantly
        
        # Recover from equipment failures over time
        self.equipment_failures = [f for f in self.equipment_failures if f['duration'] > 0]
        for failure in self.equipment_failures:
            failure['duration'] -= 1
        
        # Pipe degradation
        self.pipe_health -= np.random.uniform(0, 0.0001, (self.GRID_SIZE, self.GRID_SIZE))
        self.pipe_health = np.clip(self.pipe_health, 0.3, 1.0)
    
    def _calculate_reward(self) -> float:
        """
        Multi-objective reward function with proper scaling and clipping.
        All components normalized to [-1, 1] range.
        """
        reward = 0.0
        
        # 1. Water Conservation (30%) - normalized water level maintenance
        avg_water_level = np.mean(self.water_levels)
        target_level = 70.0
        conservation_score = 1.0 - min(abs(avg_water_level - target_level) / target_level, 1.0)
        conservation_reward = 0.30 * (2 * conservation_score - 1)  # Scale to [-0.3, 0.3]
        
        # 2. Demand Satisfaction (35%) - normalized demand meeting
        demand_satisfaction = []
        for pos in self.demand_zones:
            supply = self.water_levels[pos]
            demand = self.demand_levels[pos]
            if demand > 0:
                satisfaction = min(supply / demand, 1.0)
                demand_satisfaction.append(satisfaction)
        
        avg_satisfaction = np.mean(demand_satisfaction) if demand_satisfaction else 0.5
        satisfaction_reward = 0.35 * (2 * avg_satisfaction - 1)  # Scale to [-0.35, 0.35]
        self.demand_satisfaction_history.append(avg_satisfaction)
        
        # 3. Leak Response (20%) - normalized leak penalty
        num_leaks = len(self.active_leaks)
        leak_score = max(1.0 - num_leaks / 5.0, 0.0)  # Normalized: 0 leaks = 1.0, 5+ leaks = 0.0
        leak_reward = 0.20 * (2 * leak_score - 1)  # Scale to [-0.20, 0.20]
        
        # 4. Pressure Stability (10%) - normalized pressure variance
        pressure_std = np.std(self.pressure_readings)
        max_acceptable_std = 30.0
        pressure_score = max(1.0 - pressure_std / max_acceptable_std, 0.0)
        pressure_reward = 0.10 * (2 * pressure_score - 1)  # Scale to [-0.10, 0.10]
        
        # 5. Energy Efficiency (5%) - normalized pump usage
        avg_pressure = np.mean(self.pressure_readings)
        optimal_pressure = 70.0
        energy_score = 1.0 - min(abs(avg_pressure - optimal_pressure) / optimal_pressure, 1.0)
        energy_reward = 0.05 * (2 * energy_score - 1)  # Scale to [-0.05, 0.05]
        
        # Total reward (already bounded to approximately [-1, 1])
        reward = (conservation_reward + 
                 satisfaction_reward + 
                 leak_reward +
                 pressure_reward + 
                 energy_reward)
        
        # Final safety clip
        reward = np.clip(reward, -10.0, 10.0)
        
        return float(reward)
    
    def _check_terminal_conditions(self) -> bool:
        """Check if episode should terminate."""
        # Terminal if critical failure
        if np.mean(self.water_levels) < 10:  # Severe water shortage
            return True
        
        if len(self.active_leaks) > 10:  # Too many unaddressed leaks
            return True
        
        if np.any(self.pressure_readings < 20):  # Dangerously low pressure
            return True
        
        return False
    
    def _get_observation(self) -> np.ndarray:
        """Construct observation vector (610-dimensional)."""
        # Grid features (10x10 x 6 = 600)
        obs = np.concatenate([
            self.water_levels.flatten(),        # 100
            self.pressure_readings.flatten(),   # 100
            self.flow_rates.flatten(),          # 100
            self.demand_levels.flatten(),       # 100
            self.pipe_health.flatten(),         # 100
            self.leak_indicators.flatten()      # 100
        ])
        
        # Global features (10)
        global_features = np.array([
            self.timestep % 24,                           # Hour of day
            self.timestep % (24 * 7),                     # Day of week
            np.mean(self.water_levels),                   # Average water level
            np.mean(self.pressure_readings),              # Average pressure
            np.mean(self.demand_levels),                  # Average demand
            len(self.active_leaks),                       # Active leaks count
            self.total_water_consumed,                    # Cumulative consumption
            self.total_water_leaked,                      # Cumulative leakage
            np.mean(self.pipe_health),                    # Average pipe health
            len(self.equipment_failures)                  # Equipment failures count
        ])
        
        observation = np.concatenate([obs, global_features]).astype(np.float32)
        
        return observation
    
    def _get_info(self) -> Dict[str, Any]:
        """Return additional information about the environment state."""
        return {
            'timestep': self.timestep,
            'active_leaks': len(self.active_leaks),
            'equipment_failures': len(self.equipment_failures),
            'avg_water_level': float(np.mean(self.water_levels)),
            'avg_pressure': float(np.mean(self.pressure_readings)),
            'avg_demand_satisfaction': float(np.mean(self.demand_satisfaction_history[-10:])) if self.demand_satisfaction_history else 0.0,
            'total_water_leaked': float(self.total_water_leaked),
            'total_water_consumed': float(self.total_water_consumed)
        }
    
    def _get_neighbors(self, row: int, col: int) -> list:
        """Get valid neighboring cells (4-connected)."""
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            new_row, new_col = row + dr, col + dc
            if 0 <= new_row < self.GRID_SIZE and 0 <= new_col < self.GRID_SIZE:
                neighbors.append((new_row, new_col))
        return neighbors
    
    def render(self):
        """Render the environment."""
        if self.render_mode == "human":
            if self.renderer is None:
                from environment.rendering import WaterNetworkRenderer
                self.renderer = WaterNetworkRenderer(self)
            return self.renderer.render()
        elif self.render_mode == "rgb_array":
            if self.renderer is None:
                from environment.rendering import WaterNetworkRenderer
                self.renderer = WaterNetworkRenderer(self)
            return self.renderer.get_rgb_array()
        return None
    
    def close(self):
        """Clean up resources."""
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
