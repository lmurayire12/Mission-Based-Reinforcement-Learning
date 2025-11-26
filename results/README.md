# Results Directory

This directory will contain all experiment results, analysis, and visualizations.

## Generated Files

After running experiments and analysis, you'll find:

### Training Results
- `{algorithm}_results.json` - Raw training data per algorithm
- `training_metrics.csv` - Aggregated training metrics

### Hyperparameter Search
- `hyperparameter_search/` - Optuna study results
  - `dqn_*.json` - DQN search results
  - `reinforce_*.json` - REINFORCE search results
  - `ppo_*.json` - PPO search results
  - `a2c_*.json` - A2C search results
- `hyperparameter_search_summary.json` - Overall summary
- `hyperparameter_results.csv` - Table for report

### Visualizations
- `cumulative_rewards.png` - 4-subplot figure of rewards over episodes
- `training_stability.png` - Loss/entropy curves for all algorithms
- `convergence_comparison.png` - Episodes to converge comparison
- `generalization_results.png` - Performance on unseen states
- `algorithm_comparison.csv` - Performance metrics table

### Evaluation Results
- `evaluation/` - Detailed evaluation results
  - `{algorithm}_eval_results.json` - Per-algorithm evaluation
  - `scenario_comparison.csv` - Performance across 5 scenarios
  - `generalization_metrics.csv` - Unseen state performance

## How to Generate

### 1. Run Training
```bash
python training/dqn_training.py
python training/reinforce_training.py
python training/pg_training.py --algorithm ppo
python training/pg_training.py --algorithm a2c
```

### 2. Run Hyperparameter Search
```bash
python training/hyperparameter_search.py --algorithm all --n-trials 10
```

### 3. Generate Analysis
```bash
python generate_analysis.py
```

## For the Report

The following files are directly usable in your report:

1. **Hyperparameter Tables**: `hyperparameter_results.csv` - Already formatted with 10 rows per algorithm
2. **Comparison Plots**: `cumulative_rewards.png`, `training_stability.png`, `convergence_comparison.png`
3. **Performance Table**: `algorithm_comparison.csv` - Mean rewards, DSR, WCE, LRT, uptime
4. **Evaluation Results**: `evaluation/scenario_comparison.csv` - Performance across different scenarios

## Metrics Tracked

### Training Metrics
- Episode rewards (cumulative)
- Episode lengths
- Policy loss / Value loss
- Exploration epsilon (DQN)
- Policy entropy (PG methods)
- Learning rate (if adaptive)

### Evaluation Metrics
- **DSR** (Demand Satisfaction Rate): % of demand met
- **WCE** (Water Conservation Efficiency): % reduction in consumption
- **LRT** (Leak Response Time): Average steps to respond to leaks
- **Uptime**: % of time without critical failures
- **Mean Episode Reward**: Average cumulative reward
- **Episode Length**: Steps per episode

### Hyperparameter Search Metrics
- Best trial reward
- Convergence speed
- Stability (reward variance)
- Generalization (performance on test scenarios)

## Notes

- All JSON files are human-readable and can be parsed for custom analysis
- CSV files can be opened in Excel/Google Sheets for easy viewing
- PNG files are high-resolution (300 DPI) suitable for reports
- Results are automatically timestamped to avoid overwrites
