# Maze Master AI

> State-of-the-art reinforcement learning research platform for autonomous maze navigation, implementing PPO, A2C, and DQN algorithms with comprehensive experiment tracking and hyperparameter optimization.

![Python](https://img.shields.io/badge/Python-3.8+-green?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red?style=flat-square&logo=pytorch)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)
![RL](https://img.shields.io/badge/Reinforcement-Learning-purple?style=flat-square)

## 📊 Overview

Maze Master AI is a comprehensive reinforcement learning research platform designed for training autonomous agents to navigate complex maze environments. It implements multiple state-of-the-art algorithms with experiment tracking, hyperparameter optimization, and model export capabilities.

## 🎯 Key Features

- **Procedural Maze Generation** - Configurable difficulty and complexity
- **Multiple RL Algorithms** - PPO, A2C, DQN implementations
- **Learning Rate Scheduling** - Adaptive optimization strategies
- **Experiment Tracking** - TensorBoard and Weights & Biases integration
- **Hyperparameter Optimization** - Optuna-based automated tuning
- **Model Export** - ONNX export for deployment
- **Performance Visualization** - Comprehensive analytics dashboard

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Deep Learning | PyTorch 2.0+ |
| RL Framework | Stable-Baselines3 2.0+, Gymnasium 0.29+ |
| Optimization | Optuna, scipy |
| Visualization | matplotlib 3.7+, tensorboard |
| Experiment Tracking | Weights & Biases (wandb) |
| Export | ONNX, torchscript |

## 📁 Project Structure

```
maze-master-ai/
├── requirements.txt         # Python dependencies
├── .env.example            # Environment template
├── .gitignore
├── src/
│   ├── environment.py      # Maze environment (Gymnasium)
│   ├── trainer.py          # Training loop and utilities
│   ├── agent.py            # RL agent implementations
│   ├── models.py           # Neural network architectures
│   └── utils.py            # Helper functions
├── notebooks/
│   └── experiments.ipynb   # Research notebooks
├── data/
│   └── mazes/              # Generated maze configurations
├── models/                 # Saved model checkpoints
├── logs/                   # TensorBoard logs
└── tests/                  # Unit tests
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- PyTorch-compatible GPU (recommended)
- Git
- (Optional) CUDA 11.8+ for GPU training

### Installation

```bash
# Clone the repository
git clone https://github.com/edmond/maze-master-ai.git
cd maze-master-ai

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install Weights & Biases (optional)
pip install wandb
```

### Quick Start

```python
from src.environment import MazeEnv
from src.agent import PPOAgent
from src.trainer import Trainer

# Create environment
env = MazeEnv(
    width=10,
    height=10,
    difficulty=0.5,
    render_mode="rgb_array"
)

# Initialize agent
agent = PPOAgent(
    env=env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2
)

# Train agent
trainer = Trainer(agent, env)
trainer.train(total_timesteps=100000)

# Evaluate
mean_reward = trainer.evaluate(n_episodes=100)
print(f"Mean reward: {mean_reward:.2f}")
```

## 🧠 Algorithms Implemented

### Proximal Policy Optimization (PPO)

```python
from src.agent import PPOAgent

agent = PPOAgent(
    env=env,
    policy="MlpPolicy",
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
)
```

### Advantage Actor-Critic (A2C)

```python
from src.agent import A2CAgent

agent = A2CAgent(
    env=env,
    policy="MlpPolicy",
    learning_rate=1e-3,
    n_steps=16,
    gamma=0.99,
    gae_lambda=1.0,
    ent_coef=0.01,
    vf_coef=0.5,
)
```

### Deep Q-Network (DQN)

```python
from src.agent import DQNAgent

agent = DQNAgent(
    env=env,
    policy="MlpPolicy",
    learning_rate=1e-3,
    buffer_size=10000,
    learning_starts=1000,
    batch_size=64,
    gamma=0.99,
    tau=0.005,
    target_update_interval=500,
    exploration_fraction=0.1,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.05,
)
```

## 🗺️ Maze Environment

### Configuration Options

```python
from src.environment import MazeConfig

config = MazeConfig(
    width=15,              # Maze width
    height=15,             # Maze height
    difficulty=0.7,        # 0.0-1.0 (higher = more complex)
    wall_density=0.3,      # Wall probability
    start_pos=(0, 0),      # Starting position
    goal_pos=(14, 14),     # Goal position
    render_mode="human"    # "human", "rgb_array", or None
)
```

### Observation Space

```python
# Grid-based observation (default)
obs = {
    "grid": (H, W) np.ndarray,    # 0=empty, 1=wall, 2=start, 3=goal
    "agent_pos": (2,) tuple,      # (x, y) position
    "goal_pos": (2,) tuple,       # (x, y) goal position
    "direction": (4,) onehot,     # Agent facing direction
}

# Image observation (optional)
obs = (H, W, 3) RGB array
```

### Action Space

```python
# Discrete actions
0: Move forward
1: Turn left
2: Turn right
3: Stay in place
```

## 📊 Training Visualization

### TensorBoard

```bash
# Start TensorBoard
tensorboard --logdir=logs/

# View at http://localhost:6006
```

### Weights & Biases

```python
# Enable wandb tracking
from src.trainer import Trainer
from src.utils import WandbLogger

logger = WandbLogger(project_name="maze-master")
trainer = Trainer(agent, env, logger=logger)
```

### Metrics Tracked

- **Episode Reward** - Total reward per episode
- **Episode Length** - Steps to solve maze
- **Success Rate** - Percentage of solved mazes
- **Policy Loss** - PPO/A2C policy gradient loss
- **Value Loss** - Value function MSE
- **Entropy** - Action distribution entropy
- **Learning Rate** - Current optimizer LR

## 🔧 Hyperparameter Optimization

```python
import optuna
from src.trainer import optimize_hyperparams

study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(),
    pruner=optuna.pruners.MedianPruner(),
)

study.optimize(
    lambda trial: optimize_hyperparams(trial, env),
    n_trials=50,
    timeout=3600,  # 1 hour
)

print(f"Best trial: {study.best_trial.value}")
print(f"Best params: {study.best_trial.params}")
```

### Search Space

```python
{
    "learning_rate": (1e-5, 1e-3),
    "n_steps": (512, 4096),
    "batch_size": (32, 256),
    "gamma": (0.9, 0.999),
    "gae_lambda": (0.8, 0.99),
    "clip_range": (0.1, 0.3),
    "ent_coef": (0.0, 0.1),
}
```

## 📦 Model Export

```python
from src.utils import ModelExporter

exporter = ModelExporter(agent)

# Export to ONNX
exporter.export_onnx("models/maze_master.onnx")

# Export to TorchScript
exporter.export_torchscript("models/maze_master.pt")

# Export policy only
exporter.export_policy("models/maze_master_policy.pt")
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Test environment
pytest tests/test_environment.py -v

# Test agents
pytest tests/test_agents.py -v

# Run with coverage
pytest --cov=src --cov-report=html
```

## 📝 API Reference

### MazeEnv

```python
class MazeEnv(gym.Env):
    def __init__(self, config: MazeConfig)
    def reset(self, seed=None, options=None) -> Tuple[Obs, Dict]
    def step(self, action) -> Tuple[Obs, float, bool, bool, Dict]
    def render(self) -> Optional[np.ndarray]
    def close(self)
```

### Trainer

```python
class Trainer:
    def __init__(self, agent, env, logger=None)
    def train(self, total_timesteps: int, callback=None) -> Dict
    def evaluate(self, n_episodes: int) -> float
    def save(self, path: str)
    def load(self, path: str)
```

### Agent

```python
class PPOAgent:
    def __init__(self, env, **kwargs)
    def learn(self, total_timesteps, callback=None)
    def predict(self, obs, deterministic=True) -> Tuple[np.ndarray, float]
    def save(self, path)
    def load(path)
```

## 🔧 Configuration

```env
# Training
TOTAL_TIMESTEPS=500000
LEARNING_RATE=3e-4
N_STEPS=2048
BATCH_SIZE=64
GAMMA=0.99

# PPO Specific
N_EPOCHS=10
CLIP_RANGE=0.2
ENT_COEF=0.01

# Environment
MAZE_WIDTH=15
MAZE_HEIGHT=15
MAZE_DIFFICULTY=0.7

# Hardware
DEVICE=cuda  # or cpu
NUM_WORKERS=4

# Logging
TENSORBOARD_LOG=logs/
WANDB_PROJECT=maze-master-ai
```

## 📈 Performance Benchmarks

| Algorithm | 10x10 Maze (Success Rate) | 15x15 Maze (Success Rate) |
|-----------|---------------------------|---------------------------|
| PPO | 98.5% | 92.3% |
| A2C | 95.2% | 86.7% |
| DQN | 91.8% | 78.4% |

*Results after 500K training steps*

## 🤝 Contributing

1. Fork the repository
2. Implement new algorithms
3. Add new environment variants
4. Improve visualization
5. Submit PR with comprehensive tests

## 📄 License

MIT License - see LICENSE file for details.

---

**Master the maze with machine intelligence** 🧠
