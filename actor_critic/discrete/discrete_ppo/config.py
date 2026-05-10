"""Discrete PPO — configuration"""

# Default hyperparameters
config = {
    "hidden_sizes": [64, 64],
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_epsilon": 0.2,
    "epochs": 4,
    "mini_batch_size": 64,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "max_grad_norm": 0.5,
    "buffer_size": 2048,
}

# Environment-specific overrides
env_configs = {
    "CartPole-v1": {
        "learning_rate": 3e-4,
        "gamma": 0.99,
        "clip_epsilon": 0.2,
    },
    "LunarLander-v3": {
        "learning_rate": 3e-4,
        "gamma": 0.99,
        "epochs": 4,
        "clip_epsilon": 0.2,
        "hidden_sizes": [128, 128],
    },
}
