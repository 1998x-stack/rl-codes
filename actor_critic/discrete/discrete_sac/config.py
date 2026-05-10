"""Discrete SAC — Soft Actor-Critic for discrete actions configuration"""

# Default hyperparameters
config = {
    "hidden_sizes": [64, 64],
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "tau": 0.005,
    "alpha": 0.2,
    "batch_size": 64,
    "buffer_size": 100000,
    "entropy_target_scale": 0.98,
    "alpha_lr": 3e-4,
}

# Environment-specific overrides
env_configs = {
    "CartPole-v1": {
        "hidden_sizes": [64, 64],
        "learning_rate": 3e-4,
        "batch_size": 64,
    },
    "LunarLander-v3": {
        "hidden_sizes": [128, 128],
        "learning_rate": 3e-4,
        "batch_size": 128,
        "buffer_size": 500000,
    },
}
