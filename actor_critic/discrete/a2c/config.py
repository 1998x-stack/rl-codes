"""A2C — Advantage Actor-Critic configuration"""

# Default hyperparameters
config = {
    "hidden_sizes": [64, 64],
    "learning_rate": 7e-4,
    "gamma": 0.99,
    "gae_lambda": 1.0,       # λ=1.0 for simple TD advantage; set to 0.95 for GAE
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "max_grad_norm": 0.5,
    "buffer_size": 2048,
}

# Environment-specific overrides
env_configs = {
    "CartPole-v1": {
        "learning_rate": 7e-4,
        "gamma": 0.99,
        "entropy_coef": 0.01,
    },
    "LunarLander-v3": {
        "learning_rate": 5e-4,
        "gamma": 0.99,
        "entropy_coef": 0.005,
        "hidden_sizes": [128, 128],
    },
}
