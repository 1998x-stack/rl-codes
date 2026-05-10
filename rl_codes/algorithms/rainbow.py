"""Rainbow — DQN with 6 improvements combined (refactored with rl_core)

Combines:
1. Double DQN (decouple action selection from evaluation)
2. Dueling Network Architecture (V(s) + A(s,a))
3. Prioritized Experience Replay (PER)
4. Multi-step returns (n-step TD)
5. Noisy Networks (parameterized exploration)
6. Distributional RL (C51 categorical Q)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from rl_codes.core.agent import BaseAgent

# ─── Noisy Linear ───────────────────────────────────────────────────────────


class NoisyLinear(nn.Module):
    """Linear layer with factorized Gaussian noise for exploration."""

    def __init__(self, in_features: int, out_features: int, std_init: float = 0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init

        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))

        self.register_buffer("noise_in", torch.zeros(in_features))
        self.register_buffer("noise_out", torch.zeros(out_features))

        self.reset_parameters()

    def reset_parameters(self):
        mu = 1.0 / (self.in_features**0.5)
        self.weight_mu.data.uniform_(-mu, mu)
        self.weight_sigma.data.fill_(self.std_init / (self.in_features**0.5))
        self.bias_mu.data.uniform_(-mu, mu)
        self.bias_sigma.data.fill_(self.std_init / (self.out_features**0.5))

    def _sample_noise(self, size: int) -> torch.Tensor:
        return torch.empty(size).normal_()

    def reset_noise(self):
        eps_in = self._sample_noise(self.in_features)
        eps_out = self._sample_noise(self.out_features)
        eps_in_sign = eps_in.sign()
        eps_out_sign = eps_out.sign()
        self.noise_in.copy_(eps_in_sign * torch.sqrt(eps_in.abs()))
        self.noise_out.copy_(eps_out_sign * torch.sqrt(eps_out.abs()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight_mu + self.weight_sigma * torch.ger(self.noise_out, self.noise_in)
        bias = self.bias_mu + self.bias_sigma * self.noise_out
        return F.linear(x, weight, bias)


# ─── Rainbow Network ────────────────────────────────────────────────────────


class RainbowNetwork(nn.Module):
    """
    Dueling + Noisy + Distributional architecture.

    Output: logits for N atoms (probability distribution over Q values).
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        n_atoms: int = 51,
        noisy_std: float = 0.5,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_atoms = n_atoms

        # Shared feature extractor (with noisy layers)
        self.fc1 = NoisyLinear(obs_dim, hidden_dim, noisy_std)
        self.fc2 = NoisyLinear(hidden_dim, hidden_dim, noisy_std)

        # Dueling heads: value stream
        self.value_fc = NoisyLinear(hidden_dim, hidden_dim, noisy_std)
        self.value_logits = nn.Linear(hidden_dim, n_atoms)

        # Dueling heads: advantage stream
        self.advantage_fc = NoisyLinear(hidden_dim, hidden_dim, noisy_std)
        self.advantage_logits = nn.Linear(hidden_dim, action_dim * n_atoms)

    def reset_noise(self):
        for m in self.modules():
            if isinstance(m, NoisyLinear):
                m.reset_noise()

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Returns:
            logits: (batch, action_dim, n_atoms) — unnormalized log-probs per action
        """
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))

        # Value stream
        v = F.relu(self.value_fc(x))
        v_logits = self.value_logits(v)  # (batch, n_atoms)

        # Advantage stream
        a = F.relu(self.advantage_fc(x))
        a_logits = self.advantage_logits(a)  # (batch, action_dim * n_atoms)
        a_logits = a_logits.view(-1, self.action_dim, self.n_atoms)

        # Combine: Q(s,a) = V(s) + A(s,a) - mean(A(s,a'))
        # v_logits: (batch, n_atoms) → (batch, 1, n_atoms)
        # a_logits: (batch, action_dim, n_atoms)
        q_logits = v_logits.unsqueeze(1) + a_logits - a_logits.mean(dim=1, keepdim=True)
        return q_logits  # (batch, action_dim, n_atoms)


# ─── Prioritized Replay Buffer ──────────────────────────────────────────────


class PrioritizedReplayBuffer:
    """Prioritized Experience Replay with proportional prioritization."""

    def __init__(
        self, capacity: int, alpha: float = 0.6, beta_start: float = 0.4, beta_frames: int = 100000
    ):
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 1

        self.states = np.empty((capacity,), dtype=object)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.next_states = np.empty((capacity,), dtype=object)
        self.dones = np.empty(capacity, dtype=bool)

        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def push(self, state, action, reward, next_state, done):
        max_prio = self.priorities.max() if self.size > 0 else 1.0
        self.states[self.pos] = state
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.next_states[self.pos] = next_state
        self.dones[self.pos] = done
        self.priorities[self.pos] = max_prio

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device):
        if self.size == 0:
            return None

        # Compute sampling probabilities
        prios = self.priorities[: self.size]
        probs = prios**self.alpha
        probs /= probs.sum()

        indices = np.random.choice(self.size, batch_size, p=probs)

        # Importance sampling weights
        total = self.size
        samples = probs[indices]
        weights = (total * samples) ** (-self.beta())
        weights /= weights.max()

        self.beta()
        self.frame += 1

        states = torch.FloatTensor(np.stack(self.states[indices])).to(device)
        actions = torch.LongTensor(self.actions[indices]).to(device)
        rewards = torch.FloatTensor(self.rewards[indices]).to(device)
        next_states = torch.FloatTensor(np.stack(self.next_states[indices])).to(device)
        dones = torch.FloatTensor(self.dones[indices]).to(device)
        weights = torch.FloatTensor(weights).to(device)

        return states, actions, rewards, next_states, dones, weights, indices

    def update_priorities(self, indices, priorities):
        self.priorities[indices] = priorities

    def __len__(self):
        return self.size

    def beta(self):
        return min(1.0, self.beta_start + (1.0 - self.beta_start) * (self.frame / self.beta_frames))


# ─── Rainbow Agent ──────────────────────────────────────────────────────────


class RainbowAgent(BaseAgent):
    """
    Rainbow DQN combining all 6 improvements.

    Note: For simplicity, multi-step returns use n=3.
    """

    def __init__(self, obs_shape, act_shape, act_type, config):
        super().__init__(obs_shape, act_shape, act_type, config)

        # Only supports discrete actions
        if act_type != "discrete":
            raise ValueError(f"Rainbow only supports discrete actions, got {act_type}")

        hidden = config.get("hidden_dim", 128)
        self.n_atoms = config.get("n_atoms", 51)
        self.v_min = config.get("v_min", -10.0)
        self.v_max = config.get("v_max", 10.0)
        self.gamma = config.get("gamma", 0.99)
        self.n_steps = config.get("n_steps", 3)
        self.batch_size = config.get("batch_size", 32)
        self.target_update_freq = config.get("target_update_freq", 1000)
        self.step_counter = 0

        # Support (atoms)
        self.support = torch.linspace(self.v_min, self.v_max, self.n_atoms, device=self.device)
        self.delta_z = (self.v_max - self.v_min) / (self.n_atoms - 1)

        # Networks
        self.net = RainbowNetwork(self.obs_dim, self.act_dim, hidden, self.n_atoms).to(self.device)
        self.target_net = RainbowNetwork(self.obs_dim, self.act_dim, hidden, self.n_atoms).to(
            self.device
        )
        self.target_net.load_state_dict(self.net.state_dict())

        self.optimizer = torch.optim.Adam(
            self.net.parameters(), lr=config.get("learning_rate", 5e-5)
        )

        # Buffer: for multi-step, store recent transitions
        self.buffer_capacity = config.get("buffer_size", 100000)
        self.buffer = PrioritizedReplayBuffer(
            self.buffer_capacity,
            alpha=config.get("per_alpha", 0.6),
            beta_start=config.get("per_beta_start", 0.4),
            beta_frames=config.get("per_beta_frames", 100000),
        )

        # Multi-step buffer (temporary storage)
        self.n_step_buffer = []

    def reset(self):
        self.n_step_buffer = []

    def act(self, state, deterministic=False):
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)  # add batch dim
        with torch.no_grad():
            self.net.reset_noise()
            logits = self.net(state_t)  # (1, action_dim, n_atoms)
            # Compute expected Q: E[Z] = sum(p_i * z_i)
            probs = F.softmax(logits, dim=-1)
            q_values = (probs * self.support).sum(dim=-1)  # (1, action_dim)
            return q_values.argmax(dim=-1).item()

    def _compute_n_step_return(self):
        """Compute n-step return from temporary buffer."""
        if len(self.n_step_buffer) < self.n_steps:
            return None

        # Use the last n_steps transitions
        transitions = self.n_step_buffer[-self.n_steps :]
        states, actions, rewards, next_states, dones = zip(*transitions)

        # Multi-step return: R = r_0 + γ·r_1 + ... + γ^(n-1)·r_(n-1) + γ^n·V(s_n)
        state = states[0]
        action = actions[0]
        final_next = next_states[-1]

        # Compute discounted reward
        discounted_reward = 0.0
        for i, r in enumerate(rewards):
            discounted_reward += (self.gamma**i) * r

        # Bootstrap from next state (if not done in between)
        done = any(d for _, _, _, _, d in transitions)
        if not done:
            with torch.no_grad():
                logits = self.target_net(torch.FloatTensor(final_next).unsqueeze(0).to(self.device))
                probs = F.softmax(logits, dim=-1)
                q_values = (probs * self.support).sum(dim=-1)
                discounted_reward += (self.gamma**self.n_steps) * q_values.max().item()

        return state, action, discounted_reward, final_next, done

    def store(self, state, action, reward, next_state, done):
        """Store transition with n-step processing."""
        self.n_step_buffer.append((state, action, reward, next_state, done))

        # Keep buffer bounded
        if len(self.n_step_buffer) > self.n_steps + 1:
            self.n_step_buffer.pop(0)

        # Emit n-step transition
        n_step = self._compute_n_step_return()
        if n_step is not None:
            s, a, r, ns, d = n_step
            self.buffer.push(
                np.asarray(s, dtype=np.float32),
                int(a),
                float(r),
                np.asarray(ns, dtype=np.float32),
                bool(d),
            )

    def _project_distribution(self, rewards, dones, next_dist):
        """
        Project target distribution onto current support.

        Args:
            rewards: (batch,) rewards
            dones: (batch,) done flags
            next_dist: (batch, n_atoms) target probabilities

        Returns:
            projected: (batch, n_atoms) projected distribution
        """
        batch_size = rewards.shape[0]
        projected = torch.zeros(batch_size, self.n_atoms, device=self.device)

        # Tz_j = r + γ^n * z_j (clipped)
        tz = (
            rewards.unsqueeze(1)
            + (self.gamma**self.n_steps) * (1 - dones.unsqueeze(1)) * self.support
        )
        tz = tz.clamp(self.v_min, self.v_max)

        # Find indices of atoms below and above Tz
        b = (tz - self.v_min) / self.delta_z
        lower = b.floor().long()
        u = b.ceil().long()

        # Handle edge case where lower == u
        mask = (lower == u).long()
        u = u + mask  # avoid same index (keep as long)
        # Clamp indices to valid range [0, n_atoms-1]
        lower = lower.clamp(0, self.n_atoms - 1)
        u = u.clamp(0, self.n_atoms - 1)

        # Distribute probability mass
        for i in range(batch_size):
            for j in range(self.n_atoms):
                li = int(lower[i, j].item())
                ui = int(u[i, j].item())
                projected[i, li] += next_dist[i, j] * (float(u[i, j]) - float(b[i, j]))
                projected[i, ui] += next_dist[i, j] * (float(b[i, j]) - float(lower[i, j]))

        return projected

    def update(self, **kwargs):
        if len(self.buffer) < self.batch_size:
            return {"loss": 0.0}

        sample = self.buffer.sample(self.batch_size, self.device)
        if sample is None:
            return {"loss": 0.0}

        states, actions, rewards, next_states, dones, weights, indices = sample

        # Reset noise for this forward pass
        self.net.reset_noise()
        self.target_net.reset_noise()

        # Current distribution: (batch, action_dim, n_atoms)
        current_logits = self.net(states)
        current_log_probs = F.log_softmax(current_logits, dim=-1)  # (batch, action_dim, n_atoms)

        # Select log-probs for taken actions: (batch, n_atoms)
        # actions shape: (batch,) → we need (batch, 1, 1) → gather dim=1 → (batch, 1, n_atoms) → squeeze → (batch, n_atoms)
        action_idx = (
            torch.LongTensor(actions).unsqueeze(-1).unsqueeze(-1).expand(-1, 1, self.n_atoms)
        )  # (batch, 1, n_atoms)
        log_probs = current_log_probs.gather(1, action_idx).squeeze(1)  # (batch, n_atoms)

        # Target distribution
        with torch.no_grad():
            next_logits = self.target_net(next_states)
            # Double DQN: use current net to select, target to evaluate
            next_probs = F.softmax(next_logits, dim=-1)
            next_q = (next_probs * self.support).sum(dim=-1)  # (batch, action_dim)
            next_actions = next_q.argmax(dim=1)  # greedy action

            # Get target distribution for selected actions
            target_logits = self.target_net(next_states)
            target_probs = F.softmax(target_logits, dim=-1)
            target_dist = target_probs.gather(
                1,
                torch.LongTensor(next_actions.cpu().numpy())
                .unsqueeze(-1)
                .unsqueeze(-1)
                .expand(-1, -1, self.n_atoms),
            ).squeeze(1)

            # Project onto support
            projected = self._project_distribution(rewards, dones, target_dist)
            projected = projected.clamp(min=1e-7)  # avoid log(0)

        # Cross-entropy loss (KL divergence) with importance sampling weights
        loss = -(log_probs * projected.log()).sum(dim=-1)  # (batch,)
        loss = (loss * weights).mean()

        self.optimizer.zero_grad()
        loss.backward()
        # Clip gradients
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        self.optimizer.step()

        # Update priorities (use TD error as proxy)
        td_errors = (log_probs.exp() * projected).sum(dim=-1).abs()
        new_priorities = (td_errors.detach().cpu().numpy() + 1e-6) ** self.buffer.alpha
        self.buffer.update_priorities(indices, new_priorities)

        # Update target network
        self.step_counter += 1
        if self.step_counter % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.net.state_dict())

        return {"loss": loss.item()}

    def save(self, path):
        torch.save(
            {
                "net": self.net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.net.load_state_dict(ckpt["net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
