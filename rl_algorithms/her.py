"""HER — Hindsight Experience Replay (refactored with rl_core)

For goal-conditioned environments. Relabels failed goals with actually achieved states.
Simplified: implements goal relabeling for environments with goal info.

For non-goal environments (e.g., Pendulum), wraps observations to include
an implicit goal (e.g., target angle = 0 for pendulum).
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from rl_core.agent import BaseAgent
from rl_core.networks import MLP
from rl_core.buffer import ReplayBuffer
from rl_core.tanh import squash, log_prob_correction


class HERBuffer:
    """
    Hindsight Experience Replay Buffer.

    Stores (state, action, reward, next_state, done, goal, achieved_goal).
    On sampling, creates additional transitions with relabeled goals.
    """

    def __init__(self, capacity=1000000, future_k=4, strategy="future"):
        self.capacity = capacity
        self.future_k = future_k  # number of future states to sample for relabeling
        self.strategy = strategy  # "future" or "final"
        self.pos = 0
        self.size = 0

        self.states = None
        self.actions = None
        self.rewards = None
        self.next_states = None
        self.dones = None
        self.goals = None
        self.achieved_goals = None

    def push(self, state, action, reward, next_state, done, goal=None, achieved_goal=None):
        s = np.asarray(state)
        a = np.asarray(action)
        ns = np.asarray(next_state)
        g = np.asarray(goal) if goal is not None else np.zeros_like(s[:1])
        ag = np.asarray(achieved_goal) if achieved_goal is not None else np.zeros_like(s[:1])

        if self.states is None:
            self.states = np.empty((self.capacity, *s.shape), dtype=s.dtype)
            self.actions = np.empty((self.capacity, *a.shape), dtype=a.dtype)
            self.rewards = np.empty(self.capacity, dtype=np.float32)
            self.next_states = np.empty((self.capacity, *ns.shape), dtype=ns.dtype)
            self.dones = np.empty(self.capacity, dtype=bool)
            self.goals = np.empty((self.capacity, *g.shape), dtype=g.dtype)
            self.achieved_goals = np.empty((self.capacity, *ag.shape), dtype=ag.dtype)

        self.states[self.pos] = s
        self.actions[self.pos] = a
        self.rewards[self.pos] = reward
        self.next_states[self.pos] = ns
        self.dones[self.pos] = done
        self.goals[self.pos] = g
        self.achieved_goals[self.pos] = ag

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, her_ratio=0.5):
        """Sample with HER relabeling."""
        n_her = int(batch_size * her_ratio)
        n_normal = batch_size - n_her

        indices = np.random.randint(0, self.size, size=batch_size)

        states = self.states[indices].copy()
        actions = self.actions[indices]
        rewards = self.rewards[indices].copy()
        next_states = self.next_states[indices].copy()
        dones = self.dones[indices]
        goals = self.goals[indices].copy()

        # HER relabeling: replace goals with future achieved goals
        if n_her > 0:
            her_indices = indices[:n_her]
            for idx in her_indices:
                # Sample a future index from the same episode
                future_idx = np.random.randint(idx, min(idx + self.future_k + 1, self.size))
                new_goal = self.achieved_goals[future_idx].copy()
                goals[idx] = new_goal

        # For goal-augmented observations: replace goal in state vector
        # Assumes goal is appended to observation: obs = [state_features, goal]
        return states, actions, rewards, next_states, dones, goals

    def __len__(self):
        return self.size


class HERAgent(BaseAgent):
    """
    Hindsight Experience Replay for goal-conditioned learning.

    Wraps observations with goals. For Pendulum-v1 (no explicit goal),
    the goal is implicitly "upright" (angle=0, angular_velocity=0).

    Uses SAC-style actor-critic with HER relabeling.
    """

    def __init__(self, obs_shape, act_shape, act_type, config):
        super().__init__(obs_shape, act_shape, act_type, config)

        hidden = config.get("hidden_sizes", [256, 256])
        self.action_high = config.get("action_high", 1.0)

        # Goal dimension: default to same as obs for simplicity
        self.goal_dim = config.get("goal_dim") or self.obs_dim

        # Augmented input dimension: obs + goal
        self.aug_dim = self.obs_dim + self.goal_dim

        # Actor: (state, goal) -> action distribution
        self.actor_mean = MLP(self.aug_dim, hidden, self.act_dim).to(self.device)
        self.actor_log_std = MLP(self.aug_dim, hidden, self.act_dim).to(self.device)

        # Dual critics: (state, goal, action) -> Q
        self.critic1 = MLP(self.aug_dim + self.act_dim, hidden, 1).to(self.device)
        self.critic2 = MLP(self.aug_dim + self.act_dim, hidden, 1).to(self.device)
        self.target_critic1 = MLP(self.aug_dim + self.act_dim, hidden, 1).to(self.device)
        self.target_critic2 = MLP(self.aug_dim + self.act_dim, hidden, 1).to(self.device)
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        self.actor_opt = optim.Adam(
            list(self.actor_mean.parameters()) + list(self.actor_log_std.parameters()),
            lr=config.get("learning_rate", 3e-4),
        )
        self.critic_opt = optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=config.get("learning_rate", 3e-4),
        )

        # HER-specific buffer
        self.buffer_capacity = config.get("buffer_size", 1000000)
        self.future_k = config.get("future_k", 4)
        self.her_ratio = config.get("her_ratio", 0.5)

        # Use standard replay buffer; we handle HER relabeling in store
        self.buffer = ReplayBuffer(self.buffer_capacity)

        self.gamma = config.get("gamma", 0.99)
        self.tau = config.get("tau", 0.005)
        self.alpha = config.get("alpha", 0.2)
        self.batch_size = config.get("batch_size", 256)

        # Episode storage for relabeling
        self._episode_transitions = []
        self._goal = np.zeros(self.goal_dim, dtype=np.float32)  # init with zeros

    def reset(self):
        """Reset at episode start — store episode data with relabeled goals."""
        if len(self._episode_transitions) > 1 and self._goal is not None:
            # Extract achieved goals from next_states
            for i, (s, a, r, ns, d) in enumerate(self._episode_transitions):
                # HER relabeling: try multiple future goals
                achieved = self._extract_achieved_goal(ns)
                self.buffer.push(
                    np.asarray(s), np.asarray(a), r, np.asarray(ns), d
                )

                # Future relabeling
                for j in range(i + 1, min(i + 1 + self.future_k, len(self._episode_transitions))):
                    future_achieved = self._extract_achieved_goal(
                        self._episode_transitions[j][3]  # next_state
                    )
                    new_reward = self._compute_reward(ns, future_achieved)
                    self.buffer.push(
                        np.asarray(s), np.asarray(a), new_reward, np.asarray(ns), d
                    )

        self._episode_transitions = []
        self._goal = np.zeros(self.goal_dim)

    def _extract_achieved_goal(self, state):
        """Extract achieved goal from state. For Pendulum: [cos(theta), sin(theta)]."""
        if self.obs_dim >= 2:
            return np.asarray(state[:self.goal_dim], dtype=np.float32)
        return np.asarray(state, dtype=np.float32)

    def _compute_reward(self, state, goal):
        """Compute reward based on distance to goal."""
        achieved = self._extract_achieved_goal(state)
        dist = np.linalg.norm(achieved - goal)
        return -dist  # negative distance as reward

    def _augment_obs(self, state, goal):
        """Concatenate state and goal."""
        return np.concatenate([np.asarray(state, dtype=np.float32),
                               np.asarray(goal, dtype=np.float32)])

    def set_goal(self, goal):
        """Set the current episode goal."""
        self._goal = np.asarray(goal, dtype=np.float32)

    def act(self, state, deterministic=False):
        aug = self._augment_obs(state, self._goal)
        state_t = torch.FloatTensor(aug).to(self.device)
        with torch.no_grad():
            mean = self.actor_mean(state_t)
            log_std = torch.clamp(self.actor_log_std(state_t), -20, 2)
            std = torch.exp(log_std)
            dist = torch.distributions.Normal(mean, std)

            if deterministic:
                z = mean
            else:
                z = dist.rsample()

            action = squash(z, self.action_high)
        return action.detach().cpu().numpy()

    def _sample_action(self, states_aug):
        """Sample actions with log-prob correction for training."""
        mean = self.actor_mean(states_aug)
        log_std = torch.clamp(self.actor_log_std(states_aug), -20, 2)
        std = torch.exp(log_std)
        dist = torch.distributions.Normal(mean, std)
        z = dist.rsample()
        action = squash(z, self.action_high)
        log_prob = dist.log_prob(z).sum(dim=-1, keepdim=True) - log_prob_correction(z)
        return action, log_prob

    def update(self, **kwargs):
        if len(self.buffer) < self.batch_size:
            return {"loss_actor": 0, "loss_critic": 0}

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        # Augment with goals (use zero goal for sampled transitions since rewards are already computed)
        goal_batch = np.zeros((self.batch_size, self.goal_dim), dtype=np.float32)
        s_aug = np.hstack([states, goal_batch])
        ns_aug = np.hstack([next_states, goal_batch])

        s = torch.FloatTensor(s_aug).to(self.device)
        a = torch.FloatTensor(actions).to(self.device)
        r = torch.FloatTensor(rewards).to(self.device).unsqueeze(1)
        ns = torch.FloatTensor(ns_aug).to(self.device)
        d = torch.FloatTensor(dones).to(self.device).unsqueeze(1)

        # ---- Critic update ----
        with torch.no_grad():
            next_a, next_lp = self._sample_action(ns)
            q1_next = self.target_critic1(torch.cat([ns, next_a], dim=1))
            q2_next = self.target_critic2(torch.cat([ns, next_a], dim=1))
            min_q_next = torch.min(q1_next, q2_next)
            target_q = r + self.gamma * (1 - d) * (min_q_next - self.alpha * next_lp)

        q1 = self.critic1(torch.cat([s, a], dim=1))
        q2 = self.critic2(torch.cat([s, a], dim=1))
        critic_loss = nn.functional.mse_loss(q1, target_q) + nn.functional.mse_loss(q2, target_q)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # ---- Actor update ----
        pi, log_pi = self._sample_action(s)
        q1_pi = self.critic1(torch.cat([s, pi], dim=1))
        q2_pi = self.critic2(torch.cat([s, pi], dim=1))
        min_q_pi = torch.min(q1_pi, q2_pi)
        actor_loss = (self.alpha * log_pi - min_q_pi).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # ---- Soft update targets ----
        for target, source in [
            (self.target_critic1, self.critic1),
            (self.target_critic2, self.critic2),
        ]:
            for tp, sp in zip(target.parameters(), source.parameters()):
                tp.data.copy_(self.tau * sp.data + (1 - self.tau) * tp.data)

        return {"loss_actor": actor_loss.item(), "loss_critic": critic_loss.item()}

    def store(self, state, action, reward, next_state, done):
        self._episode_transitions.append(
            (np.asarray(state), np.asarray(action), reward, np.asarray(next_state), done)
        )
        # Also store with original reward for non-HER sampling
        self.buffer.push(
            np.asarray(state),
            np.asarray(action),
            reward,
            np.asarray(next_state),
            done,
        )

    def save(self, path):
        torch.save({
            "actor_mean": self.actor_mean.state_dict(),
            "actor_log_std": self.actor_log_std.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "target_critic1": self.target_critic1.state_dict(),
            "target_critic2": self.target_critic2.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.actor_mean.load_state_dict(ckpt["actor_mean"])
        self.actor_log_std.load_state_dict(ckpt["actor_log_std"])
        self.critic1.load_state_dict(ckpt["critic1"])
        self.critic2.load_state_dict(ckpt["critic2"])
        self.target_critic1.load_state_dict(ckpt["target_critic1"])
        self.target_critic2.load_state_dict(ckpt["target_critic2"])
        self.actor_opt.load_state_dict(ckpt["actor_opt"])
        self.critic_opt.load_state_dict(ckpt["critic_opt"])
