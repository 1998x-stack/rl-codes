"""Tests for AgentFactory."""
import pytest
from rl_codes import AgentFactory


class TestAgentFactory:
    def test_available_algorithms(self):
        factory = AgentFactory()
        algos = factory.available()
        assert len(algos) == 23
        assert "dqn" in algos
        assert "ppo" in algos
        assert "sac" in algos

    def test_create_dqn(self):
        factory = AgentFactory()
        agent = factory.create("dqn", "CartPole-v1")
        assert agent.obs_dim == 4
        assert agent.act_dim == 2
        assert agent.act_type == "discrete"

    def test_create_sac(self):
        factory = AgentFactory()
        agent = factory.create("sac", "Pendulum-v1")
        assert agent.obs_dim == 3
        assert agent.act_dim == 1
        assert agent.act_type == "continuous"

    def test_create_ppo(self):
        factory = AgentFactory()
        agent = factory.create("ppo", "CartPole-v1")
        assert agent.update_frequency == "per_episode"

    def test_create_dqn_per_step(self):
        factory = AgentFactory()
        agent = factory.create("dqn", "CartPole-v1")
        assert agent.update_frequency == "per_step"

    def test_override_config(self):
        factory = AgentFactory()
        agent = factory.create("dqn", "CartPole-v1", learning_rate=1e-4)
        assert agent.config.get("learning_rate") == 1e-4
