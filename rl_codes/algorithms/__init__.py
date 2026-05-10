"""All 23 RL algorithm implementations."""

from rl_codes.algorithms.dqn import DQNAgent
from rl_codes.algorithms.double_dqn import DoubleDQNAgent
from rl_codes.algorithms.dueling_dqn import DuelingDQNAgent
from rl_codes.algorithms.c51 import C51Agent
from rl_codes.algorithms.rainbow import RainbowAgent
from rl_codes.algorithms.naf import NAFAgent
from rl_codes.algorithms.reinforce import ReinforceAgent
from rl_codes.algorithms.reinforce_baseline import ReinforceBaselineAgent
from rl_codes.algorithms.reinforce_continuous import ReinforceContinuousAgent
from rl_codes.algorithms.reparam_pg import ReparamPGAgent
from rl_codes.algorithms.acktr import ACKTRAgent
from rl_codes.algorithms.a2c import A2CAgent
from rl_codes.algorithms.a3c import A3CAgent
from rl_codes.algorithms.discrete_ppo import DiscretePPOAgent
from rl_codes.algorithms.discrete_sac import DiscreteSACAgent
from rl_codes.algorithms.ppo import PPOAgent
from rl_codes.algorithms.sac import SACAgent
from rl_codes.algorithms.sac_v1 import SACV1Agent
from rl_codes.algorithms.ddpg import DDPGAgent
from rl_codes.algorithms.td3 import TD3Agent
from rl_codes.algorithms.tqc import TQCAgent
from rl_codes.algorithms.gail import GAILAgent
from rl_codes.algorithms.her import HERAgent

__all__ = [
    "DQNAgent",
    "DoubleDQNAgent",
    "DuelingDQNAgent",
    "C51Agent",
    "RainbowAgent",
    "NAFAgent",
    "ReinforceAgent",
    "ReinforceBaselineAgent",
    "ReinforceContinuousAgent",
    "ReparamPGAgent",
    "ACKTRAgent",
    "A2CAgent",
    "A3CAgent",
    "DiscretePPOAgent",
    "DiscreteSACAgent",
    "PPOAgent",
    "SACAgent",
    "SACV1Agent",
    "DDPGAgent",
    "TD3Agent",
    "TQCAgent",
    "GAILAgent",
    "HERAgent",
]
