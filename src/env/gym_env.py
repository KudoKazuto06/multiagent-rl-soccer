from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .soccer_env import SoccerEnv
from .constants import NUM_ACTIONS


class SoccerGymEnv(gym.Env):
    """
    Gymnasium wrapper:
      - Agent controls Team A: (A1, A2)
      - Team B is scripted internally
    """

    metadata = {"render_modes": []}

    def __init__(self, seed: int | None = None):
        super().__init__()
        self.core = SoccerEnv(seed=seed)

        # Agent picks 2 actions per step: one for A1 and one for A2
        self.action_space = spaces.MultiDiscrete([NUM_ACTIONS, NUM_ACTIONS])

        # Observation is the 35-dim float vector you already defined
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(35,),
            dtype=np.float32,
        )

    def reset(self, *, seed: int | None = None, options: Dict[str, Any] | None = None) -> Tuple[np.ndarray, Dict]:
        if seed is not None:
            # Re-seed the core RNG
            self.core = SoccerEnv(seed=seed)

        obs, info = self.core.reset()
        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        action: array-like with shape (2,) -> [A1_action, A2_action]
        """
        a1_action = int(action[0])
        a2_action = int(action[1])

        b1_action, b2_action = self.core.scripted_actions_team_b()

        full_actions = [a1_action, a2_action, b1_action, b2_action]
        obs, reward, terminated, truncated, info = self.core.step(full_actions)

        return obs, float(reward), bool(terminated), bool(truncated), info