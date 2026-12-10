"""State and update loop for a Q-learning run."""

from dataclasses import dataclass

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95


@dataclass(frozen=True)
class Settings:
    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    def __post_init__(self) -> None:
        if type(self.fee) is not int or self.fee < 0:
            raise ValueError("--fee must be an integer at least 0")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("--seed must be an integer at least 0")
        if not 0 < self.alpha <= 1:
            raise ValueError("--alpha must be greater than 0 and at most 1")
        if not self.half_life > 0:
            raise ValueError("--half-life must be greater than 0 (inf is allowed)")
        if not 0 <= self.epsilon <= 1:
            raise ValueError("--epsilon must be between 0 and 1")


@dataclass
class Training:
    settings: Settings
    env: InventoryEnv
    agent_rng: np.random.Generator
    q: np.ndarray
    visits: np.ndarray
    days_trained: int = 0

    @classmethod
    def start(cls, settings: Settings) -> "Training":
        params = ShopParams(order_fixed_cost=settings.fee)
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        agent_rng = np.random.default_rng(agent_seed)
        env = InventoryEnv(params)
        env.reset(seed=env_seed)
        mask = legal_mask(params)
        q = np.where(mask, 0.0, -np.inf)
        return cls(settings, env, agent_rng, q, np.zeros(mask.shape))

    def advance(self, days: int) -> None:
        state = self.env.get_state()["stock"]
        mask = legal_mask(self.env.params)
        alpha = self.settings.alpha
        half_life = self.settings.half_life
        epsilon = self.settings.epsilon

        for _ in range(days):
            action = epsilon_greedy(self.q, state, epsilon, mask, self.agent_rng)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            previous_visits = float(self.visits[state, action])
            step_size = alpha / (1.0 + previous_visits / half_life)
            self.visits[state, action] += 1
            q_update(self.q, state, action, reward, next_state, step_size, GAMMA, mask)
            state = next_state
            if terminated or truncated:
                # The last day's update uses its closing stock before the episode is reset.
                state, _ = self.env.reset()

        self.days_trained += days
