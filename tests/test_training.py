import unittest

import numpy as np

from lab08_core import ShopParams, run_q_learning
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import GAMMA, Settings, Training


class TrainingTests(unittest.TestCase):
    def test_matches_reference_table(self):
        for settings in (Settings(fee=200, seed=17),
                         Settings(fee=0, seed=984, alpha=0.8, half_life=float("inf"), epsilon=1)):
            with self.subTest(settings=settings):
                reference_q = None

                def capture_update(q, *args):
                    nonlocal reference_q
                    reference_q = q
                    q_update(q, *args)

                days = 257  # Includes two calendar truncations.
                run_q_learning(
                    ShopParams(order_fixed_cost=settings.fee), GAMMA, days, settings.seed,
                    epsilon_greedy, capture_update, settings.alpha, settings.half_life,
                    settings.epsilon,
                )
                training = Training.start(settings)
                training.advance(days)
                self.assertEqual(training.q.tobytes(), reference_q.tobytes())
                self.assertEqual(training.days_trained, days)
                self.assertEqual(training.env.get_state()["day"], 57)
                self.assertEqual(np.sum(training.visits), days)
