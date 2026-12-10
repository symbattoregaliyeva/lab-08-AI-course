"""The learner functions from the Lab 07 notebook."""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    expected_future = (p_next @ v).T
    return reward + gamma * expected_future


def epsilon_greedy(q, state, epsilon, mask, rng):
    allowed = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(allowed))
    return int(allowed[np.argmax(q[state, allowed])])


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    best_next = np.max(q[next_state, mask[next_state]])
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
