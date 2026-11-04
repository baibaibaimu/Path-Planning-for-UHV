"""Compact uint8 replay, O(log N) sum/min trees, and resumable n-step tails."""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Transition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    terminal: bool
    next_mask: np.ndarray
    horizon: int


@dataclass(frozen=True)
class ReplayBatch:
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_obs: np.ndarray
    terminals: np.ndarray
    next_masks: np.ndarray
    horizons: np.ndarray
    indices: np.ndarray
    weights: np.ndarray
    probabilities: np.ndarray


class NStepAccumulator:
    def __init__(self, n_step: int, gamma: float):
        if n_step < 1 or not 0 <= gamma <= 1:
            raise ValueError("invalid n-step config")
        self.n_step, self.gamma = n_step, gamma
        self._queue: deque[Transition] = deque()

    def append(self, obs, action, reward, next_obs, terminal, next_mask):
        if np.asarray(obs).dtype != np.uint8 or np.asarray(next_obs).dtype != np.uint8:
            raise ValueError("observations must be uint8")
        self._queue.append(Transition(
            np.asarray(obs).copy(), int(action), float(reward), np.asarray(next_obs).copy(),
            bool(terminal), np.asarray(next_mask, dtype=bool).copy(), 1,
        ))
        emitted = []
        if len(self._queue) >= self.n_step:
            emitted.append(self._emit())
        if terminal:
            while self._queue:
                emitted.append(self._emit())
        return emitted

    def _emit(self):
        first, reward, horizon = self._queue[0], 0., 0
        for step in self._queue:
            reward += self.gamma ** horizon * step.reward
            horizon += 1
            last = step
            if step.terminal or horizon == self.n_step:
                break
        self._queue.popleft()
        return Transition(first.obs, first.action, reward, last.next_obs, last.terminal, last.next_mask, horizon)

    def state_dict(self):
        return dict(n_step=self.n_step, gamma=self.gamma, queue=copy.deepcopy(list(self._queue)))

    def load_state_dict(self, state):
        if state["n_step"] != self.n_step or state["gamma"] != self.gamma:
            raise ValueError("n-step config mismatch")
        queue = copy.deepcopy(state["queue"])
        if len(queue) >= self.n_step or any(r.terminal or r.horizon != 1 for r in queue):
            raise ValueError("invalid unfinished n-step queue")
        self._queue = deque(queue)


class SumMinTree:
    """Power-of-two padded tree: sum for sampling, minimum for global IS scale."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.leaf_count = 1 << (capacity - 1).bit_length()
        self.sums = np.zeros(2 * self.leaf_count, dtype=np.float64)
        self.mins = np.full(2 * self.leaf_count, np.inf, dtype=np.float64)

    def update(self, index, mass):
        node = self.leaf_count + int(index)
        self.sums[node] = mass
        self.mins[node] = mass
        node //= 2
        while node:
            self.sums[node] = self.sums[2 * node] + self.sums[2 * node + 1]
            self.mins[node] = min(self.mins[2 * node], self.mins[2 * node + 1])
            node //= 2

    @property
    def total(self):
        return float(self.sums[1])

    @property
    def minimum(self):
        return float(self.mins[1])

    def find_prefix(self, mass):
        if not 0 <= mass < self.total:
            raise ValueError("sampling mass is outside the sum tree")
        node = 1
        while node < self.leaf_count:
            left = 2 * node
            if mass < self.sums[left]:
                node = left
            else:
                mass -= self.sums[left]
                node = left + 1
        return node - self.leaf_count


class ReplayBuffer:
    def __init__(self, capacity, observation_shape, num_actions, prioritized=True, alpha=.6, seed=0):
        if capacity < 1 or num_actions < 1 or not 0 <= alpha <= 1:
            raise ValueError("invalid replay config")
        self.capacity = int(capacity)
        self.observation_shape = tuple(observation_shape)
        self.num_actions = int(num_actions)
        self.prioritized, self.alpha = bool(prioritized), float(alpha)
        self.rng = np.random.default_rng(seed)
        shape = (self.capacity, *self.observation_shape)
        self.obs = np.empty(shape, dtype=np.uint8)
        self.next_obs = np.empty(shape, dtype=np.uint8)
        self.actions = np.empty(self.capacity, dtype=np.int64)
        self.rewards = np.empty(self.capacity, dtype=np.float32)
        self.terminals = np.empty(self.capacity, dtype=bool)
        self.next_masks = np.empty((self.capacity, self.num_actions), dtype=bool)
        self.horizons = np.empty(self.capacity, dtype=np.int32)
        self.priorities = np.ones(self.capacity, dtype=np.float64)
        self.tree = SumMinTree(self.capacity)
        self.size, self.position, self.max_priority = 0, 0, 1.

    def __len__(self):
        return self.size

    def _validate_transition(self, item):
        for observation in (item.obs, item.next_obs):
            if np.asarray(observation).dtype != np.uint8 or np.asarray(observation).shape != self.observation_shape:
                raise ValueError("replay observation must be uint8 with the configured shape")
        if (np.asarray(item.next_mask).shape != (self.num_actions,) or not 0 <= item.action < self.num_actions
                or item.horizon < 1 or not np.isfinite(item.reward)):
            raise ValueError("invalid transition action/mask/horizon/reward")

    def add(self, item):
        self._validate_transition(item)
        index = self.position
        for name, value in (("obs", item.obs), ("next_obs", item.next_obs), ("actions", item.action),
                            ("rewards", item.reward), ("terminals", item.terminal),
                            ("next_masks", item.next_mask), ("horizons", item.horizon)):
            getattr(self, name)[index] = value
        priority = self.max_priority if self.prioritized else 1.
        self.priorities[index] = priority
        if self.prioritized:
            self.tree.update(index, priority ** self.alpha)
        self.size = min(self.capacity, self.size + 1)
        self.position = (index + 1) % self.capacity

    def probabilities(self):
        """O(N) audit helper only; the training sampler never scans the buffer."""
        if self.size == 0:
            raise ValueError("empty replay")
        if not self.prioritized:
            return np.full(self.size, 1 / self.size)
        return self.tree.sums[self.tree.leaf_count:self.tree.leaf_count + self.size].copy() / self.tree.total

    def sample(self, batch_size, beta):
        if self.size == 0 or batch_size < 1 or not 0 <= beta <= 1:
            raise ValueError("invalid replay sample request")
        if self.prioritized:
            total = self.tree.total
            # Stratified draws are with replacement; each leaf keeps P(i)=mass/total.
            masses = (np.arange(batch_size) + self.rng.random(batch_size)) * (total / batch_size)
            masses = np.minimum(masses, np.nextafter(total, 0.))
            indices = np.array([self.tree.find_prefix(float(mass)) for mass in masses], dtype=np.int64)
            selected_masses = self.tree.sums[self.tree.leaf_count + indices]
            probabilities = selected_masses / total
            weights = (self.tree.minimum / selected_masses) ** beta
        else:
            indices = self.rng.choice(self.size, size=batch_size, replace=batch_size > self.size)
            probabilities = np.full(batch_size, 1 / self.size)
            weights = np.ones(batch_size)
        return ReplayBatch(
            self.obs[indices].copy(), self.actions[indices].copy(), self.rewards[indices].copy(),
            self.next_obs[indices].copy(), self.terminals[indices].copy(), self.next_masks[indices].copy(),
            self.horizons[indices].copy(), indices, weights.astype(np.float32), probabilities,
        )

    def update_priorities(self, indices, priorities):
        if not self.prioritized:
            return  # Uniform replay disables priority updates as well as IS weights.
        indices = np.asarray(indices, dtype=np.int64)
        priorities = np.asarray(priorities, dtype=np.float64)
        if (indices.shape != priorities.shape or np.any(indices < 0) or np.any(indices >= self.size)
                or np.any(priorities <= 0) or not np.isfinite(priorities).all()):
            raise ValueError("invalid replay priorities")
        for index, priority in zip(indices.flat, priorities.flat):
            self.priorities[index] = priority
            self.tree.update(index, priority ** self.alpha)
            self.max_priority = max(self.max_priority, float(priority))

    def _config(self):
        return dict(capacity=self.capacity, observation_shape=self.observation_shape,
                    num_actions=self.num_actions, prioritized=self.prioritized, alpha=self.alpha)

    def state_dict(self):
        # Never serialize the uninitialized part of np.empty allocations.
        arrays = {name: getattr(self, name)[:self.size].copy() for name in (
            "obs", "actions", "rewards", "next_obs", "terminals", "next_masks", "horizons", "priorities")}
        return dict(config=self._config(), size=self.size, position=self.position,
                    max_priority=self.max_priority, rng_state=copy.deepcopy(self.rng.bit_generator.state),
                    sum_tree=self.tree.sums.copy(), min_tree=self.tree.mins.copy(), **arrays)

    def load_state_dict(self, state):
        config = dict(state["config"])
        config["observation_shape"] = tuple(config["observation_shape"])
        if config != self._config():
            raise ValueError("replay config mismatch")
        size, position = int(state["size"]), int(state["position"])
        if not 0 <= size <= self.capacity or not 0 <= position < self.capacity or (size < self.capacity and position != size):
            raise ValueError("invalid replay ring state")
        for name in ("obs", "actions", "rewards", "next_obs", "terminals", "next_masks", "horizons", "priorities"):
            value = np.asarray(state[name])
            target = getattr(self, name)
            if value.shape != target[:size].shape or value.dtype != target.dtype:
                raise ValueError(f"invalid replay {name} state")
        for name, target in (("sum_tree", self.tree.sums), ("min_tree", self.tree.mins)):
            if np.asarray(state[name]).shape != target.shape:
                raise ValueError("invalid priority tree shape")
        for name in ("obs", "actions", "rewards", "next_obs", "terminals", "next_masks", "horizons", "priorities"):
            getattr(self, name)[:size] = state[name]
        # Exact tree values preserve floating-point sums and next-sample weights.
        self.tree.sums[:] = state["sum_tree"]
        self.tree.mins[:] = state["min_tree"]
        self.size, self.position, self.max_priority = size, position, float(state["max_priority"])
        self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])
