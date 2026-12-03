"""Masked Dueling Double DQN over topology-agnostic float32 candidate edge features."""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from valve_rl.agent import masked_bootstrap
from valve_rl.replay import SumMinTree


@dataclass(frozen=True)
class FloatTransition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    terminal: bool
    next_mask: np.ndarray
    horizon: int
    mc_return: float = -1e9


@dataclass(frozen=True)
class FloatReplayBatch:
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_obs: np.ndarray
    terminals: np.ndarray
    next_masks: np.ndarray
    horizons: np.ndarray
    indices: np.ndarray
    weights: np.ndarray


class FloatNStepAccumulator:
    """N-step return accumulator preserving float32 candidate observations."""

    def __init__(self, n_step: int, gamma: float):
        if n_step < 1 or not 0.0 <= gamma <= 1.0:
            raise ValueError("invalid n-step config")
        self.n_step = int(n_step)
        self.gamma = float(gamma)
        self._queue: deque[FloatTransition] = deque()

    def reset(self) -> None:
        self._queue.clear()

    def append(self, obs, action, reward, next_obs, terminal, next_mask):
        self._queue.append(
            FloatTransition(
                np.asarray(obs, dtype=np.float32).copy(),
                int(action),
                float(reward),
                np.asarray(next_obs, dtype=np.float32).copy(),
                bool(terminal),
                np.asarray(next_mask, dtype=bool).copy(),
                1,
            )
        )
        emitted = []
        if len(self._queue) >= self.n_step:
            emitted.append(self._emit())
        if terminal:
            while self._queue:
                emitted.append(self._emit())
        return emitted

    def _emit(self) -> FloatTransition:
        first = self._queue[0]
        reward = 0.0
        horizon = 0
        last = first
        for step in self._queue:
            reward += (self.gamma ** horizon) * step.reward
            horizon += 1
            last = step
            if step.terminal or horizon == self.n_step:
                break
        self._queue.popleft()
        return FloatTransition(
            first.obs,
            first.action,
            reward,
            last.next_obs,
            last.terminal,
            last.next_mask,
            horizon,
        )


class FloatReplayBuffer:
    """Prioritized float32 replay buffer using O(log N) SumMinTree."""

    def __init__(
        self,
        capacity: int,
        observation_shape: tuple[int, int],
        num_actions: int = 4,
        prioritized: bool = True,
        alpha: float = 0.6,
        seed: int = 0,
    ):
        self.capacity = int(capacity)
        self.observation_shape = tuple(observation_shape)
        self.num_actions = int(num_actions)
        self.prioritized = bool(prioritized)
        self.alpha = float(alpha)
        self.rng = np.random.default_rng(seed)

        shape = (self.capacity, *self.observation_shape)
        self.obs = np.empty(shape, dtype=np.float32)
        self.next_obs = np.empty(shape, dtype=np.float32)
        self.actions = np.empty(self.capacity, dtype=np.int64)
        self.rewards = np.empty(self.capacity, dtype=np.float32)
        self.terminals = np.empty(self.capacity, dtype=bool)
        self.next_masks = np.empty((self.capacity, self.num_actions), dtype=bool)
        self.horizons = np.empty(self.capacity, dtype=np.int32)
        self.priorities = np.ones(self.capacity, dtype=np.float64)
        self.tree = SumMinTree(self.capacity)
        self.size = 0
        self.position = 0
        self.max_priority = 1.0

    def __len__(self) -> int:
        return self.size

    def add(self, item: FloatTransition) -> None:
        index = self.position
        self.obs[index] = item.obs
        self.next_obs[index] = item.next_obs
        self.actions[index] = item.action
        self.rewards[index] = item.reward
        self.terminals[index] = item.terminal
        self.next_masks[index] = item.next_mask
        self.horizons[index] = item.horizon
        priority = self.max_priority if self.prioritized else 1.0
        self.priorities[index] = priority
        if self.prioritized:
            self.tree.update(index, priority ** self.alpha)
        self.size = min(self.capacity, self.size + 1)
        self.position = (index + 1) % self.capacity

    def sample(self, batch_size: int, beta: float) -> FloatReplayBatch:
        if self.prioritized:
            total = self.tree.total
            masses = (np.arange(batch_size) + self.rng.random(batch_size)) * (total / batch_size)
            masses = np.minimum(masses, np.nextafter(total, 0.0))
            indices = np.array([self.tree.find_prefix(float(m)) for m in masses], dtype=np.int64)
            selected_masses = self.tree.sums[self.tree.leaf_count + indices]
            weights = (self.tree.minimum / selected_masses) ** beta
        else:
            indices = self.rng.choice(self.size, size=batch_size, replace=batch_size > self.size)
            weights = np.ones(batch_size, dtype=np.float64)
        return FloatReplayBatch(
            self.obs[indices].copy(),
            self.actions[indices].copy(),
            self.rewards[indices].copy(),
            self.next_obs[indices].copy(),
            self.terminals[indices].copy(),
            self.next_masks[indices].copy(),
            self.horizons[indices].copy(),
            indices,
            weights.astype(np.float32),
        )

    def update_priorities(self, indices, priorities) -> None:
        if not self.prioritized:
            return
        indices = np.asarray(indices, dtype=np.int64)
        priorities = np.asarray(priorities, dtype=np.float64)
        for index, priority in zip(indices.flat, priorities.flat):
            self.priorities[index] = priority
            self.tree.update(index, priority ** self.alpha)
            self.max_priority = max(self.max_priority, float(priority))


class SelfDemoBuffer:
    """Elite buffer retaining only the top-K lowest-elapsed RL trajectories per task."""

    def __init__(self, top_k: int, observation_shape: tuple[int, int], num_actions: int = 4, seed: int = 0):
        self.top_k = int(top_k)
        self.observation_shape = tuple(observation_shape)
        self.num_actions = int(num_actions)
        self.rng = np.random.default_rng(seed)
        self._elite: dict[str, list[tuple[float, tuple[str, ...], list[FloatTransition]]]] = {}
        self.size = 0
        self.obs = np.empty((0, *self.observation_shape), dtype=np.float32)
        self.next_obs = np.empty((0, *self.observation_shape), dtype=np.float32)
        self.actions = np.empty(0, dtype=np.int64)
        self.rewards = np.empty(0, dtype=np.float32)
        self.terminals = np.empty(0, dtype=bool)
        self.masks = np.empty((0, self.num_actions), dtype=bool)
        self.next_masks = np.empty((0, self.num_actions), dtype=bool)
        self.horizons = np.empty(0, dtype=np.int32)
        self.mc_returns = np.empty(0, dtype=np.float32)

    def __len__(self) -> int:
        return self.size

    def worst_score(self, task_id: str) -> float:
        entries = self._elite.get(task_id, [])
        return entries[-1][0] if len(entries) >= self.top_k else float("inf")

    def best_score(self, task_id: str) -> float:
        entries = self._elite.get(task_id, [])
        return entries[0][0] if entries else float("inf")

    def add_elite(self, task_id: str, score: float, route: list[str], transitions: list[FloatTransition]) -> bool:
        if not transitions:
            return False
        key = tuple(route)
        entries = list(self._elite.get(task_id, []))
        if any(existing_key == key for _, existing_key, _ in entries):
            return False
        if len(entries) >= self.top_k and score >= entries[-1][0]:
            return False
        entries.append((float(score), key, list(transitions)))
        entries.sort(key=lambda item: item[0])
        self._elite[task_id] = entries[: self.top_k]
        self._rebuild()
        return True

    def _rebuild(self) -> None:
        all_items = [t for entries in self._elite.values() for _, _, traj in entries for t in traj]
        self.size = len(all_items)
        if self.size == 0:
            return
        self.obs = np.stack([t.obs for t in all_items]).astype(np.float32)
        self.next_obs = np.stack([t.next_obs for t in all_items]).astype(np.float32)
        self.actions = np.array([t.action for t in all_items], dtype=np.int64)
        self.rewards = np.array([t.reward for t in all_items], dtype=np.float32)
        self.terminals = np.array([t.terminal for t in all_items], dtype=bool)
        self.masks = self.obs[:, :, 0] > 0.5
        self.next_masks = np.stack([t.next_mask for t in all_items]).astype(bool)
        self.horizons = np.array([t.horizon for t in all_items], dtype=np.int32)
        self.mc_returns = np.array([t.mc_return for t in all_items], dtype=np.float32)

    def sample(self, batch_size: int):
        indices = self.rng.choice(self.size, size=batch_size, replace=batch_size > self.size)
        return (
            self.obs[indices].copy(),
            self.actions[indices].copy(),
            self.rewards[indices].copy(),
            self.next_obs[indices].copy(),
            self.terminals[indices].copy(),
            self.masks[indices].copy(),
            self.next_masks[indices].copy(),
            self.horizons[indices].copy(),
            self.mc_returns[indices].copy(),
        )


class DuelingEdgeValueNetwork(nn.Module):
    """Permutation-equivariant masked Dueling network over local candidate edges."""

    def __init__(self, features: int, hidden: int = 128):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(features, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.adv_head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        mask = observations[..., :1] > 0.5
        encoded = self.encode(observations)
        legal_count = mask.sum(dim=-2, keepdim=True).clamp(min=1)
        mean_ctx = (encoded * mask).sum(dim=-2, keepdim=True) / legal_count
        has_legal = mask.any(dim=-2, keepdim=True)
        max_ctx = encoded.masked_fill(~mask, -1e9).max(dim=-2, keepdim=True).values
        max_ctx = torch.where(has_legal, max_ctx, torch.zeros_like(max_ctx))

        value = self.value_head(torch.cat((mean_ctx, max_ctx), dim=-1)).squeeze(-1)
        adv_in = torch.cat(
            (encoded, mean_ctx.expand_as(encoded), max_ctx.expand_as(encoded)), dim=-1
        )
        adv = self.adv_head(adv_in).squeeze(-1)
        mask_2d = mask.squeeze(-1)
        a_mean = (adv * mask_2d).sum(dim=-1, keepdim=True) / mask_2d.sum(dim=-1, keepdim=True).clamp(min=1)
        q = value + (adv - a_mean)
        return torch.where(mask_2d, q, torch.zeros_like(q))


class DuelingEdgeDQN:
    """Double Dueling DQN with float32 PER and optional self-imitation large-margin auxiliary loss."""

    def __init__(
        self,
        feature_count: int,
        seed: int,
        *,
        hidden: int = 96,
        gamma: float = 0.995,
        n_step: int = 5,
        lr: float = 3e-4,
        batch_size: int = 64,
        capacity: int = 40000,
        learning_starts: int = 2000,
        learn_every: int = 4,
        tau: float = 0.005,
        grad_clip: float = 10.0,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_steps: int = 25000,
        elite_top_k: int = 2,
        demo_batch_size: int = 32,
        margin: float = 0.5,
        device: str = "cpu",
    ):
        self.seed = int(seed)
        self.gamma = float(gamma)
        self.n_step = int(n_step)
        self.batch_size = int(batch_size)
        self.learning_starts = int(learning_starts)
        self.learn_every = int(learn_every)
        self.tau = float(tau)
        self.grad_clip = float(grad_clip)
        self.beta_start = float(beta_start)
        self.beta_steps = int(beta_steps)
        self.demo_batch_size = int(demo_batch_size)
        self.margin = float(margin)
        self.device = torch.device(device)

        torch.manual_seed(self.seed)
        self.online = DuelingEdgeValueNetwork(feature_count, hidden=hidden).to(self.device)
        self.target = deepcopy(self.online).eval().requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.online.parameters(), lr=lr, weight_decay=1e-5)
        self.replay = FloatReplayBuffer(
            capacity, (4, feature_count), 4, prioritized=True, alpha=alpha, seed=self.seed + 1
        )
        self.accumulator = FloatNStepAccumulator(self.n_step, self.gamma)
        self.self_demos = SelfDemoBuffer(
            elite_top_k, (4, feature_count), 4, seed=self.seed + 3
        )
        self.rng = np.random.default_rng(self.seed + 2)
        self.interactions = 0
        self.updates = 0

    def set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = float(lr)

    @torch.inference_mode()
    def choose(self, obs: np.ndarray, epsilon: float, *, rng=None) -> int:
        return choose(self.online, obs, epsilon, rng=self.rng if rng is None else rng, device=self.device)

    def observe(self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, terminal: bool) -> None:
        next_mask = np.zeros(4, dtype=bool) if terminal else (next_obs[:, 0] > 0.5)
        for item in self.accumulator.append(obs, action, reward, next_obs, terminal, next_mask):
            self.replay.add(item)
        self.interactions += 1

    def add_self_demonstration(self, task_id: str, score: float, route: list[str], transitions: list[FloatTransition]) -> bool:
        return self.self_demos.add_elite(task_id, score, route, transitions)

    def learn(self, *, margin_weight: float = 0.0, self_td_weight: float = 0.5):
        if (
            self.interactions < self.learning_starts
            or self.interactions % self.learn_every
            or len(self.replay) < self.batch_size
        ):
            return None
        beta = min(1.0, self.beta_start + (1.0 - self.beta_start) * self.updates / self.beta_steps)
        batch = self.replay.sample(self.batch_size, beta)

        observations = torch.as_tensor(batch.obs, device=self.device)
        following = torch.as_tensor(batch.next_obs, device=self.device)
        actions = torch.as_tensor(batch.actions, device=self.device)
        rewards = torch.as_tensor(batch.rewards, device=self.device)
        next_masks = torch.as_tensor(batch.next_masks, device=self.device)
        terminals = torch.as_tensor(batch.terminals, device=self.device)
        horizons = torch.as_tensor(batch.horizons, device=self.device, dtype=torch.float32)
        weights = torch.as_tensor(batch.weights, device=self.device)
        weights = weights / weights.mean().clamp(min=1e-6)

        self.online.train()
        with torch.no_grad():
            future = masked_bootstrap(
                self.online(following), self.target(following), next_masks, terminals, True
            )
            expected = rewards + (self.gamma ** horizons) * future

        actual = self.online(observations).gather(1, actions.unsqueeze(1)).squeeze(1)
        td_errors = expected - actual
        td_loss = (F.smooth_l1_loss(actual, expected, reduction="none") * weights).mean()
        loss = td_loss

        if (self_td_weight > 0.0 or margin_weight > 0.0) and len(self.self_demos) >= self.demo_batch_size:
            d_obs, d_act, d_rew, d_next, d_term, d_mask, d_next_mask, d_hor, d_mc = self.self_demos.sample(
                self.demo_batch_size
            )
            t_obs = torch.as_tensor(d_obs, device=self.device)
            t_act = torch.as_tensor(d_act, device=self.device)
            t_rew = torch.as_tensor(d_rew, device=self.device)
            t_next = torch.as_tensor(d_next, device=self.device)
            t_term = torch.as_tensor(d_term, device=self.device)
            t_mask = torch.as_tensor(d_mask, device=self.device)
            t_next_mask = torch.as_tensor(d_next_mask, device=self.device)
            t_hor = torch.as_tensor(d_hor, device=self.device, dtype=torch.float32)
            t_mc = torch.as_tensor(d_mc, device=self.device, dtype=torch.float32)

            q_demo = self.online(t_obs)
            q_taken = q_demo.gather(1, t_act.unsqueeze(1)).squeeze(1)

            if self_td_weight > 0.0:
                with torch.no_grad():
                    d_future = masked_bootstrap(
                        self.online(t_next), self.target(t_next), t_next_mask, t_term, True
                    )
                    d_expected = t_rew + (self.gamma ** t_hor) * d_future
                    d_target = torch.maximum(d_expected, t_mc)
                demo_td_loss = F.smooth_l1_loss(q_taken, d_target)
                loss = loss + float(self_td_weight) * demo_td_loss

            if margin_weight > 0.0:
                one_hot = F.one_hot(t_act, num_classes=4).bool()
                margins = (~one_hot).float() * self.margin
                max_margin_q = (q_demo + margins).masked_fill(~t_mask, -1e9).max(dim=1).values
                margin_loss = (max_margin_q - q_taken).clamp(min=0.0).mean()
                loss = loss + float(margin_weight) * margin_loss

        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite temporal-difference loss")

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
        self.optimizer.step()

        priorities = td_errors.detach().abs().cpu().numpy().astype(np.float64) + 1e-5
        self.replay.update_priorities(batch.indices, priorities)
        self.updates += 1

        with torch.no_grad():
            for p_online, p_target in zip(self.online.parameters(), self.target.parameters()):
                p_target.lerp_(p_online, self.tau)

        return float(td_loss.detach().cpu())


@torch.inference_mode()
def choose(model: nn.Module, obs: np.ndarray, epsilon: float, *, rng, device="cpu") -> int:
    legal = np.flatnonzero(obs[:, 0] > 0.5)
    if not len(legal):
        raise ValueError("No legal edge from the current node")
    if len(legal) == 1:
        return int(legal[0])
    if epsilon > 0.0 and rng.random() < epsilon:
        return int(rng.choice(legal))
    tensor = torch.as_tensor(obs, dtype=torch.float32, device=device)
    values = model(tensor)[legal].detach().cpu().numpy()
    tied = np.flatnonzero(np.abs(values - values.max()) <= 1e-7)
    return int(legal[tied[0] if len(tied) == 1 else rng.choice(tied)])
