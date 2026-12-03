"""Shared action scorer trained by Double DQN using only online rewards."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from valve_rl.agent import masked_bootstrap
from valve_rl.replay import NStepAccumulator, ReplayBuffer


GAMMA = .98
LEARNING_STARTS = 2000
LEARN_EVERY = 4
BATCH_SIZE = 64
TARGET_INTERVAL = 500
CAPACITY = 50000


def shaped_reward(reward, before, after, gamma=GAMMA):
    return reward + gamma * after - before


class EdgeValueNetwork(nn.Module):
    """Score each legal edge with shared weights and legal-set context."""

    def __init__(self, features):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(features, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU())
        self.score = nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(self, observations):
        mask = observations[..., :1] > .5
        encoded = self.encode(observations)
        context = (encoded * mask).sum(dim=-2, keepdim=True) / mask.sum(dim=-2, keepdim=True).clamp(min=1)
        return self.score(torch.cat((encoded, context.expand_as(encoded)), dim=-1)).squeeze(-1)


def pack(obs):
    return np.rint(np.clip(obs, 0., 1.) * 255).astype(np.uint8)


class EdgeDQN:
    def __init__(self, feature_count, seed):
        torch.manual_seed(seed)
        self.online = EdgeValueNetwork(feature_count)
        self.target = deepcopy(self.online).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=3e-4)
        self.replay = ReplayBuffer(CAPACITY, (4, feature_count), 4, prioritized=True, seed=seed + 1)
        self.accumulator = NStepAccumulator(5, GAMMA)
        self.rng = np.random.default_rng(seed + 2)
        self.interactions = 0
        self.updates = 0

    @torch.inference_mode()
    def choose(self, obs, epsilon, *, rng=None):
        return choose(self.online, obs, epsilon, rng=self.rng if rng is None else rng)

    def observe(self, obs, action, reward, next_obs, terminal):
        for item in self.accumulator.append(pack(obs), action, reward, pack(next_obs),
                                            terminal, next_obs[:, 0] > .5):
            self.replay.add(item)
        self.interactions += 1

    def learn(self):
        if self.interactions < LEARNING_STARTS or self.interactions % LEARN_EVERY:
            return None
        beta = min(1., .4 + .6 * self.updates / 20000)
        batch = self.replay.sample(BATCH_SIZE, beta)
        observations = torch.from_numpy(batch.obs).float().div_(255.)
        following = torch.from_numpy(batch.next_obs).float().div_(255.)
        with torch.no_grad():
            future = masked_bootstrap(self.online(following), self.target(following),
                                      torch.from_numpy(batch.next_masks), torch.from_numpy(batch.terminals), True)
            expected = torch.from_numpy(batch.rewards) + GAMMA ** torch.from_numpy(batch.horizons).float() * future
        actual = self.online(observations).gather(1, torch.from_numpy(batch.actions)[:, None])[:, 0]
        weights = torch.from_numpy(batch.weights)
        loss = (F.smooth_l1_loss(actual, expected, reduction="none") * (weights / weights.mean())).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite temporal-difference loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.)
        self.optimizer.step()
        self.replay.update_priorities(batch.indices, (expected - actual).detach().abs().numpy() + 1e-5)
        self.updates += 1
        if self.updates % TARGET_INTERVAL == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.detach())


@torch.inference_mode()
def choose(model, obs, epsilon, *, rng):
    legal = np.flatnonzero(obs[:, 0] > .5)
    if not len(legal):
        raise ValueError("No legal edge from the current node")
    if len(legal) == 1:
        return int(legal[0])
    if epsilon > 0 and rng.random() < epsilon:
        return int(rng.choice(legal))
    values = model(torch.from_numpy(pack(obs)).float().div_(255.))[legal].numpy()
    tied = np.flatnonzero(np.abs(values - values.max()) <= 1e-7)
    return int(legal[tied[0] if len(tied) == 1 else rng.choice(tied)])
