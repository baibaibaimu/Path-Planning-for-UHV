"""Masked full-map CNN DQN with complete, device-portable continuation state.

The caller owns environment/trainer state and atomic file serialization. The
agent state includes its entire replay and unfinished n-step tail; lightweight
evaluation checkpoints should instead serialize online weights explicitly.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import os

import numpy as np
import torch
from torch.nn import functional as F

from .networks import CNNQNetwork
from .replay import NStepAccumulator, ReplayBuffer
from .demonstration_memory import DemonstrationMemory


@dataclass(frozen=True)
class AgentConfig:
    observation_shape: tuple[int, int, int]
    num_actions: int
    hidden: int = 128
    lr: float = .0003
    gamma: float = 1.
    batch_size: int = 64
    capacity: int = 20000
    target_interval: int = 1000
    learn_every: int = 4
    n_step: int = 3
    prioritized: bool = True
    dueling: bool = True
    double: bool = False
    alpha: float = .6
    beta_start: float = .4
    beta_steps: int = 250000
    grad_clip: float = 10.
    learning_starts: int = 1000
    priority_epsilon: float = 1e-6
    pool_shape: tuple[int, int] = (4, 8)
    cpu_threads: int = 1
    deterministic: bool = True
    importance_normalization: str = "global"
    budget_encoding: str = "bytes"
    budget_scale: int = 600
    demonstration_weight: float = 0.
    demonstration_batch_size: int = 64

    def __post_init__(self):
        if (isinstance(self.demonstration_weight,bool) or not isinstance(self.demonstration_weight,(int,float))
                or not np.isfinite(self.demonstration_weight) or self.demonstration_weight<0):
            raise ValueError('demonstration_weight must be finite and nonnegative')
        if type(self.demonstration_batch_size) is not int or self.demonstration_batch_size<1:
            raise ValueError('demonstration_batch_size must be a positive integer')
        object.__setattr__(self, "observation_shape", tuple(self.observation_shape))
        object.__setattr__(self, "pool_shape", tuple(self.pool_shape))
        if len(self.observation_shape) != 3 or self.observation_shape[0] not in (8, 9) or any(v < 1 for v in self.observation_shape):
            raise ValueError("observation_shape must be an eight- or nine-channel [C,H,W] shape")
        if not isinstance(self.budget_encoding, str) or self.budget_encoding not in ("bytes", "decoded"):
            raise ValueError("budget_encoding must be bytes or decoded")
        if type(self.budget_scale) is not int or not 1 <= self.budget_scale <= 65535:
            raise ValueError("budget_scale must be a positive integer no greater than 65535")
        if self.budget_encoding == "decoded" and self.observation_shape[0] != 9:
            raise ValueError("decoded budget_encoding requires a nine-channel observation")
        if len(self.pool_shape) != 2 or any(v < 1 for v in self.pool_shape):
            raise ValueError("pool_shape must be a positive spatial grid")
        for name in ("num_actions", "hidden", "batch_size", "capacity", "target_interval", "learn_every", "n_step", "beta_steps", "cpu_threads"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.capacity < self.batch_size or self.learning_starts < 0:
            raise ValueError("capacity/learning_starts config is invalid")
        if not 0 <= self.gamma <= 1 or not 0 <= self.alpha <= 1 or not 0 <= self.beta_start <= 1:
            raise ValueError("gamma, alpha, and beta_start must be in [0,1]")
        if not np.isfinite(self.lr) or self.lr < 0 or not np.isfinite(self.grad_clip) or self.grad_clip <= 0:
            raise ValueError("invalid learning rate/gradient clip")
        if not np.isfinite(self.priority_epsilon) or self.priority_epsilon <= 0:
            raise ValueError("priority_epsilon must be finite and positive")
        if (not isinstance(self.importance_normalization, str)
                or self.importance_normalization not in ("global", "batch_mean")):
            raise ValueError("importance_normalization must be global or batch_mean")


def normalize_importance_weights(weights, mode):
    """Choose the loss scale without changing replay's probabilities or weights.

    The default preserves global PER normalization exactly. ``batch_mean`` is
    self-normalized IS: it preserves within-batch ratios, but its random scale
    changes the finite-batch estimator. Scaling by the largest input first
    avoids overflow/underflow when the positive weights have a tiny mean.
    """
    if not isinstance(mode, str) or mode not in ("global", "batch_mean"):
        raise ValueError("unknown importance normalization mode")
    if (not torch.is_tensor(weights) or not weights.is_floating_point()
            or weights.ndim != 1 or weights.numel() == 0):
        raise ValueError("importance weights must be a nonempty floating-point vector")
    if not bool((torch.isfinite(weights) & (weights > 0)).all()):
        raise ValueError("importance weights must be positive and finite")
    if mode == "global":
        return weights
    scaled = weights / weights.max()
    return scaled / scaled.mean()


@torch.no_grad()
def masked_bootstrap(online_q, target_q, next_masks, terminals, double):
    if online_q.ndim != 2 or target_q.shape != online_q.shape or next_masks.shape != online_q.shape:
        raise ValueError("bootstrap Q/mask shape mismatch")
    if terminals.shape != online_q.shape[:1]:
        raise ValueError("bootstrap terminal shape mismatch")
    masks = next_masks.to(device=target_q.device, dtype=torch.bool)
    if double:
        selected = online_q.masked_fill(~masks, -torch.inf).argmax(dim=1)
        values = target_q.gather(1, selected.unsqueeze(1)).squeeze(1)
    else:
        values = target_q.masked_fill(~masks, -torch.inf).max(dim=1).values
    active = masks.any(dim=1) & ~terminals.to(device=target_q.device, dtype=torch.bool)
    return torch.where(active, values, torch.zeros_like(values))


def _cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(v) for v in value)
    return copy.deepcopy(value)


def _to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_device(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(_to_device(v, device) for v in value)
    return value


class DQNAgent:
    def __init__(self, config: AgentConfig, seed: int, device="auto"):
        self.config, self.seed = config, int(seed)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if str(device) == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable in this PyTorch environment")
        torch.set_num_threads(config.cpu_threads)
        if config.deterministic:
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        self.exploration_rng = np.random.default_rng(seed)
        # Seed only CPU initialization; do not reseed a caller's CUDA generators.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.online = CNNQNetwork(config.observation_shape, config.num_actions, config.hidden,
                                      config.dueling, config.pool_shape,
                                      budget_encoding=config.budget_encoding,budget_scale=config.budget_scale)
        self.online.to(self.device)
        self.target = copy.deepcopy(self.online).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.lr)
        self.replay = ReplayBuffer(config.capacity, config.observation_shape, config.num_actions,
                                   config.prioritized, config.alpha, seed + 1)
        self.accumulator = NStepAccumulator(config.n_step, config.gamma)
        self.observe_count, self.update_count = 0, 0
        self._last_learn_observation = -1
        self._saved_cuda_rng_states = []
        self.demonstrations = None

    def set_demonstrations(self,observations,masks,actions,task_ids):
        if self.config.demonstration_weight<=0:raise ValueError('demonstration learning is disabled')
        pool=DemonstrationMemory(observations,masks,actions,task_ids,self.seed+410000)
        self._check_demonstration_shape(pool)
        self.demonstrations=pool

    def _check_demonstration_shape(self,pool):
        if (tuple(pool.observations.shape[1:])!=self.config.observation_shape
                or pool.masks.shape[1]!=self.config.num_actions):
            raise ValueError('demonstration observation or action shape differs')

    def _observation(self, observation):
        array = np.asarray(observation)
        if array.dtype != np.uint8 or array.shape != self.config.observation_shape:
            raise ValueError("observation must be uint8 with configured [C,H,W] shape")
        return np.ascontiguousarray(array)

    def _mask(self, mask):
        array = np.asarray(mask)
        if array.dtype != np.bool_ or array.shape != (self.config.num_actions,):
            raise ValueError("action mask must be a bool vector with num_actions values")
        return array

    def act(self, obs, mask, epsilon):
        if not np.isfinite(epsilon) or not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0,1]")
        observation, mask = self._observation(obs), self._mask(mask)
        valid = np.flatnonzero(mask)
        if not len(valid):
            raise ValueError("no valid action")
        # An epsilon-zero evaluation must not consume even a threshold draw.
        if epsilon > 0 and (epsilon == 1 or self.exploration_rng.random() < epsilon):
            return int(self.exploration_rng.choice(valid))
        with torch.inference_mode():
            tensor = torch.as_tensor(observation, device=self.device).unsqueeze(0)
            values = self.online(tensor).squeeze(0)
            values = values.masked_fill(~torch.as_tensor(mask, device=self.device), -torch.inf)
            return int(values.argmax().item())

    def observe(self, obs, a, r, next_obs, terminal, next_mask):
        current, following = self._observation(obs), self._observation(next_obs)
        mask = self._mask(next_mask)
        if not isinstance(a, (int, np.integer)) or not 0 <= a < self.config.num_actions or not np.isfinite(r):
            raise ValueError("invalid observed action/reward")
        for item in self.accumulator.append(current, a, r, following, terminal, mask):
            self.replay.add(item)
        self.observe_count += 1

    def learn(self):
        config = self.config
        if (self.observe_count < config.learning_starts or self.observe_count == 0
                or self.observe_count % config.learn_every or len(self.replay) < config.batch_size
                or self._last_learn_observation == self.observe_count):
            return None
        if config.demonstration_weight>0 and self.demonstrations is None:
            raise RuntimeError('active demonstration learning requires a demonstration pool')
        beta = min(1., config.beta_start + (1 - config.beta_start) * self.update_count / config.beta_steps)
        batch = self.replay.sample(config.batch_size, beta)
        tensors = {name: torch.as_tensor(getattr(batch, name), device=self.device) for name in (
            "obs", "actions", "rewards", "next_obs", "terminals", "next_masks", "horizons", "weights")}
        self.online.train()
        with torch.no_grad():
            target_values = self.target(tensors["next_obs"])
            online_values = self.online(tensors["next_obs"]) if config.double else target_values
            bootstrap = masked_bootstrap(online_values, target_values, tensors["next_masks"], tensors["terminals"], config.double)
            expected = tensors["rewards"] + config.gamma ** tensors["horizons"].float() * bootstrap
        actual = self.online(tensors["obs"]).gather(1, tensors["actions"].unsqueeze(1)).squeeze(1)
        errors = expected - actual
        raw_weights = tensors["weights"]
        effective_weights = normalize_importance_weights(raw_weights, config.importance_normalization)
        individual_loss = F.smooth_l1_loss(actual, expected, reduction="none")
        loss = (individual_loss * effective_weights).mean()
        auxiliary={}
        if config.demonstration_weight>0:
            sample=self.demonstrations.sample(config.demonstration_batch_size)
            demo_obs=torch.as_tensor(sample['observations'],device=self.device)
            demo_masks=torch.as_tensor(sample['masks'],device=self.device)
            demo_actions=torch.as_tensor(sample['actions'],device=self.device)
            logits=self.online(demo_obs).masked_fill(~demo_masks,-torch.inf)
            demo_loss=F.cross_entropy(logits,demo_actions)
            auxiliary=dict(td_loss=float(loss.detach().item()),demonstration_loss=float(demo_loss.detach().item()),
                demonstration_accuracy=float((logits.argmax(1)==demo_actions).float().mean().item()),
                demonstration_weight=config.demonstration_weight,
                demonstration_sampled_observations=self.demonstrations.sampled_observations)
            loss=loss+config.demonstration_weight*demo_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite CNN DQN loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.online.parameters(), config.grad_clip)
        self.optimizer.step()
        priorities = errors.detach().abs().cpu().numpy().astype(np.float64) + config.priority_epsilon
        self.replay.update_priorities(batch.indices, priorities)
        self.update_count += 1
        self._last_learn_observation = self.observe_count
        if self.update_count % config.target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        return dict(loss=float(loss.detach().item()), mean_abs_td=float(errors.detach().abs().mean().item()), beta=beta,
                    unweighted_loss=float(individual_loss.detach().mean().item()),
                    raw_is_weight_mean=float(raw_weights.mean().item()),
                    raw_is_weight_min=float(raw_weights.min().item()),
                    raw_is_weight_max=float(raw_weights.max().item()),
                    effective_is_weight_mean=float(effective_weights.mean().item()),
                    effective_is_weight_min=float(effective_weights.min().item()),
                    effective_is_weight_max=float(effective_weights.max().item()),
                    grad_norm=float(grad_norm.item()), grad_clipped=bool(grad_norm.item() > config.grad_clip),**auxiliary)

    def state_dict(self):
        extra={}
        if self.config.demonstration_weight>0:
            if self.demonstrations is None:raise ValueError('active demonstration pool is not initialized')
            extra['demonstrations']=self.demonstrations.state_dict()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else self._saved_cuda_rng_states
        return dict(
            schema_version=1, config=asdict(self.config), seed=self.seed,
            online=_cpu_copy(self.online.state_dict()), target=_cpu_copy(self.target.state_dict()),
            optimizer=_cpu_copy(self.optimizer.state_dict()), replay=self.replay.state_dict(),
            nstep=self.accumulator.state_dict(), exploration_rng_state=copy.deepcopy(self.exploration_rng.bit_generator.state),
            observe_count=self.observe_count, update_count=self.update_count,
            last_learn_observation=self._last_learn_observation,
            torch_rng_state=torch.get_rng_state().clone(), cuda_rng_states=_cpu_copy(cuda_states),**extra,
        )

    def load_state_dict(self, state):
        if state.get("schema_version") != 1 or AgentConfig(**state["config"]) != self.config:
            raise ValueError("agent config/schema mismatch")
        pool=None
        if self.config.demonstration_weight>0:
            if 'demonstrations' not in state:raise ValueError('saved demonstration pool is missing')
            pool=DemonstrationMemory.from_state_dict(state['demonstrations']);self._check_demonstration_shape(pool)
        elif 'demonstrations' in state:raise ValueError('unexpected saved demonstration pool')
        self.online.load_state_dict(state["online"], strict=True)
        self.target.load_state_dict(state["target"], strict=True)
        self.target.eval().requires_grad_(False)
        self.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
        for parameter, optimizer_state in list(self.optimizer.state.items()):
            self.optimizer.state[parameter] = _to_device(optimizer_state, self.device)
        self.replay.load_state_dict(state["replay"])
        self.accumulator.load_state_dict(state["nstep"])
        self.seed = int(state["seed"])
        self.demonstrations=pool
        self.exploration_rng.bit_generator.state = copy.deepcopy(state["exploration_rng_state"])
        self.observe_count, self.update_count = int(state["observe_count"]), int(state["update_count"])
        self._last_learn_observation = int(state["last_learn_observation"])
        torch.set_rng_state(state["torch_rng_state"].cpu())
        self._saved_cuda_rng_states = _cpu_copy(state["cuda_rng_states"])
        if torch.cuda.is_available() and self._saved_cuda_rng_states:
            if len(self._saved_cuda_rng_states) != torch.cuda.device_count():
                raise ValueError("saved CUDA RNG device count differs from this host")
            torch.cuda.set_rng_state_all(self._saved_cuda_rng_states)
