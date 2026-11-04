"""Full-map CNN Q estimators with the same trunk for every learning variant."""
from __future__ import annotations

import torch
from torch import nn


def _validate_budget_encoding(encoding,scale,channels):
    if not isinstance(encoding,str) or encoding not in ('bytes','decoded'):
        raise ValueError('budget_encoding must be bytes or decoded')
    if isinstance(scale,bool) or not isinstance(scale,int) or not 1<=scale<=65535:
        raise ValueError('budget_scale must be an integer in [1, 65535]')
    if encoding=='decoded' and channels!=9:
        raise ValueError('decoded budget encoding requires nine observation channels')


def observation_features(observations,budget_encoding='bytes',budget_scale=600):
    """Preserve stored observations; optionally decode their exact budget bytes.

    Float input follows the existing normalized-input convention. Only the two
    internal budget maps change; geometry/service maps and trainable parameters
    are shared by both modes.
    """
    if observations.ndim!=4:
        raise ValueError('budget features require [B,C,H,W] observations')
    _validate_budget_encoding(budget_encoding,budget_scale,observations.shape[1])
    features=observations.float()/255. if observations.dtype==torch.uint8 else observations
    if budget_encoding=='bytes':return features
    if observations.dtype==torch.uint8:
        encoded=observations[:,7:9,0:1,0:1].float()
    elif observations.is_floating_point():
        encoded=torch.round(features[:,7:9,0:1,0:1]*255.)
    else:
        raise ValueError('decoded budget input must be uint8 or normalized floating point')
    remaining=encoded[:,0:1]+256.*encoded[:,1:2]
    spatial=features.shape[-2:]
    fraction=(remaining/budget_scale).expand(-1,-1,*spatial)
    last_step=(remaining==1).to(features.dtype).expand(-1,-1,*spatial)
    return torch.cat((features[:,:7],fraction,last_step),dim=1)


class DeterministicAdaptiveAvgPool2d(nn.AdaptiveAvgPool2d):
    """Adaptive average bins evaluated by separable fixed linear operators.

    PyTorch's native adaptive-average CUDA backward is nondeterministic and
    rejects strict deterministic mode. Matrix multiplication evaluates the same
    rectangular bin averages with deterministic CUDA support, including their
    gradients. Every model variant uses this implementation on both devices.
    """
    def __init__(self, output_size, input_size):
        super().__init__(tuple(output_size))
        self.input_size = tuple(input_size)

        def coefficients(source, destination):
            weights = torch.zeros(destination, source, dtype=torch.float64)
            for index in range(destination):
                start = index * source // destination
                end = ((index + 1) * source + destination - 1) // destination
                weights[index, start:end] = 1 / (end - start)
            return weights

        self.register_buffer("height_weights", coefficients(input_size[0], output_size[0]))
        self.register_buffer("width_weights", coefficients(input_size[1], output_size[1]))

    def forward(self, features):
        if tuple(features.shape[-2:]) != self.input_size:
            raise ValueError("adaptive spatial pool input shape mismatch")
        vertical = self.height_weights.to(dtype=features.dtype)
        horizontal = self.width_weights.to(dtype=features.dtype)
        return torch.matmul(torch.matmul(vertical, features), horizontal.t())


class CNNQNetwork(nn.Module):
    def __init__(self, observation_shape, num_actions, hidden=128, dueling=True, pool_shape=(4, 8),
                 budget_encoding='bytes',budget_scale=600):
        super().__init__()
        self.observation_shape = tuple(observation_shape)
        _validate_budget_encoding(budget_encoding,budget_scale,self.observation_shape[0])
        self.budget_encoding,self.budget_scale=budget_encoding,budget_scale
        self.dueling = bool(dueling)
        self.convolutions = nn.Sequential(
            nn.Conv2d(self.observation_shape[0], 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
        )
        # Retain a coarse 2D layout; global pooling to 1x1 would discard it.
        convolution_size = tuple((dimension + 1) // 2 for dimension in self.observation_shape[1:])
        self.spatial_pool = DeterministicAdaptiveAvgPool2d(tuple(pool_shape), convolution_size).float()
        self.shared = nn.Sequential(nn.Flatten(), nn.Linear(64 * pool_shape[0] * pool_shape[1], hidden), nn.ReLU())
        if self.dueling:
            self.value = nn.Linear(hidden, 1)
            self.advantage = nn.Linear(hidden, num_actions)
        else:
            self.head = nn.Linear(hidden, num_actions)

    def forward(self, observations):
        if observations.ndim != 4 or tuple(observations.shape[1:]) != self.observation_shape:
            raise ValueError("CNN observation shape mismatch")
        features = observation_features(observations,self.budget_encoding,self.budget_scale)
        features = self.shared(self.spatial_pool(self.convolutions(features)))
        if self.dueling:
            advantage = self.advantage(features)
            return self.value(features) + advantage - advantage.mean(dim=1, keepdim=True)
        return self.head(features)


QNetwork = CNNQNetwork
