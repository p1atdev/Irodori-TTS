"""Featurewise threshold SAE with the rectangular STE of Rajamanoharan et al."""

import math

import torch
from torch import nn

from .palette import TopKSAE


class JumpGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, threshold, bandwidth):
        active = (scores > threshold).to(scores.dtype)
        ctx.save_for_backward(scores, threshold, active)
        ctx.bandwidth = bandwidth
        return scores * active, active

    @staticmethod
    def backward(ctx, value_grad, active_grad):
        scores, threshold, active = ctx.saved_tensors
        window = ((scores - threshold).abs() < ctx.bandwidth / 2).to(scores.dtype)
        # Only the threshold gets a surrogate gradient through the discontinuity.
        threshold_grad = -(window * (threshold * value_grad + active_grad)).sum(0) / ctx.bandwidth
        return value_grad * active, threshold_grad, None


class JumpReLUSAE(TopKSAE):
    def __init__(self, dim, features, initial_threshold, bandwidth):
        super().__init__(dim=dim, num_tokens=1, features=features, k=1)
        if not (0 < initial_threshold < math.inf and 0 < bandwidth < math.inf):
            raise ValueError("Threshold and bandwidth must be positive and finite")
        del self.config["k"]
        self.config.update(
            activation="jumprelu", initial_threshold=initial_threshold, bandwidth=bandwidth
        )
        self.log_threshold = nn.Parameter(torch.full((features,), math.log(initial_threshold)))

    def scores(self, tokens):
        if tokens.ndim != 3 or tuple(tokens.shape[1:]) != (1, self.config["dim"]):
            raise ValueError("Expected one character code per input")
        return self.encoder(tokens[:, 0] - self.bias).relu()

    def encode_with_scores(self, tokens):
        scores = self.scores(tokens)
        values, _ = JumpGate.apply(scores, self.log_threshold.exp(), self.config["bandwidth"])
        return values, scores

    def training_loss(self, tokens, l0_weight):
        values, active = JumpGate.apply(
            self.scores(tokens), self.log_threshold.exp(), self.config["bandwidth"]
        )
        return (self.decode(values) - tokens).square().mean() + l0_weight * active.sum(1).mean()
