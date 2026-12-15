"""TRM-MLP, adapted from jgalego/trm-sudoku-extreme, trm.py, revision
30156fa12589440ab3c89ac2de1472e49335a8aa (MIT), a port of
SamsungSAILMontreal/TinyRecursiveModels c011037. Retains the weight layout,
initialization, stablemax loss, Adam-atan2, puzzle sign SGD and EMA.

MIT License
Copyright (c) SamsungSAILMontreal and jgalego, original contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

FRONT = 16
SEQ_LEN = 81
VOCAB = 11
EXPANSION = 4


@dataclass(frozen=True)
class Config:
    hidden_size: int = 256
    layers: int = 2
    h_cycles: int = 2
    l_cycles: int = 3
    halt_max_steps: int = 8


def trunc_normal_(tensor, std=1.0):
    """JAX-style truncated normal on [-2 std, 2 std] whose actual std is `std`."""
    if std == 0:
        return tensor.zero_()
    mass = math.erf(math.sqrt(2))  # P(|x| < 2) for a standard normal
    density = math.exp(-2) / math.sqrt(2 * math.pi)  # standard normal pdf at 2
    std /= math.sqrt(1 - 4 * density / mass)
    with torch.no_grad():
        tensor.uniform_(-mass, mass).erfinv_().mul_(math.sqrt(2) * std)
        return tensor.clip_(-2 * std, 2 * std)


def rms_norm(x, eps=1e-5):
    """RMS norm over the last dimension, computed in float32."""
    dtype = x.dtype
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)).to(dtype)


class Linear(nn.Module):
    """Bias-free by default, LeCun truncated normal init, runs in the input dtype."""

    def __init__(self, inputs, outputs, bias=False):
        super().__init__()
        self.weight = nn.Parameter(
            trunc_normal_(torch.empty(outputs, inputs), inputs**-0.5)
        )
        self.bias = nn.Parameter(torch.zeros(outputs)) if bias else None

    def forward(self, x):
        """Project x."""
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, self.weight.to(x.dtype), bias)


class SwiGLU(nn.Module):
    """Gated MLP with the hidden width rounded up to a multiple of 256."""

    def __init__(self, size):
        super().__init__()
        inner = -(round(EXPANSION * size * 2 / 3) // -256) * 256
        self.gate_up_proj = Linear(size, 2 * inner)
        self.down_proj = Linear(inner, size)

    def forward(self, x):
        """Apply the MLP to the last dimension."""
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mlp_t = SwiGLU(SEQ_LEN + FRONT)
        self.mlp = SwiGLU(config.hidden_size)

    def forward(self, x):
        # Token mixing normalizes positions, then channel mixing normalizes features.
        x = x.transpose(1, 2)
        x = rms_norm(x + self.mlp_t(x)).transpose(1, 2)
        return rms_norm(x + self.mlp(x))


class TRM(nn.Module):
    """One tiny network that recursively updates a latent z and an answer y given the puzzle x."""

    def __init__(self, config, dtype=torch.float32):
        super().__init__()
        self.config = config
        self.dtype = dtype
        size = config.hidden_size

        self.embed_tokens = nn.Parameter(
            trunc_normal_(torch.empty(VOCAB, size), size**-0.5)
        )
        self.puzzle_emb = nn.Parameter(torch.zeros(1, size))
        self.layers = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.lm_head = Linear(size, VOCAB)
        self.q_head = Linear(size, 2, bias=True)  # halt, continue (continue is unused)
        with torch.no_grad():
            self.q_head.weight.zero_()
            self.q_head.bias.fill_(-5)

        self.y_init = nn.Buffer(trunc_normal_(torch.empty(size)))
        self.z_init = nn.Buffer(trunc_normal_(torch.empty(size)))

    def initial(self, batch):
        """Initial answer and latent for a batch."""
        shape = (batch, SEQ_LEN + FRONT, self.config.hidden_size)
        return self.y_init.to(self.dtype).expand(shape), self.z_init.to(
            self.dtype
        ).expand(shape)

    def embed(self, inputs):
        """Token embeddings behind 16 front slots; the first holds the puzzle embedding."""
        size = self.config.hidden_size
        tokens = F.embedding(inputs, self.embed_tokens.to(self.dtype))
        front = F.pad(self.puzzle_emb, (0, (FRONT - 1) * size))
        front = front.view(1, -1, size).expand(len(inputs), -1, -1).to(self.dtype)
        return math.sqrt(size) * torch.cat((front, tokens), dim=1)

    def net(self, state, injection):
        """The shared network, used for both latent and answer updates."""
        state = state + injection
        for layer in self.layers:
            state = layer(state)
        return state

    def recurse(self, x, y, z):
        """Update z n times from (x, y, z), then y once from (y, z)."""
        for _ in range(self.config.l_cycles):
            z = self.net(z, y + x)
        return self.net(y, z), z

    def forward(self, y, z, inputs):
        """One supervision step: T-1 recursions without gradients, then one with."""
        x = self.embed(inputs)
        with torch.no_grad():
            for _ in range(self.config.h_cycles - 1):
                y, z = self.recurse(x, y, z)
        y, z = self.recurse(x, y, z)
        logits = self.lm_head(y)[:, FRONT:]
        q_halt = self.q_head(y[:, 0]).float()[:, 0]
        return y.detach(), z.detach(), logits, q_halt


# Training


def stablemax_cross_entropy(logits, labels):
    """Cross-entropy with stablemax (s(x) = x + 1 if x >= 0 else 1 / (1 - x)) instead of softmax."""
    logits = logits.double()
    scores = torch.where(logits < 0, 1 / (1 - logits + 1e-30), logits + 1)
    logprobs = torch.log(scores / scores.sum(-1, keepdim=True))
    return -logprobs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)


def adam_atan2(params, betas=(0.9, 0.95), weight_decay=1.0):
    """Return a step function for Adam with atan2(m, sqrt(v)) in place of m / (sqrt(v) + eps).

    Same update as the adam-atan2 0.0.3 CUDA kernel used by the official code.
    """
    params = list(params)
    beta1, beta2 = betas
    # Exposed as step.state so training can be checkpointed and resumed.
    state = {
        "count": 0,
        "moments": [(torch.zeros_like(p), torch.zeros_like(p)) for p in params],
    }

    @torch.no_grad()
    def step(lr):
        state["count"] += 1
        count = state["count"]
        for param, (mean, square) in zip(params, state["moments"]):
            param.mul_(1 - lr * weight_decay)
            mean.lerp_(param.grad, 1 - beta1)
            square.lerp_(param.grad.square(), 1 - beta2)
            denom = square.sqrt() / math.sqrt(1 - beta2**count)
            param.add_(torch.atan2(mean, denom), alpha=-lr / (1 - beta1**count))
            param.grad = None

    step.state = state
    return step


@torch.no_grad()
def sign_sgd(param, lr, weight_decay):
    """Sign SGD with decoupled weight decay, the official optimizer for puzzle embeddings."""
    param.mul_(1 - lr * weight_decay).add_(param.grad.sign(), alpha=-lr)
    param.grad = None


@torch.no_grad()
def update_ema(ema, model, rate):
    """EMA of the weights. The puzzle embedding is a buffer upstream, so it is copied as is."""
    for (name, average), param in zip(ema.named_parameters(), model.parameters()):
        if name == "puzzle_emb":
            average.copy_(param)
        else:
            average.lerp_(param, 1 - rate)


def new_carry(model, size):
    """Training carry with every row halted, so the first step loads fresh puzzles."""
    y, z = model.initial(size)
    blank = torch.zeros(size, SEQ_LEN, dtype=torch.long, device=y.device)
    return {
        "y": y,
        "z": z,
        "puzzles": blank,
        "solutions": blank.clone(),
        "steps": torch.zeros(size, dtype=torch.long, device=y.device),
        "halted": torch.ones(size, dtype=torch.bool, device=y.device),
    }


def restart(model, carry):
    """Give rows that halted on the last step a new puzzle and the initial (y, z)."""
    rows = carry["halted"][:, None]
    return {
        "y": torch.where(rows[..., None], model.y_init.to(model.dtype), carry["y"]),
        "z": torch.where(rows[..., None], model.z_init.to(model.dtype), carry["z"]),
        "puzzles": carry["puzzles"],
        "solutions": carry["solutions"],
        "steps": torch.where(carry["halted"], 0, carry["steps"]) + 1,
    }


def supervise(model, carry, exploration=0.1):
    """Backpropagate one step, keeping detached states until each row halts."""
    y, z, logits, halt = model(carry["y"], carry["z"], carry["puzzles"])
    steps = carry["steps"]
    with torch.no_grad():
        solved = (logits.argmax(-1) == carry["solutions"]).all(-1)
        limit = model.config.halt_max_steps
        minimum = (torch.rand_like(halt) < exploration) * torch.randint_like(
            steps, 2, limit + 1
        )
        halted = ((steps >= limit) | (halt > 0)) & (steps >= minimum)
    carry.update(y=y, z=z, halted=halted)
    lm = stablemax_cross_entropy(logits, carry["solutions"]).mean()
    q = F.binary_cross_entropy_with_logits(halt, solved.float())
    loss = lm + 0.5 * q
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite supervision loss")
    loss.backward()
    return lm.detach()


@torch.inference_mode()
def predict(model, puzzles, depths):
    """Read out complete boards at fixed depths, without search or early stopping."""
    y, z = model.initial(len(puzzles))
    predictions = {}
    for step in range(1, max(depths) + 1):
        y, z, logits, _ = model(y, z, puzzles)
        if step in depths:
            predictions[step] = logits.argmax(-1)
    return predictions
