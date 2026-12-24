import torch
from torch import nn

class SwiGLU(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.down(torch.nn.functional.silu(self.gate(x)) * self.up(x))

    @torch.no_grad()
    def widened(self, extra):
        if extra <= 0:
            raise ValueError('extra must be positive')
        h, w = self.gate.weight.shape
        result = SwiGLU(w, h + extra).to(self.gate.weight)
        result.gate.weight[:h].copy_(self.gate.weight)
        result.up.weight[:h].copy_(self.up.weight)
        result.down.weight.zero_()
        result.down.weight[:, :h].copy_(self.down.weight)
        return result.train(self.training)
