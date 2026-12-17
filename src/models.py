"""Row encoders with permutation-invariant aggregation and shared DAG head design."""

import numpy as np
import torch
from torch import nn
from src.graph import (
    INPUTS,
    NODE_START,
    WEIGHT_START,
    OPS,
    BINARY,
    COLUMNS,
    Graph,
)

MAX_NODES = 22
MAX_OUTPUTS = 5
WIDTH = 96
POINTERS = NODE_START + MAX_NODES


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return torch.relu(x + self.branch(x))


class GraphPredictor(nn.Module):
    def __init__(self, kind="cnn", *, channels=(16, 24, 24), width=WIDTH):
        super().__init__()
        self.kind = kind
        if kind not in {"cnn", "deepsets", "residual", "attention"}:
            raise ValueError(f"Unknown encoder {kind}")
        if min(*channels, width) < 1:
            raise ValueError("Channel counts and hidden width must be positive")
        self.width = width
        if kind == "deepsets":
            first, second = channels
            self.rows = nn.Sequential(
                nn.Flatten(),
                nn.Linear(3 * len(COLUMNS), first),
                nn.ReLU(),
                nn.Linear(first, second),
                nn.ReLU(),
                nn.Linear(second, width),
                nn.ReLU(),
            )
        else:
            first, second, third = channels
            self.rows = nn.Sequential(
                nn.Conv1d(3, first, 5, padding=2),
                nn.ReLU(),
                nn.Conv1d(first, second, 5, stride=2, padding=2),
                nn.ReLU(),
                nn.Conv1d(second, third, 3, stride=2, padding=1),
                nn.ReLU(),
                *([ResidualBlock(third)] if kind == "residual" else []),
                nn.Flatten(),
                nn.Linear(third * ((len(COLUMNS) + 3) // 4), self.width),
                nn.ReLU(),
            )
        if kind == "attention":
            self.attention = nn.Sequential(
                nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 1, bias=False)
            )
        self.pool = nn.Sequential(nn.Linear(2 * self.width, self.width), nn.ReLU())
        self.ops = nn.Linear(self.width, MAX_NODES * len(OPS))
        self.first = nn.Linear(self.width, MAX_NODES * POINTERS)
        self.second = nn.Linear(self.width, MAX_NODES * POINTERS)
        self.roots = nn.Linear(self.width, MAX_OUTPUTS * POINTERS)

    def forward(self, tables):
        batch, rows = tables.shape[:2]
        h = self.rows(tables.reshape(batch * rows, 3, len(COLUMNS))).reshape(
            batch, rows, self.width
        )
        if self.kind == "attention":
            weights = torch.softmax(self.attention(h), dim=1)
            pooled = (weights * h).sum(1)
        else:
            pooled = h.mean(1)
        h = self.pool(torch.cat((pooled, h.amax(1)), dim=1))
        return (
            self.ops(h).reshape(batch, MAX_NODES, len(OPS)),
            self.first(h).reshape(batch, MAX_NODES, POINTERS),
            self.second(h).reshape(batch, MAX_NODES, POINTERS),
            self.roots(h).reshape(batch, MAX_OUTPUTS, POINTERS),
        )


def targets(cases, device):
    op = np.full((len(cases), MAX_NODES), -100)
    a = np.full_like(op, -100)
    b = a.copy()
    roots = np.full((len(cases), MAX_OUTPUTS), -100)
    for k, c in enumerate(cases):
        graph = c["reference"]
        if len(graph.nodes) >= MAX_NODES:
            raise ValueError("Increase MAX_NODES to leave room for STOP")
        for i, (name, x, y) in enumerate(graph.nodes):
            op[k, i] = OPS.index(name)
            a[k, i] = x
            if y >= 0:
                b[k, i] = y
        op[k, len(graph.nodes)] = OPS.index("STOP")
        roots[k, : len(graph.roots)] = graph.roots
    return [torch.tensor(t, device=device) for t in (op, a, b, roots)]


def loss(logits, labels):
    return sum(
        nn.functional.cross_entropy(v.flatten(0, 1), t.flatten(), ignore_index=-100)
        for v, t in zip(logits, labels)
    )


def decode(logits, case):
    op, first, second, roots = [v.detach().cpu().numpy() for v in logits]
    allowed = np.zeros(POINTERS, dtype=bool)
    allowed[[INPUTS.index(i) for i in case["inputs"]]] = True
    allowed[len(INPUTS) : WEIGHT_START + len(case["parameter_names"])] = True
    nodes = []
    for i in range(MAX_NODES):
        operation = OPS[int(op[i].argmax())]
        if operation == "STOP":
            break
        # References can only point backward, guaranteeing an acyclic expression.
        a = int(np.where(allowed, first[i], -np.inf).argmax())
        b = (
            int(np.where(allowed, second[i], -np.inf).argmax())
            if operation in BINARY
            else -1
        )
        nodes.append((operation, a, b))
        allowed[NODE_START + i] = True
    rs = tuple(
        int(np.where(allowed, row, -np.inf).argmax())
        for row in roots[: len(case["outputs"])]
    )
    return Graph(tuple(nodes), rs)
