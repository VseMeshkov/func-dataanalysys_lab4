"""Ordinary row CNN with parallel DAG heads."""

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


class GraphPredictor(nn.Module):
    def __init__(self, kind="cnn"):
        super().__init__()
        self.kind = kind
        if kind != "cnn":
            raise ValueError("Only the convolutional architecture is supported")
        self.rows = nn.Sequential(
            nn.Conv1d(3, 16, 5, padding=2),
            nn.ReLU(),
            nn.Conv1d(16, 24, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(24, 24, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(24 * ((len(COLUMNS) + 3) // 4), WIDTH),
            nn.ReLU(),
        )
        self.pool = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.ReLU())
        self.ops = nn.Linear(WIDTH, MAX_NODES * len(OPS))
        self.first = nn.Linear(WIDTH, MAX_NODES * POINTERS)
        self.second = nn.Linear(WIDTH, MAX_NODES * POINTERS)
        self.roots = nn.Linear(WIDTH, MAX_OUTPUTS * POINTERS)

    def forward(self, tables):
        batch, rows = tables.shape[:2]
        h = self.rows(tables.reshape(batch * rows, 3, len(COLUMNS))).reshape(
            batch, rows, WIDTH
        )
        h = self.pool(torch.cat((h.mean(1), h.amax(1)), dim=1))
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
