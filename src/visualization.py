"""Draw an expression DAG with a deterministic topological layout."""

import numpy as np


def draw_graph(ax, graph, case, title):
    matrix, labels = graph.matrix(
        case["outputs"], parameter_names=case["parameter_names"]
    )
    # Rows receive edges. Topological levels provide a simple readable graph layout.
    levels = []
    for i in range(len(labels)):
        parents = np.flatnonzero(matrix[i])
        levels.append(0 if len(parents) == 0 else 1 + max(levels[j] for j in parents))
    positions = {}
    for level in sorted(set(levels)):
        ids = [i for i, node_level in enumerate(levels) if node_level == level]
        for i, y in zip(ids, np.linspace(-1, 1, len(ids)) if len(ids) > 1 else [0]):
            positions[i] = (level, y)
    for target, source in zip(*matrix.nonzero()):
        ax.annotate(
            "",
            xy=positions[target],
            xytext=positions[source],
            arrowprops=dict(arrowstyle="->", color="#8492a6", lw=1),
        )
    for i, label in enumerate(labels):
        ax.text(
            *positions[i],
            label,
            ha="center",
            va="center",
            fontsize=7,
            bbox=dict(
                boxstyle="round,pad=.3", facecolor="#e1efff", edgecolor="#5884ad"
            ),
        )
    ax.set_xlim(-0.6, max(levels) + 0.6)
    ax.set_ylim(-1.4, 1.4)
    ax.axis("off")
    ax.set_title(title)
