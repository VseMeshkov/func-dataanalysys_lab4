"""Portable SVG diagrams and labelled adjacency matrices in atlas order."""

import csv
from io import StringIO
import json
from subprocess import check_output
from zipfile import ZIP_DEFLATED, ZipFile
from xml.etree import ElementTree

from tools.graph_atlas import ORDER, FORMULAS, layout, role
from tools.graph_report import EQ, OUT, graph


def csv_data(rows):
    stream = StringIO()
    csv.writer(stream).writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def export():
    with ZipFile(OUT / "graphs_40.zip", "w", compression=ZIP_DEFLATED) as archive:
        index = [
            ["Страница", "Файл", "Уравнение", "Формула", "Группа", "Вершин", "Рёбер"]
        ]
        for index_in_atlas, key in enumerate(ORDER):
            page = index_in_atlas // 2 + 1
            side = "left" if index_in_atlas % 2 == 0 else "right"
            eq = EQ[key]
            matrix, labels = graph(eq).matrix(
                (eq.output,), parameter_names=eq.parameters
            )
            file = f"{page:02d}_{side}_{key}"
            nodes, subtract, _ = layout(key)
            index.append(
                [
                    page,
                    file,
                    eq.title,
                    FORMULAS[key],
                    role(key),
                    len(labels),
                    int(matrix.sum()),
                ]
            )
            archive.writestr(
                f"matrices/{file}.csv",
                csv_data(
                    [["Приёмник / источник", *labels]]
                    + [
                        [label, *row.tolist()]
                        for label, row in zip(labels, matrix, strict=True)
                    ]
                ),
            )
            dot = [
                "digraph G {",
                'graph [rankdir=LR, bgcolor="transparent", pad=0.22, nodesep=0.27, ranksep=0.52, ordering=in];',
                'node [shape=box, style="rounded,filled", fontname="DejaVu Sans", fontsize=16, width=0.86, height=0.50, color="#918db4"];',
                "edge [penwidth=1.5, arrowsize=0.7];",
            ]
            for i, (kind, label) in enumerate(nodes):
                fill = {
                    "input": "#f4f3fb",
                    "parameter": "#e6f1f7",
                    "op": "#d6d6f0",
                    "output": "#35336d",
                }[kind]
                font = "#ffffff" if kind == "output" else "#161620"
                value = json.dumps(label, ensure_ascii=False)
                dot.append(
                    f'n{i} [label={value}, fillcolor="{fill}", fontcolor="{font}"];'
                )
            for i, row in enumerate(matrix):
                for j, connected in enumerate(row):
                    if connected:
                        color = "#b45b35" if (j, i) in subtract else "#706d97"
                        dot.append(f'n{j} -> n{i} [color="{color}"];')
            dot.append("}")
            svg = check_output(["dot", "-Tsvg"], input="\n".join(dot).encode())
            parsed = ElementTree.fromstring(svg)
            for kind, n in [("node", len(labels)), ("edge", int(matrix.sum()))]:
                if len(parsed.findall(f".//*[@class='{kind}']")) != n:
                    raise ValueError(f"{key}: invalid SVG {kind} count")
            archive.writestr(f"svg/{file}.svg", svg)
        archive.writestr("index.csv", csv_data(index))
        archive.writestr(
            "README.txt",
            "Номера совпадают со страницами альбома. В index.csv приведены уравнения и формулы.\n"
            "left — граф слева, right — граф справа. 30 уравнений в обучении, 10 вне обучения.\n"
            "В матрицах строка i получает сигнал от столбца j, если элемент (i, j) равен 1.\n"
            "Повторное использование одного аргумента в произведении даёт одну связь в бинарной матрице и узел квадрата на схеме.\n"
            "Голубой узел — параметр, сиреневый — операция, тёмный — выход. Оранжевая стрелка идёт от вычитаемого.\n"
            "uₜₜ = ∂²u/∂t². Δu = ∂²u/∂x² + ∂²u/∂y² + ∂²u/∂z². A — перенос завихренности. F — внешняя сила.\n",
        )


if __name__ == "__main__":
    export()
