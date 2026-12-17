"""Side-by-side graph comparisons for the compact defense."""

from tools import defense_results
from tools.graph_atlas import FORMULAS, diagram
from tools.graph_report import EQ, catalogue
from tools.defense_style import BLUE, MUTED, LAVENDER, caption, fill, fmt, text


def pair(deck, title, names, note, takeaway, stats=None, comparison=None):
    s = deck.base(title, note)
    sizes = catalogue()
    for i, name in enumerate(names):
        x = 0.3 + 6.46 * i
        label = EQ[name].title if comparison is None else comparison[i][0]
        text(s, x, 1.17, 6.25, 0.67, label, 17, bold=True, center=True)
        text(
            s,
            x,
            1.95,
            6.25,
            0.45,
            FORMULAS[name],
            18,
            serif=True,
            center=True,
            color=BLUE,
        )
        diagram(s, name, x + 0.05, 2.57, 6.15, 2.39, cap=1.26)
        r = sizes.loc[name]
        label = f"Вершин — {r.vertices}   ·   Рёбер — {r.edges}"
        if stats is not None:
            row = stats["by_family"].loc[("wide24", name)]
            label += (
                f"   ·   S {fmt(row.similarity,3)}   ·   {int(row.correct)}/24 точных"
            )
        if comparison is not None:
            label = comparison[i][1]
        text(s, x, 5.23, 6.25, 0.46, label, 14, center=True, color=MUTED)
    fill(s, 6.65, 1.33, 0.012, 4.23, LAVENDER)
    text(s, 0.55, 5.96, 12.23, 0.65, takeaway, 16, bold=True, center=True)
    if comparison is not None:
        footer = "k задаёт жёсткость, d — затухание, b — вклад кубического члена. L₂ измерена на обычном тесте."
    elif stats is not None:
        footer = "uₜₜ — вторая производная по времени. a и b — веса производных, m² — коэффициент при поле u."
    else:
        footer = "Светлые узлы — входы, голубые — параметры, сиреневые — операции. Тёмный узел обозначает выход."
    caption(s, footer)


def walkthrough(deck):
    r = defense_results.transport_example()

    def number(key):
        return fmt(r[key], 5).replace("-", "−")

    ux, uxx, y, estimate = (number(key) for key in ("ux", "uxx", "observed", "pred"))
    nu, speed, diffusion, drift = (
        number(key) for key in ("nu", "v", "diffusion", "drift")
    )
    error = fmt(abs(r["pred"] - r["observed"]), 5)
    s = deck.base(
        "Как проверить формулу на одной строке данных",
        "Представим, что u(x, t) — температура. Все три производные уже есть в таблице. Мы ищем формулу, которая связывает их. По 192 исходным строкам со всеми тремя столбцами сеть предлагает графы, а метод наименьших квадратов оценивает коэффициенты каждого графа. Теперь берём отдельную строку валидации. "
        "У графа переноса с диффузией два входа из этой строки. Первая пространственная производная показывает наклон профиля температуры, вторая — как меняется наклон. Известную производную по времени обозначим y. Её оставляем для сравнения. "
        f"Сначала умножаем вторую производную на коэффициент диффузии ν и получаем {diffusion}. Затем умножаем первую производную на скорость переноса v и получаем {drift}. Оранжевая стрелка ведёт к вычитаемому. Разность даёт прогноз ŷ = {estimate}. "
        f"Сравниваем его со значением y = {y} из симуляции. Абсолютная ошибка этой строки равна примерно {error}. Для выбора графа повторяем расчёт по всем строкам проверки и сравниваем кандидатов по критерию J.",
    )
    text(
        s,
        0.43,
        1.04,
        12.47,
        0.49,
        "Все три производные даны. Ищем формулу, которая их связывает.",
        19,
        bold=True,
        color=BLUE,
    )
    for i, (role, value) in enumerate(
        [
            ("Вход графа · наклон", f"uₓ = ∂u/∂x ≈ {ux}"),
            ("Вход графа · изменение наклона", f"uₓₓ = ∂²u/∂x² ≈ {uxx}"),
            ("Для проверки · отклик", f"y = uₜ = ∂u/∂t ≈ {y}"),
        ]
    ):
        x = 0.42 + i * 4.19
        fill(s, x, 1.68, 4.10, 1.02, "E6F1F7" if i < 2 else "EDECF8").shadow.inherit = (
            False
        )
        text(s, x, 1.79, 4.10, 0.36, role, 14.5, bold=True, center=True, color=BLUE)
        text(s, x, 2.19, 4.10, 0.47, value, 16, center=True, serif=True)
    diagram(s, "transport", 0.47, 3.04, 5.41, 2.63, cap=1.37, output_label="ŷ")
    for i, (label, value) in enumerate(
        [
            ("1. Диффузия", f"νuₓₓ ≈ {nu} × {uxx} ≈ {diffusion}"),
            ("2. Перенос", f"vuₓ ≈ {speed} × {ux} ≈ {drift}"),
            (
                "3. Прогноз графа",
                f"ŷ = νuₓₓ − vuₓ ≈ {diffusion} − {drift} = {estimate}",
            ),
        ]
    ):
        top = 2.98 + i * 0.96
        text(s, 6.18, top, 6.92, 0.38, label, 15.5, bold=True, color=BLUE)
        text(s, 6.18, top + 0.39, 6.98, 0.49, value, 15.5, serif=True)
    text(
        s,
        0.36,
        6.00,
        12.61,
        0.53,
        f"Абсолютная ошибка   |ŷ − y| ≈ |{estimate} − ({y})| = {error}",
        18,
        bold=True,
        center=True,
        color=BLUE,
    )
    caption(
        s,
        "Коэффициент диффузии ν и скорость переноса v оценили по 192 другим строкам. Здесь они фиксированы.",
        center=True,
    )


def duffing(deck):
    _, results = defense_results.duffing_comparison()
    comparisons = []
    for key, label in [
        ("A", "Опыт A · q₀ → 0,4q₀"),
        ("B", "Опыт B · v₀ → 1,5v₀"),
    ]:
        row = results.loc[key]
        comparisons.append(
            (
                label,
                f"S = {fmt(row.similarity,3)}    ·    Тестовая ошибка L₂ = {fmt(100*row.l2,2)}%",
            )
        )
    pair(
        deck,
        "Как начальная скорость выявила кубический член",
        ["spring", "free_duffing"],
        "Разберём единственный дополнительный точный прогноз B по сравнению с A. Это пятая реализация свободного осциллятора Дуффинга, запуск 41. q — отклонение, q′ — скорость, q″ — ускорение. При уменьшении отклонения до 40 процентов критерий выбрал линейную модель. Во втором опыте увеличили начальную скорость в полтора раза относительно обычного опыта. Обратите внимание на нижнюю ветвь справа. Квадрат координаты умножается на саму координату, затем на коэффициент b. Эту величину вычитаем из линейного ускорения. Из двенадцати кандидатов в обоих случаях выбирали с теми же параметрами. Тестовый отклик в выборе не участвовал.",
        "q — отклонение, q′ — скорость, q″ — ускорение. Нижняя ветвь справа вычисляет bq³.",
        comparison=comparisons,
    )
