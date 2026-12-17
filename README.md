# Восстановление дифференциальных уравнений по данным

[Основной ноутбук с результатами](notebooks/research.ipynb) · [Презентация PDF](outputs/research/research.pdf) · [PowerPoint](outputs/research/research.pptx) · [Альбом 40 графов](outputs/research/more_graphs/atlas.pdf)

По таблицам значений поля и его производных свёрточная сеть предлагает до 12 вычислительных графов правой части уравнения. Для каждого графа мы оцениваем коэффициенты методом наименьших квадратов. Затем выбираем формулу по ошибкам в обычном и повторном опытах с учётом числа рёбер.

## Что показал эксперимент

Основная серия включает 1 160 симуляций для 40 уравнений. На 30 знакомых формулах мы меняли параметры и начальные условия. Ещё 10 формул полностью исключили из обучения. Каждую тестовую реализацию оценивали в трёх запусках CNN.

| Проверка | Точных без интервенции | Точных с A | S без интервенции | S с A |
|---|---:|---:|---:|---:|
| Знакомые уравнения | 597 из 720 | 603 из 720 | 0,906 | 0,909 |
| Новые уравнения | 1 из 240 | 1 из 240 | 0,377 | 0,378 |

Сходство S учитывает общие вершины и рёбра. На новых уравнениях только один из 240 списков кандидатов содержал точный граф. Повторный опыт помогает различать уже предложенные формулы, когда их прогнозы расходятся.

В разделах 1–8 ноутбука разобрана контрольная серия из 19 уравнений, в разделах 9–10 — основная серия, выбор весов и интервенции. [Описание данных, источников и контрольных сумм](DATA_SOURCES.md).

## Запуск

Нужен Python 3.10 или новее. Выполняйте команды из корня проекта.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m tools.execute_notebook
```

Ноутбук использует наблюдения из `data/` и сохранённые прогнозы из `outputs/research/`. Его можно выполнить без обучения. При чтении проверяются SHA-256 входных файлов. Веса `.pt` создаются локально при обучении. Если они присутствуют, их контрольные суммы также проверяются.

Код симуляций, обучения и отбора графов находится в `src/`, тесты в `tests/`, сборка таблиц и отчётов в `tools/`. Команда `python -m tools.build_research` пересоздаёт ноутбук из исходника и очищает вывод ячеек. После неё снова выполните `python -m tools.execute_notebook`.

## Сборка презентации

Для построения графов нужен Graphviz с командой `dot`. Для экспорта в PDF нужен LibreOffice.

```bash
python -m pip install -r requirements-presentation.txt
python -m tools.research_slides --pdf
```

## Повторное обучение

Следующие команды перезаписывают прогнозы и манифесты. Для независимого пересчёта используйте отдельную копию проекта. Исходные наблюдения для 11 уравнений находятся в `data/differential/`. Внешние примеры из `data/prepared/` служат для отдельной проверки. Обучение и повторная оценка моделей требуют PyTorch.

```bash
python -m src.more_graphs
python -m unittest discover -s tests -v
python -m src.research_train
python -m src.research_experiment
python -m src.research_controls
python -m src.research_train --sizes small large
python -m src.research_train --sizes small base large --per-family 6
python -m src.research_sizes
python -m src.research_train --sizes deepsets residual attention
python -m src.research_train --sizes deepsets residual attention --per-family 6
python -m src.research_sizes --architectures
python -m tools.size_report
python -m src.graph_experiment train
python -m src.graph_experiment assess
python -m src.graph_experiment manifest
python -m src.graph_baselines
python -m src.criterion_study
python -m src.intervention_study
python -m tools.transport_candidates
python -m tools.graph_report
```

После пересчёта выполните `python -m tools.execute_notebook`. Числа в тексте отчёта относятся к сохранённым запускам с seed 17, 23 и 41.
