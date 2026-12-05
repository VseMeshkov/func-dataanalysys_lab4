# Происхождение данных и заимствованного кода

## Основной эксперимент

Генератор `src/differential.py` строит наблюдения для 11 структур ОДУ и УЧП. Волновые и тепловые решения заданы пространственными модами. Осцилляторы и баланс завихренности интегрируются методом Рунге–Кутты четвёртого порядка. Для завихренности используются псевдоспектральные производные на периодической сетке 16×16. После изменения условий решение и производные рассчитываются повторно при тех же коэффициентах.

В `data/differential/` сохранены состояния, производные, эталонные графы и коэффициенты. [Манифест](data/differential/manifest.json) содержит SHA-256 и seed 352, 921 и 1729 для обучающих, валидационных и итоговых реализаций соответственно. Seed обучения CNN и прогнозы сохранены в [результатах](outputs/differential/results.json).

## Внешняя проверка

Таблицы и разбиения перенесены из репозитория [ILIAHHne63/lab4](https://github.com/ILIAHHne63/lab4/tree/99df0241b1ead958fddc1383a8747fe9ac6e2c07). Версия и SHA-256 указаны в [манифесте](data/provenance.json). Из архива `data/prepared/` в основном эксперименте используются четыре таблицы. При выборе графа на них учитываются валидационная ошибка и число рёбер.

| Таблица | Вид данных и первичный источник |
| --- | --- |
| `t01_ns2d_spectral` | Спектральный расчёт Навье–Стокса 2D, `cfdgasman/equation-discovery` |
| `t05_spring_measurement` | Измерения тележки с пружиной, Schmidt и Lipson, *Science*, DOI `10.1126/science.1165893`, файл `real_linear_a_1.txt` |
| `t08_single_wave` | Аналитическое одномодовое волновое поле, `VseMeshkov/WavePropagation` |
| `t09_pendulum_measurement` | Измерения маятника, Schmidt и Lipson, файл `real_pend_a_1.txt` из `invar_datasets.zip` |

Дополнительные сведения о версиях, генераторах и разбиениях указаны в [документации исходной коллекции](https://github.com/ILIAHHne63/lab4/blob/99df0241b1ead958fddc1383a8747fe9ac6e2c07/data/collection/verified/README.md). Для сторонних данных и кода действуют условия их источников.

## Код и оформление

Из проекта `ILIAHHne63/lab4` адаптированы `lab4_core/network/graph.py`, `lab4_core/network/expressions.py` и `data/synthetic.py`. Соответствующие модули находятся в `src/graph.py`, `src/expressions.py` и `src/synthetic.py`. При оформлении эксперимента использован пример [LoopTransformerInDoCalculus](https://github.com/papayiv/LoopTransformerInDoCalculus/tree/0cb5ab56b64f2666998cb33af7b4669b9277b0ae).
