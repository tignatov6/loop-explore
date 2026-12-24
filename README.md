# Looped Transformers на CPU: сравнительный эксперимент

Практическое сравнение разных способов «зацикливания» трансформера и разных
правил адаптивной остановки на маленьких моделях (CPU-only, tiny shakespeare,
char-level).

## Сетап (одинаковый для ВСЕХ конфигов)

| Параметр | Значение |
|---|---|
| Датасет | tiny shakespeare (1.1 МБ), char-level, словарь ~65 символов, `data/char_vocab.json` |
| Сплит | 95% train / 5% val (последние 5%) |
| Модель | pre-norm, RoPE, GELU-MLP (ratio 4), tied embeddings, dim 64, 4 слоя, 4 головы, ctx 64 |
| Бюджет | 3000 шагов × batch 32 × ctx 64 = 12.3M токенов (~5.8 эпохи), AdamW lr 3e-3, cosine, warmup 150 |
| Сиды | seed 42 (веса), 1234 (порядок батчей) — одинаковы во всех запусках |
| Метрики | train/val perplexity, время шага, время инференса на токен (batch=1, полный re-forward, 96 токенов после 16 warmup), пиковая RSS, число циклов, параметры |

## Варианты циклов (`loop.type`)

- `base` — обычный трансформер (4 слоя), без повторов.
- `full_stack` — весь стек из 4 слоёв повторяется N раз (веса разделяются).
- `middle_block` — prelude (1 слой) → циклический core (2 слоя) × N → coda (1 слой).
- `per_layer` — каждый слой применяется N раз подряд: b0×N, b1×N, …
- `mlp_only` — внимание по одному разу (prelude = один обычный проход), затем
  MLP-свипы по всем слоям повторяются (N−1) раз; цикл = один MLP-свип.

При N=1 все четыре типа вырождаются в `base` (проверяется в отчёте).

## Правила остановки (`stopper.type`)

- `fixed` — фиксированное N.
- `convergence` — выход, когда KL(p_{t−1}‖p_t) < eps **или** стабильность
  argmax ≥ frac (калибруется по диагностике fixed-N прогонов).
- `learned_gate` — маленькая MLP-голова на mean-pooled состоянии → p(стоп).
- `conv_trajectory` — обучаемая компрессия dim→12 + causal 1D-conv по
  траектории состояний → p(стоп).
- `conv_manual` — та же conv-голова, но на ручных признаках
  [‖Δs‖, cos, KL, стабильность argmax].

Обучение адаптивных: тело модели сначала тренируется на случайной длине
траектории N ~ U[1, Nmax] (`stop_warmup_steps`), затем стоппер обучается
straight-through схемой (ACT-подобное смешивание состояний) с штрафом
`penalty_lambda × E[cycles]`.

## Структура

```
configs/base.yaml            — общие настройки (бюджет, модель, данные)
configs/exp/*.yaml           — 21 конфиг эксперимента
configs/order_part{1,2}.txt  — порядок запусков
src/loop_lm/                 — модель, стопперы, обучение, данные
scripts/run_experiment.py    — один запуск → logs/<name>/ + строка в logs/results.csv
scripts/run_matrix.py        — последовательный прогон списка конфигов
scripts/make_report.py       — агрегация логов → report/ (таблицы, графики, PDF)
logs/<name>/                 — metrics.jsonl, summary.jsonl, config.resolved.yaml
logs/results.csv             — сводная таблица всех запусков (включая упавшие)
report/                      — итоговый PDF-отчёт с графиками
```

## Воспроизведение

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# данные: data/tinyshakespeare.txt + data/char_vocab.json уже в репозитории

# один конфиг
.venv/bin/python scripts/run_experiment.py --config configs/exp/base.yaml --logs logs

# вся матрица (последовательно, ~2–3 часа на 2 CPU-ядрах)
.venv/bin/python scripts/run_matrix.py --order configs/order_part1.txt --logs logs
.venv/bin/python scripts/run_matrix.py --order configs/order_part2.txt --logs logs

# отчёт
.venv/bin/python scripts/make_report.py
```

Пилоты и смоук-тесты лежат в `pilots/`, их логи — в `logs_pilots/` и
`logs_smoke/`.
