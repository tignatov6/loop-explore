# Parameter efficiency (ум на параметр)

Отдельное направление: объективная метрика вклада каждого параметра и быстрый
стенд для идей, пока идёт Stage A.

* `METRIC.md` — методика: `U`, `PE_raw`, калиброванные эффективные параметры `R`,
  планка шума, цена в FLOPs, ограничения метрики.
* `IDEAS.md` — журнал идей и результатов (включая режим измерения).
* `runs/journal.jsonl` — база всех прогонов (append-only, по одному рекорду на идею).
* `index.html` — страница прогресса: график лучшего результата по номеру
  эксперимента с подписями точек улучшения, таблица лидеров по `R`, калибровка,
  все прогоны.

## Запуск

```bash
python run_ideas.py list                     # реестр идей
python run_ideas.py calibrate                # опорная семья L(P) (d8..d24)
python run_ideas.py preset batch1 --seeds 0,1,2
python run_ideas.py run loop_mid2 --seeds 0,1,2,3,4,5,6
python src/pe_metric.py && python build_site.py   # пересобрать метрику и страницу
```

Стенд: MNIST-1D, 40 токенов, 4000 train / 1000 test, бюджет 1500 шагов × batch 64,
lr 1e-3, ~25 с на сид на 2 vCPU.
