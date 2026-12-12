# Результаты

## Итоговая проверка на новых страницах

- [Общие пороги для двух форматов](stage3_calibration/selected_thresholds.csv) выбраны на 500 страницах до оценки тестовых меток.
- [Итоговый тест на 627 примерах](stage3_final_test/) — риск и охват в `test_summary.csv`, разбивка по классам в `test_by_class.csv`, AURC, оценка Брайера и затраты в `summary.csv`.
- [Ошибки при недостатке информации](stage4_nei/) и [потерянные правильные ответы](stage4_abstentions/).
- [95% доверительные интервалы риска и охвата](stage4_statistics/intervals.csv) и [парные разности](stage4_statistics/paired_differences.csv) приведены в долях единицы. [Описание bootstrap по страницам](../report/stage4_statistics.md).
- Графики — [охват после проверки порогов](stage4_statistics/certified_coverage.png), [риск и охват с отмеченными порогами](stage4_statistics/risk_coverage.png), [распределение margin для NEI](stage4_statistics/nei_margin.png).
- [Все 13 методов](stage4_methods/comparison.csv) — ECE по 10 интервалам, AURC, оценка Брайера, стоимость и результаты betting при цели 30%. Пустой риск означает полный отказ. Для margin и отрицательной энтропии ECE и оценка Брайера не рассчитываются.
- [Парные подсчёты](stage4_methods/diagnostics.json) — статистика fit, коэффициенты регрессии в исходных единицах, изменения вердиктов и решения для REFUTES.
- [Сравнение методов](../report/stage4_methods.md) и [команды воспроизведения](../README.md#воспроизведение-на-cpu).

## Предварительные сравнения

- [Сохранённые логиты](stage2_predictions.csv), [оценки уверенности](stage2_scores.csv) и [проверка текстовых ответов](../report/stage2_ltt.md).
- [Сравнение HB и betting](stage3_checks/threshold_checks.csv), [результаты по классам](stage3_evaluation/test_by_class.csv) и [анализ пересечений страниц](../report/stage3_egor.md).
- [Ранжирование и стоимость на 676 примерах](stage3/summary.csv). Для выводов по новым страницам используется отдельный тест на 627 примерах.

## Исходная уверенность и температурная калибровка

Baseline: Qwen2.5-3B-Instruct на VitaminC. Сравниваем ответы без отказа, отказ по исходной уверенности и после temperature scaling. Источники представлены текстом и таблицами.

- [Итоговая таблица](qwen3b_baseline/calibration_summary.csv) — риск, охват, ECE, пороги и 95% доверительные интервалы.
- [Начальный эксперимент без калибровки](qwen3b_baseline/summary.csv).
- [График риска и охвата без калибровки](qwen3b_baseline/risk_coverage.png).
- [Ноутбук](baseline_vitaminc.ipynb) — расчёты и графики.
- [Описание эксперимента](../report/baseline.md).

Предсказания модели сохранены в папке [`qwen3b_baseline/`](qwen3b_baseline/).
