"""Графики для нового test. Цвета методов одинаковы для двух форматов."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

INK = "#162F46"
MUTED = "#496079"
GRID = "#DDE6EB"
TEAL = "#00796C"
BLUE = "#2959AB"
ORANGE = "#B3481D"
LAYOUTS = {"text": "Текст", "table": "Таблица"}
NAMES = {"margin": "Margin", "raw_confidence": "Макс. вероятность",
         "negative_entropy": "Отриц. энтропия", "temperature": "Температура",
         "ecl": "ECL", "lr_margin": "Регрессия по margin",
         "lr_margin_agreement": "Margin + совпадение", "lr_probs": "Три вероятности"}


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(length=0, pad=6, labelcolor=MUTED, labelsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_coverage(totals, path):
    fig = plt.figure(figsize=(12, 6.8))
    fig.text(.035, .935, "Охват на тесте после проверки общего порога",
             fontsize=18, color=INK, weight="bold")
    fig.text(.035, .88, "Число методов с подтверждённым порогом из 13. Оба формата должны пройти проверку.",
             fontsize=11, color=MUTED)
    methods = totals[totals.layout.eq("text")]
    for x, target in zip([.32, .575, .83], [.10, .25, .30]):
        fig.text(x, .82, f"Цель {target:.0%}", ha="center", color=MUTED, fontsize=11)
        for y, checker in [(.763, "HB"), (.71, "betting")]:
            count = methods.loc[(methods.checker == checker) & (methods.target == target), "threshold"].count()
            color = TEAL if count else MUTED
            fig.text(x, y, f"{count} из 13", ha="center", fontsize=12, color=color, weight="bold")
    fig.text(.035, .763, "HB", color=INK, weight="bold", fontsize=12)
    fig.text(.035, .71, "Betting", color=INK, weight="bold", fontsize=12)
    fig.text(.035, .624, "Betting при цели 30%", weight="bold", fontsize=14, color=INK)
    fig.text(.035, .58, "Точка показывает долю выданных ответов, отрезок показывает 95% интервал по страницам.",
             fontsize=10.5, color=MUTED)
    for i, (layout, name) in enumerate(LAYOUTS.items()):
        ax = fig.add_axes([.225 + .39*i, .117, .345, .384])
        style(ax)
        part = totals[(totals.layout == layout) & (totals.checker == "betting") & (totals.target == .30)]
        rows = part[part.threshold.notna()].set_index("method")
        ax.set_title(name, loc="left", fontsize=12, weight="bold", color=INK)
        ax.set(xlim=(0, .54), ylim=(len(rows)-.5, -.5), xticks=[0, .1, .2, .3, .4])
        ax.set_yticks(range(len(rows)), [NAMES.get(m, m) for m in rows.index] if not i else [])
        for j, r in enumerate(rows.itertuples()):
            ax.hlines(j, r.coverage_low, r.coverage_high, color=TEAL, lw=2)
            ax.scatter(r.coverage, j, s=48, c=TEAL, edgecolors="white", zorder=3)
            ax.text(.53, j, f"{r.coverage:.1%}".replace(".", ","), ha="right", va="center",
                    fontsize=10, color=INK, weight="bold")
    fig.text(.035, .027, "Без подтверждённого порога охват равен 0% в обоих форматах. Риск в таком случае не определён.",
             fontsize=10, color=MUTED)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_curves(curves, totals, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    fig.subplots_adjust(left=.075, right=.97, top=.73, bottom=.22, wspace=.1)
    fig.text(.035, .92, "Как меняется риск при увеличении охвата", fontsize=18,
             color=INK, weight="bold")
    methods = [("margin", "Margin", TEAL), ("lr_margin_agreement", "Margin + совпадение", ORANGE),
               ("lr_logits", "Три логита", BLUE)]
    for ax, (layout, name) in zip(axes, LAYOUTS.items()):
        style(ax)
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.set_title(name, loc="left", weight="bold", color=INK)
        ax.set(xlim=(0, 1), ylim=(0, .4), yticks=[0, .1, .2, .3, .4])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Охват", color=MUTED)
        ax.axhline(.30, color=MUTED, ls="--", lw=1.1)
        for method, title, color in methods:
            line = curves[(curves.layout == layout) & (curves.method == method)]
            ax.step(line.coverage, line.risk, where="pre", color=color, label=title, lw=1.55)
            point = totals[(totals.layout == layout) & (totals.method == method)
                           & (totals.checker == "betting") & (totals.target == .30) & totals.risk.notna()]
            ax.scatter(point.coverage, point.risk, color=color, s=100, edgecolors="white", lw=1.5, zorder=4)
    axes[0].set_ylabel("Риск", color=MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.026, .895),
               ncol=3, frameon=False, labelcolor=INK, fontsize=11)
    fig.text(.035, .072, "Линии показывают все отсечения на тесте. Точки отмечают заранее выбранные пороги betting при цели 30% (пунктир).",
             fontsize=10, color=MUTED)
    fig.text(.035, .028, "Для регрессии по трём логитам проверка не подтвердила общий порог. При нулевом охвате точки нет.",
             fontsize=10, color=MUTED)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_nei(nei, threshold, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    fig.subplots_adjust(left=.208, right=.985, top=.70, bottom=.22, wspace=.1)
    fig.text(.035, .90, "Что модель выбрала при нехватке информации", color=INK,
             fontsize=18, weight="bold")
    value = f"{threshold:.4f}".replace(".", ",")
    fig.text(.035, .823, f"В каждом формате 129 примеров с меткой NEI. Справа от порога {value} остаются только ошибки.",
             color=MUTED, fontsize=11)
    labels = ["NOT ENOUGH INFO", "REFUTES", "SUPPORTS"]
    names = ["Недостаточно данных", "Опровергается", "Подтверждается"]
    for i, (layout, name) in enumerate(LAYOUTS.items()):
        ax = axes[i]
        style(ax)
        ax.xaxis.set_major_formatter("{x:.0f}")
        ax.set(xlim=(-.5, 32), ylim=(-.6, 2.65), xticks=[0, 5, 10, 15, 20, 25])
        ax.set_yticks(range(3), names if not i else [])
        ax.set_title(name, loc="left", color=INK, fontsize=12, weight="bold")
        ax.axvspan(threshold, 26.4, color="#FDF2EA")
        ax.axvline(threshold, ls="--", color=INK, lw=1.3)
        for j, label in enumerate(labels):
            part = nei[(nei.layout == layout) & (nei.prediction == label)].sort_values("margin")
            # Сдвиг по вертикали только для читаемости близких точек.
            y = j + (np.arange(len(part)) % 5 - 2) * .075
            ax.scatter(part.margin, y, color=TEAL if j == 0 else ORANGE, s=22, alpha=.87)
            ax.text(31.5, j, f"{part.accepted_margin.sum()} / {len(part)}", ha="right", va="center",
                    color=INK, fontsize=10, weight="bold")
        ax.set_xlabel("Разница двух наибольших логитов", color=MUTED)
    fig.text(.035, .035, "Строки обозначают ответ модели. Зелёные точки верны, оранжевые ошибочны. Справа указано, сколько ответов выдано из всех в строке.",
             color=MUTED, fontsize=9.6)
    fig.savefig(path, dpi=180)
    plt.close(fig)
