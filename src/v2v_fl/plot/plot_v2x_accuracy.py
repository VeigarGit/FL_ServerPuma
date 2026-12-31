"""Acurácia após cada encontro para uma ou mais execuções V2X."""

import math
import sys

# Personalização deste PDF. A ordem das curvas segue os argumentos --run-dir.
FILENAME = "encounter_accuracy.pdf"
FIGSIZE = (12, 7)
TITLE = ""  # Vazio oculta o título.
X_LABEL = "Encounter"
Y_LIMITS = (0, 100)
FONT_SIZE = 24
SHOW_GRID = True
LEGEND = {"loc": "best", "fontsize": 16}
LABELS = {0: "V2V", 1: "V2I"}  # Exemplo: {0: "V2V", 1: "V2I"}. Vazio usa os nomes das execuções.
ACCURACY = "mean"  # mean ou weighted
Y_LABELS = {
    "mean": "Mean post-encounter accuracy (%)",
    "weighted": "Post-encounter accuracy (%)",
}
SHOW_PARTICIPANTS = True
ANNOTATION_SIZE = 12
LINE_WIDTH = 2
MARKER_SIZE = 7
STYLES = [
    {"color": "#1f77b4", "marker": "o", "ls": "-"},
    {"color": "#d62728", "marker": "s", "ls": "--"},
    {"color": "#2ca02c", "marker": "D", "ls": "-."},
    {"color": "#ff7f0e", "marker": "^", "ls": ":"},
    {"color": "#9467bd", "marker": "v", "ls": "-"},
    {"color": "#8c564b", "marker": "P", "ls": "--"},
    {"color": "#e377c2", "marker": "X", "ls": "-."},
    {"color": "#17becf", "marker": "h", "ls": ":"},
    {"color": "#bcbd22", "marker": "*", "ls": "-"},
    {"color": "#7f7f7f", "marker": "d", "ls": "--"},
]


def add_arguments(parser):
    parser.add_argument("--accuracy", choices=Y_LABELS, default=ACCURACY)


def metric_and_label(args):
    return f"accuracy_{args.accuracy}", Y_LABELS[args.accuracy]


def value(event, metric):
    evaluated = event.get("evaluated_count", 0)
    if not evaluated or evaluated != event.get("participant_count"):
        return None
    result = event.get(metric)
    return result if type(result) in (int, float) and 0 <= result <= 100 else None


def draw(ax, ids, values, events, index, count, label):
    style = STYLES[index % len(STYLES)]
    ax.plot(ids, values, **style, linewidth=LINE_WIDTH, markersize=MARKER_SIZE, label=label)
    if SHOW_PARTICIPANTS:
        for encounter_id, result, event in zip(ids, values, events, strict=True):
            if math.isfinite(result):
                ax.annotate(
                    f"n={event['participant_count']}",
                    (encounter_id, result),
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="center",
                    fontsize=ANNOTATION_SIZE,
                    color=style["color"],
                )


if __name__ == "__main__":
    if __package__:
        from .plot_all import main
    else:
        from plot_all import main

    main(sys.modules[__name__])
