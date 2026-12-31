"""Tempo de troca por encontro para uma ou mais execuções V2X."""

import sys

# Personalização deste PDF. A ordem das curvas segue os argumentos --run-dir.
FILENAME = "encounter_exchange_time.pdf"
FIGSIZE = (12, 7)
TITLE = ""  # Vazio oculta o título.
X_LABEL = "Encounter"
Y_LIMITS = (0, None)
FONT_SIZE = 24
SHOW_GRID = True
LEGEND = {"loc": "best", "fontsize": 16}
LABELS = {0: "V2V", 1: "V2I"}  # Exemplo: {0: "V2V", 1: "V2I"}. Vazio usa os nomes das execuções.
TIME_METRIC = "protocol_time"  # protocol_time ou total_time
Y_LABELS = {
    "protocol_time": "Communication time (s)",
    "total_time": "Total encounter time including evaluation (s)",
}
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
    parser.add_argument("--time-metric", choices=Y_LABELS, default=TIME_METRIC)


def metric_and_label(args):
    return args.time_metric, Y_LABELS[args.time_metric]


def value(event, metric):
    return event.get(metric)


def draw(ax, ids, values, events, index, count, label):
    style = STYLES[index % len(STYLES)]
    ax.plot(ids, values, **style, linewidth=LINE_WIDTH, markersize=MARKER_SIZE, label=label)


if __name__ == "__main__":
    if __package__:
        from .plot_all import main
    else:
        from plot_all import main

    main(sys.modules[__name__])
