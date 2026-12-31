"""Volume de dados por encontro para uma ou mais execuções V2X."""

import sys

# Personalização deste PDF. A ordem das curvas segue os argumentos --run-dir.
FILENAME = "encounter_data_transfer.pdf"
FIGSIZE = (12, 7)
TITLE = ""  # Vazio oculta o título.
X_LABEL = "Encounter"
Y_LIMITS = (0, None)
FONT_SIZE = 24
SHOW_GRID = True
LEGEND = {"loc": "best", "fontsize": 16}
LABELS = {0: "V2V", 1: "V2I"}  # Exemplo: {0: "V2V", 1: "V2I"}. Vazio usa os nomes das execuções.
Y_LABEL = "Data (MiB)"
GROUP_WIDTH = 0.8
BAR_ALPHA = 0.85
EDGE_COLOR = "black"
COLORS = [
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#ff7f0e",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
    "#bcbd22",
    "#7f7f7f",
]


def add_arguments(parser):
    """Este gráfico usa somente os argumentos comuns."""


def metric_and_label(args):
    return "transfer_bytes", Y_LABEL


def value(event, metric):
    fields = [event.get("upload_bytes"), event.get("download_bytes")]
    if event.get("byte_counts_complete") and all(type(v) is int and v >= 0 for v in fields):
        return sum(fields) / (1024 * 1024)
    return None


def draw(ax, ids, values, events, index, count, label):
    width = GROUP_WIDTH / count
    ax.bar(
        ids + (index - (count - 1) / 2) * width,
        values,
        width=width,
        color=COLORS[index % len(COLORS)],
        edgecolor=EDGE_COLOR,
        alpha=BAR_ALPHA,
        label=label,
    )


if __name__ == "__main__":
    if __package__:
        from .plot_all import main
    else:
        from plot_all import main

    main(sys.modules[__name__])
