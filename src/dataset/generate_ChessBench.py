"""Gerador federado do benchmark ChessBench (DeepMind Searchless Chess Action-Value).

Reproduz os registros do protocolo Decision Index (`ChessBench-legal-move`) no
formato `__d1_record__`, incluindo suporte a empates exatos de valor ótimo (`accepted`)
e particionamento Non-IID estratificado por fase da partida e peça vencedora.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import struct
import urllib.request
from pathlib import Path

import chess
import numpy as np

from dataset.utils.dataset_utils import check, save_file, separate_data, split_data

CHESS_URL = "https://storage.googleapis.com/searchless_chess/data/test/action_value_data.bag"
CHESS_SHA256 = "5f73aac8f60e31734cdbf276ba3fca8d5ba5cb6171ba600e31af4f36327986b0"
CHESS_QUESTION = (
    "Choose the strongest legal move for the side to move. "
    "Board rows run from rank 8 to rank 1; columns a to h. "
    "Uppercase pieces are white. All legal moves are supplied."
)

default_dir_path = Path(__file__).resolve().parent / "ChessBench"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_with_sha256(url: str, dest: Path, expected_sha: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        got = _sha256_file(dest)
        if got == expected_sha:
            return dest
        dest.unlink()

    tmp = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "FL_ServerPuma/1.0"})
    h = hashlib.sha256()
    print(f"Baixando {url} ...")
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            h.update(chunk)

    got = h.hexdigest()
    if got != expected_sha:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 inválido para {dest.name}: {got} != {expected_sha}")
    tmp.replace(dest)
    return dest


def _bag_records(path: Path):
    """Itera sobre os registros binários de um arquivo `.bag` indexado no final."""
    buf = memoryview(path.read_bytes())
    index = struct.unpack_from("<Q", buf, len(buf) - 8)[0]
    if not (0 < index < len(buf) and (len(buf) - index) % 8 == 0):
        raise ValueError(f"Índice inválido no arquivo bag: {path}")
    start = 0
    for offset in range(index, len(buf), 8):
        end = struct.unpack_from("<Q", buf, offset)[0]
        if not (start <= end <= index):
            raise ValueError(f"Offsets corrompidos em {path}")
        yield buf[start:end]
        start = end


def _decode_bag(record: memoryview) -> tuple[str, str, float]:
    offset = 0
    strings: list[str] = []
    for _ in range(2):
        length = shift = 0
        while True:
            byte = record[offset]
            offset += 1
            length |= (byte & 127) << shift
            if byte < 128:
                break
            shift += 7
        strings.append(bytes(record[offset : offset + length]).decode("utf-8"))
        offset += length
    value = struct.unpack_from(">d", record, offset)[0]
    if not (math.isfinite(value) and 0.0 <= value <= 1.0):
        raise ValueError(f"Valor fora de [0, 1] no registro ChessBench: {value}")
    return strings[0], strings[1], value


def _stratified_subsample(items: list[tuple], max_samples: int) -> list[tuple]:
    """Seleciona `max_samples` posições mantendo a proporção entre os 18 estratos táticos."""
    if max_samples <= 0 or len(items) <= max_samples:
        return items

    by_stratum: dict[int, list[tuple]] = collections.defaultdict(list)
    for item in items:
        by_stratum[item[-1]].append(item)

    total = len(items)
    rng = random.Random(1)
    selected: list[tuple] = []
    leftovers: list[tuple] = []

    quotas = {s: (len(group) * max_samples) // total for s, group in by_stratum.items()}
    remainder = max_samples - sum(quotas.values())
    order_strata = sorted(
        by_stratum,
        key=lambda s: (len(by_stratum[s]) * max_samples) % total,
        reverse=True,
    )
    for s in order_strata[:remainder]:
        quotas[s] += 1

    for s in sorted(by_stratum):
        group = list(by_stratum[s])
        rng.shuffle(group)
        q = min(quotas[s], len(group))
        selected.extend(group[:q])
        leftovers.extend(group[q:])

    if len(selected) < max_samples:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: max_samples - len(selected)])
    selected.sort(key=lambda item: item[0])
    return selected


def _collect_eligible_positions(bag_path: Path, max_samples: int) -> list[tuple]:
    by_fen: dict[str, dict[str, float]] = collections.defaultdict(dict)
    for record in _bag_records(bag_path):
        fen, move, value = _decode_bag(record)
        by_fen[fen][move] = value

    eligible: list[tuple] = []
    for fen in sorted(by_fen):
        values = by_fen[fen]
        board = chess.Board(fen)
        legal = {m.uci(): m for m in board.legal_moves}
        if set(legal) != set(values) or not (2 <= len(legal) <= 255):
            continue
        best = max(values.values())
        accepted_moves = sorted(k for k, val in values.items() if val == best)

        piece_count = len(board.piece_map())
        phase = 0 if piece_count <= 12 else (1 if piece_count <= 24 else 2)
        first_move = legal[accepted_moves[0]]
        piece_type = board.piece_type_at(first_move.from_square) or chess.PAWN
        stratum = phase * 6 + (int(piece_type) - 1)
        eligible.append((fen, values, accepted_moves, stratum))

    print(f"Posições ChessBench elegíveis no teste oficial: {len(eligible)}")
    return _stratified_subsample(eligible, max_samples)


def generate_dataset(
    dir_path: Path,
    num_clients: int,
    niid: bool,
    balance: bool,
    partition: str | None,
    max_samples: int = 12000,
) -> None:
    random.seed(1)
    np.random.seed(1)
    dir_path.mkdir(parents=True, exist_ok=True)

    config_path = dir_path / "config.json"
    train_path = dir_path / "train"
    test_path = dir_path / "test"
    classes_path = dir_path / "classes.json"

    if check(config_path, train_path, test_path, num_clients, niid, balance, partition):
        print("Dataset ChessBench já está preparado!")
        return

    bag_path = _download_with_sha256(
        CHESS_URL, dir_path / "raw" / "chessbench-test-action-value.bag", CHESS_SHA256
    )
    selected = _collect_eligible_positions(bag_path, max_samples=max_samples)
    print(f"Posições selecionadas para partição federada: {len(selected)}")

    texts: list[str] = []
    labels: list[int] = []
    strata: list[int] = []
    max_options = 0

    for fen, _values, accepted_moves, stratum in selected:
        board = chess.Board(fen)
        moves = {m.uci(): m for m in board.legal_moves}
        order = sorted(
            moves,
            key=lambda m: hashlib.sha256((fen + ":" + m).encode()).digest(),
        )
        options = {m: f"{m} ({board.san(moves[m])})" for m in order}
        accepted_idx = [order.index(m) for m in accepted_moves]
        max_options = max(max_options, len(order))

        record = {
            "__d1_record__": True,
            "state": {
                "fen": fen,
                "board": str(board),
                "side_to_move": "white" if board.turn else "black",
            },
            "question": CHESS_QUESTION,
            "options": options,
            "accepted": accepted_idx,
        }
        texts.append(json.dumps(record, ensure_ascii=False))
        labels.append(accepted_idx[0])
        strata.append(stratum)

    with classes_path.open("w", encoding="utf-8") as f:
        json.dump(
            {str(i): f"move_{i}" for i in range(max_options)},
            f,
            indent=2,
            ensure_ascii=False,
        )

    texts_arr = np.array(texts, dtype=object)
    labels_arr = np.array(labels, dtype=np.int64)
    indices = np.arange(len(selected), dtype=np.int64)
    strata_arr = np.array(strata, dtype=np.int64)

    part_X, _, _ = separate_data(
        (indices, strata_arr),
        num_clients,
        18,
        niid=niid,
        balance=balance,
        partition=partition,
        class_per_client=4 if niid and partition == "pat" else None,
    )

    X, y, statistic = [], [], []
    for client_indices in part_X:
        c_idx = np.asarray(client_indices, dtype=np.int64)
        c_y = labels_arr[c_idx]
        X.append(texts_arr[c_idx])
        y.append(c_y)
        statistic.append([(int(lbl), int((c_y == lbl).sum())) for lbl in np.unique(c_y)])

    train_data, test_data = split_data(X, y)
    save_file(
        config_path,
        train_path,
        test_path,
        train_data,
        test_data,
        num_clients,
        max_options,
        statistic,
        niid=niid,
        balance=balance,
        partition=partition,
    )
    print(f"Dataset ChessBench particionado com sucesso (max_options={max_options})!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gerador Federado do Dataset ChessBench")
    parser.add_argument("niid_pos", nargs="?", default=None, help="noniid ou iid")
    parser.add_argument("balance_pos", nargs="?", default=None, help="balance ou -")
    parser.add_argument("partition_pos", nargs="?", default=None, help="dir ou pat")
    parser.add_argument("clients_pos", nargs="?", default=None, help="Número de clientes")
    parser.add_argument("--num-clients", type=int, default=16, help="Número de clientes")
    parser.add_argument("--niid", action="store_true", help="Non-IID")
    parser.add_argument("--balance", action="store_true", help="Balanceado")
    parser.add_argument(
        "--partition", type=str, default="dir", choices=["dir", "pat"], help="Tipo de partição"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=12000,
        help="Máximo de posições estratificadas (0 = todas 61.833)",
    )
    parser.add_argument("--output-dir", type=Path, default=default_dir_path, help="Pasta de saída")

    args = parser.parse_args()
    niid = bool(args.niid_pos == "noniid" or args.niid)
    balance = bool(args.balance_pos == "balance" or args.balance)
    partition = (
        args.partition_pos if args.partition_pos and args.partition_pos != "-" else args.partition
    )
    num_clients = (
        int(args.clients_pos)
        if args.clients_pos and args.clients_pos.isdigit()
        else args.num_clients
    )

    generate_dataset(
        args.output_dir,
        num_clients,
        niid,
        balance,
        partition,
        max_samples=args.max_samples,
    )
