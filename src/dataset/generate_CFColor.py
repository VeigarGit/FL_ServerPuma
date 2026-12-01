"""Gerador federado do benchmark CFColor (Collaborative Filtering of Color Aesthetics).

Reproduz os pares determinísticos do protocolo Decision Index sobre o dataset
original de O'Donovan et al. (CAe 2014) no formato `__d1_record__`, garantindo
particionamento Non-IID sem vazamento de usuários entre clientes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from dataset.utils.dataset_utils import (
    alpha,
    batch_size,
    check,
    save_file,
    separate_data,
    split_data,
    train_ratio,
)

CF_URL = "https://www.dgp.toronto.edu/~donovan/cfcolor/cfcolor.zip"
CF_SHA256 = "47c07095642cfab3c2eeab366a5d152b07783cbb5af390cbfda7d7c13db4b54c"
CF_QUESTION = (
    "Which five-color palette would this user rate more highly, "
    "given their earlier ratings?"
)

default_dir_path = Path(__file__).resolve().parent / "CFColor"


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
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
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


def _ensure_cfcolor_extracted(raw_dir: Path) -> Path:
    zip_path = _download_with_sha256(CF_URL, raw_dir / "cfcolor.zip", CF_SHA256)
    extract_dir = raw_dir / "cfcolor"
    release_dir = extract_dir / "release"
    ratings_file = release_dir / "allMTurkRatings.mat"
    themes_file = release_dir / "themeData.mat"
    if not (ratings_file.exists() and themes_file.exists()):
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.infolist():
                if ".." in Path(member.filename).parts:
                    continue
                zf.extract(member, extract_dir)
    if (release_dir / "allMTurkRatings.mat").exists():
        return release_dir
    for p in extract_dir.rglob("allMTurkRatings.mat"):
        return p.parent
    raise FileNotFoundError("Arquivos .mat do CFColor não encontrados após extração.")


def _hex(rgb_row: np.ndarray) -> list[str]:
    return [
        "#" + "".join(f"{int(round(float(x) * 255)):02x}" for x in rgb_row[i : i + 3])
        for i in range(0, 15, 3)
    ]


def _palette_luminance(rgb_row: np.ndarray) -> float:
    lums = [
        0.2126 * float(rgb_row[i])
        + 0.7152 * float(rgb_row[i + 1])
        + 0.0722 * float(rgb_row[i + 2])
        for i in range(0, 15, 3)
    ]
    return sum(lums) / len(lums)


def _build_cfcolor_rows(release_dir: Path) -> list[dict]:
    """Constrói os pares de preferência de paletas conforme o protocolo Decision Index."""
    ratings_mat = loadmat(release_dir / "allMTurkRatings.mat", squeeze_me=True)
    themes_mat = loadmat(release_dir / "themeData.mat", squeeze_me=True, struct_as_record=False)
    rgb = np.asarray(themes_mat["datapoints"].rgb)
    train_vec = np.asarray(ratings_mat["train_vec"])
    test_vec = np.asarray(ratings_mat["test_vec"])

    color_keys = [tuple(_hex(x)) for x in rgb]
    rows: list[dict] = []

    for user in sorted(set(test_vec[:, 0].tolist())):
        hist = train_vec[train_vec[:, 0] == user]
        raw_hist: dict[int, set[int]] = {}
        for _, pal_id, rating in hist:
            raw_hist.setdefault(int(pal_id), set()).add(int(rating))
        uniq = {p: next(iter(rs)) for p, rs in raw_hist.items() if len(rs) == 1}
        hist_order = sorted(
            uniq.items(),
            key=lambda z: hashlib.sha256(f"{user}:{z[0]}".encode()).hexdigest(),
        )

        raw_test: dict[int, set[int]] = {}
        for _, pal_id, rating in test_vec[test_vec[:, 0] == user]:
            raw_test.setdefault(int(pal_id), set()).add(int(rating))
        candidates = [(p, next(iter(rs))) for p, rs in raw_test.items() if len(rs) == 1]

        seed = int(hashlib.sha256(f"user:{user}".encode()).hexdigest()[:16], 16)
        rng = np.random.default_rng(seed)
        rng.shuffle(candidates)

        for (pa, ra), (pb, rb) in zip(candidates[::2], candidates[1::2], strict=False):
            if abs(ra - rb) < 2 or color_keys[pa - 1] == color_keys[pb - 1]:
                continue
            history = []
            for hp, hr in hist_order:
                if hp not in (pa, pb) and color_keys[hp - 1] not in (
                    color_keys[pa - 1],
                    color_keys[pb - 1],
                ):
                    history.append({"colors": list(color_keys[hp - 1]), "rating": int(hr)})
                    if len(history) == 8:
                        break
            if len(history) < 4:
                continue

            flip = int(hashlib.sha256(f"pair:{user}:{pa}:{pb}".encode()).hexdigest()[-1], 16) % 2
            a, b = ((pb, rb), (pa, ra)) if flip else ((pa, ra), (pb, rb))
            pref_id = a[0] if a[1] > b[1] else b[0]
            expected_label = 0 if a[1] > b[1] else 1
            record = {
                "__d1_record__": True,
                "state": {
                    "history": history,
                    "rating_scale": "1 = lowest preference; 5 = highest preference",
                },
                "question": CF_QUESTION,
                "options": {
                    "A": json.dumps(list(color_keys[a[0] - 1]), ensure_ascii=False),
                    "B": json.dumps(list(color_keys[b[0] - 1]), ensure_ascii=False),
                },
            }
            rows.append(
                {
                    "user_id": int(user),
                    "text": json.dumps(record, ensure_ascii=False),
                    "label": expected_label,
                    "rating_gap": abs(int(ra) - int(rb)),
                    "pref_lum": _palette_luminance(rgb[pref_id - 1]),
                }
            )
    return rows


def _partition_cfcolor_noniid(
    rows: list[dict], num_clients: int, partition: str | None, balance: bool
) -> tuple[list[np.ndarray], list[np.ndarray], list[list[tuple[int, int]]]]:
    """Agrupa pares por user_id sem vazamento via Dirichlet por perfil cromático."""
    by_user: dict[int, list[dict]] = {}
    for row in rows:
        by_user.setdefault(row["user_id"], []).append(row)

    user_ids = sorted(by_user)
    num_users = len(user_ids)
    total_samples = len(rows)
    least_samples = int(min(batch_size / (1 - train_ratio), total_samples / num_clients / 2))

    # Estratos por perfil do usuário: tercil de luminância preferida (0..2) × gap dominante (0..2)
    lums = [float(np.mean([r["pref_lum"] for r in by_user[u]])) for u in user_ids]
    q33, q67 = np.quantile(lums, [1 / 3, 2 / 3])
    strata: dict[int, list[int]] = {s: [] for s in range(9)}
    for u, lum in zip(user_ids, lums, strict=True):
        lum_bin = 0 if lum < q33 else (1 if lum < q67 else 2)
        mean_gap = float(np.mean([r["rating_gap"] for r in by_user[u]]))
        gap_bin = 0 if mean_gap < 2.4 else (1 if mean_gap < 3.0 else 2)
        strata[lum_bin * 3 + gap_bin].append(u)

    user_rng = np.random.default_rng(1)
    if partition == "pat":
        # Cada cliente recebe subconjunto contíguo de usuários ordenados por estrato
        ordered = [u for s in range(9) for u in strata[s]]
        chunks = np.array_split(ordered, num_clients)
        client_users = [chunk.tolist() for chunk in chunks]
    else:
        client_users = [[] for _ in range(num_clients)]
        max_cap = int(1.55 * total_samples / num_clients)
        best_alloc = None
        best_score = (-1, float("-inf"))
        for attempt in range(400):
            cand = [[] for _ in range(num_clients)]
            counts = [0] * num_clients
            for s in range(9):
                u_list = list(strata[s])
                if not u_list:
                    continue
                user_rng.shuffle(u_list)
                props = user_rng.dirichlet(np.repeat(alpha, num_clients))
                if not balance:
                    props = np.array(
                        [p * (counts[j] < max_cap) for j, p in enumerate(props)],
                        dtype=np.float64,
                    )
                if props.sum() <= 0:
                    props = np.ones(num_clients, dtype=np.float64)
                props = props / props.sum()
                cuts = (np.cumsum(props) * len(u_list)).astype(int)[:-1]
                for j, group in enumerate(np.split(np.array(u_list, dtype=np.int64), cuts)):
                    for u in group.tolist():
                        u_cnt = len(by_user[u])
                        target = j
                        if not balance and counts[target] + u_cnt > max_cap:
                            under = [
                                k for k in range(num_clients) if counts[k] + u_cnt <= max_cap
                            ]
                            pool = under if under else list(range(num_clients))
                            target = min(pool, key=lambda k: counts[k])
                        cand[target].append(u)
                        counts[target] += u_cnt
            min_cnt = min(counts)
            max_cnt = max(counts)
            overflow = max(0, max_cnt - max_cap)
            score = (1 if min_cnt >= least_samples else 0, min_cnt - overflow)
            if score > best_score:
                best_score = score
                best_alloc = cand
            if min_cnt >= least_samples and max_cnt <= max_cap + 60:
                break
            if attempt == 399 and best_alloc is not None:
                print(
                    f"Aviso CFColor: melhor tentativa teve min={min_cnt}, max={max_cnt} "
                    f"(meta min>={least_samples}, max<={max_cap}) com {num_users} usuários."
                )
        client_users = best_alloc or [[] for _ in range(num_clients)]

    X, y, statistic = [], [], []
    for u_list in client_users:
        c_rows = [r for u in u_list for r in by_user[u]]
        c_x = np.array([r["text"] for r in c_rows], dtype=object)
        c_y = np.array([r["label"] for r in c_rows], dtype=np.int64)
        X.append(c_x)
        y.append(c_y)
        statistic.append([(int(lbl), int((c_y == lbl).sum())) for lbl in np.unique(c_y)])
    return X, y, statistic


def generate_dataset(
    dir_path: Path,
    num_clients: int,
    niid: bool,
    balance: bool,
    partition: str | None,
    max_samples: int = 0,
) -> None:
    random.seed(1)
    np.random.seed(1)
    dir_path.mkdir(parents=True, exist_ok=True)

    config_path = dir_path / "config.json"
    train_path = dir_path / "train"
    test_path = dir_path / "test"
    classes_path = dir_path / "classes.json"

    if check(config_path, train_path, test_path, num_clients, niid, balance, partition):
        print("Dataset CFColor já está preparado!")
        return

    release_dir = _ensure_cfcolor_extracted(dir_path / "raw")
    rows = _build_cfcolor_rows(release_dir)
    if max_samples > 0 and len(rows) > max_samples:
        by_user: dict[int, list[dict]] = {}
        for row in rows:
            by_user.setdefault(row["user_id"], []).append(row)
        users = sorted(by_user)
        random.Random(1).shuffle(users)
        sampled: list[dict] = []
        for u in users:
            sampled.extend(by_user[u])
            if len(sampled) >= max_samples:
                break
        rows = sampled

    print(
        f"Total de pares CFColor: {len(rows)} "
        f"({len({r['user_id'] for r in rows})} usuários)"
    )

    with classes_path.open("w", encoding="utf-8") as f:
        json.dump({"0": "A", "1": "B"}, f, indent=2, ensure_ascii=False)

    if niid:
        X, y, statistic = _partition_cfcolor_noniid(rows, num_clients, partition, balance)
    else:
        texts = np.array([r["text"] for r in rows], dtype=object)
        labels = np.array([r["label"] for r in rows], dtype=np.int64)
        X, y, statistic = separate_data(
            (texts, labels),
            num_clients,
            2,
            niid=False,
            balance=balance,
            partition="pat",
        )

    train_data, test_data = split_data(X, y)
    save_file(
        config_path,
        train_path,
        test_path,
        train_data,
        test_data,
        num_clients,
        2,
        statistic,
        niid=niid,
        balance=balance,
        partition=partition,
    )
    print("Dataset CFColor particionado com sucesso!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gerador Federado do Dataset CFColor")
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
        "--max-samples", type=int, default=0, help="Limite opcional de pares (0 = todos 11.821)"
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
