# Repository Guidelines

## Project Structure

- `src/system/` contains the federated learning server, client, models, and local launch scripts. CLIP and language model trainers live in `lora_clip/` and `lora_slm/`.
- `src/dataset/` contains `generate_<Dataset>.py` scripts and their generated data partitions. Keep dataset names case-sensitive, as in `generate_Cifar10.py`.
- `src/utils/` holds shared data loading, networking, and model compression code.
- `src/v2v_fl/` contains vehicle-to-vehicle and vehicle-to-infrastructure simulations. SUMO scenarios live in `maps/` and aggregation logic in `over_the_air/`.
- `docker/` contains image definitions and Compose generators. Regression tests live in `tests/`.

## Build and Local Development

Run these commands from the repository root. Install Python 3.11, uv, and tmux for local simulations.

- `uv sync` installs the project and its locked dependencies.
- `uv build` creates the Python distribution packages.
- `PYTHONPATH=src uv run python src/dataset/generate_MNIST.py noniid - dir --num-clients 2` prepares two non-IID MNIST partitions.
- `(cd src/system && bash run.sh --dataset Cifar10 --clients 2 --rounds 5)` prepares CIFAR-10 and launches the server and two clients in tmux for five rounds.

The launcher passes the client count positionally. CIFAR-10 accepts this argument. For MNIST, use the standalone generator above and the manual launch instructions in `README.md`. Keep downloaded datasets, checkpoints, and generated results out of commits.

## Coding Style and Naming

Use four spaces per indentation level and a 99-character line limit. Use `snake_case` for functions and variables and `PascalCase` for classes. Run `uvx ruff check src tests` to check imports, Python 3.11 compatibility, and other rules configured in `pyproject.toml`.

## Testing

Run `PYTHONPATH=src uv run python -m unittest discover -s tests -v` from the root. The V2V delta tests run without Docker or a GPU. Follow `tests/test_v2v_delta.py` with `unittest.TestCase` classes and descriptive `test_*` methods in `test_*.py` files. Cover successful exchanges and failure cases when changing message handling. No coverage threshold is configured.

## Commits and Pull Requests

- Edit `README.md` only when the user explicitly requests it.
- Exclude experiment personalization from commits, including run IDs, encounter counts, epoch limits, and build toggles. Stage changes to supported arguments or behavior separately.

Follow the common `type(scope): summary` pattern, as in `fix(server): reuse evaluation loaders`. Use a focused scope such as `dataset` or `v2v`.

In pull requests, describe the behavior change, link related issues, and list verification commands and results. For performance claims, include the dataset, client count, rounds or encounters, and baseline measurements.
