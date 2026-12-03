# FL_ServerPuma: Adaptive Federated Learning Simulator

## 📋 Overview

**FL_ServerPuma** is a research-focused Federated Learning simulator designed to evaluate the performance of distributed training under constrained network and hardware conditions. 

The system features:
* **Adaptive Structural Pruning:** The server dynamically calculates and applies pruning masks (OPALA/NISP/SNIP) based on network latency bottlenecks and computational complexity (FLOPs).
* **Foundation & Multimodal Models + PEFT:** Supports `CLIP`, `SLM` (`Qwen3-VL-2B`), `LFM` (`LFM3-VL-2B`), and `d1` (`LiquidAI/d1-2B`) with `LoRA`, `SoRA` (server-side rank pruning), `QLoRA` (4-bit NF4 + DoubleQuant), `PaCA` (dynamic active layers), and **PLD** (*Progressive Layer Dropping*).
* **PUMA-GT Plus & LHDQ Compression:** Computes per-client capacity $\gamma^c$ each round (latency, Non-IID difficulty, plateau detection, timeout rescue & layer quorum) to adapt PaCA/Rank and supports low-bitrate differential compression via `--delta-coding` (LHDQ).
* **FedALA Support:** Integrates Adaptive Local Aggregation (`ALA` / `ALA_LoRA`) to handle Non-IID data distribution efficiently.
* **V2V & V2I Over-the-Air FL + Network Simulation:** Uses SUMO mobility with Over-the-Air analog aggregation (`V2V-OTA` / `V2I-OTA`) or `docker-tc` to simulate bandwidth limits and packet loss.
* **Modern Reproducible Infrastructure:** Powered by `uv` and Multi-stage Docker builds, ensuring hermetic, fast, and deterministic executions across any hardware without dependency conflicts.
* **Multi-Execution Environments:** Run the simulation via Docker Compose, automated Tmux sessions, or isolated manual terminals.

---

## ⚙️ Prerequisites

Depending on your chosen execution method, ensure the following tools are installed:

### For Local Execution (Bash/Tmux or Manual)
1. **uv:** The modern, lightning-fast Python package and project manager (replaces Conda/pip).
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
2. **Tmux:** For the automated bash script.
   ```bash
   sudo apt update && sudo apt install tmux
   ```

### For Docker Execution
1. **Docker & Docker Compose V2:** Ensure you are using the modern `docker compose` plugin (without the hyphen).
2. **Docker Traffic Control (docker-tc):** Required to simulate network delays and bandwidth limits. Run this daemon once on your host machine:
   ```bash
   docker run -d --name docker-tc --network host --cap-add NET_ADMIN --restart always --volume /var/run/docker.sock:/var/run/docker.sock lukaszlach/docker-tc
   ```

---

## 🛠️ Step 0: Environment Setup & Dataset Generation

Regardless of the execution method, the environment must be synced and the partitioned dataset generated first. You **do not** need to manually activate environments; `uv` handles isolation automatically.
Install [CUDA](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html).


1. **Sync the hermetic environment (installs Python and all dependencies from `uv.lock`):**
   ```bash
   uv sync
   ```
   **OR use anaconda with:**
   Install [conda latest](https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh) and activate conda.

   For additional configurations, refer to the `prepare.sh` script.

   ```bash
   conda env create -f env_cuda_latest.yaml  # Downgrade torch via pip if needed to match the CUDA version
   ```

2. **Generate the Non-IID Dataset:**
   ```bash
   # Example with MNIST (lightest, recommended for initial testing)
   uv run python src/dataset/generate_MNIST.py noniid - dir

   # Example with Cifar100
   uv run python src/dataset/generate_Cifar100.py noniid - dir

   # Example with Flowers102
   uv run python src/dataset/generate_Flowers102.py noniid - dir
   ```

> **⚠️ Important:** The number of data partitions is defined by the `num_clients` variable **inside each dataset generator script** (e.g., `generate_MNIST.py`). Make sure this value matches or exceeds the `--clients` count you plan to use in Docker Compose. Otherwise, some clients will have no data and the experiment will fail.

---

## 🚀 Method 1: Docker Execution

This method containerizes the server and clients using highly optimized Multi-stage builds, automatically applying network constraints and mounting local volumes to save results persistently.

**1. Generate the Docker Compose file dynamically:**
Use `generate_compose.py` to set up your experiment parameters.
```bash
cd docker/
uv run python generate_compose.py --clients 5 --dataset Cifar100 --rounds 5 --prune 1 --ala 0
```
*Parameters:*
* `--clients`: Number of clients to simulate.
* `--dataset`: `Cifar100`, `Cifar10`, `MNIST`, `FashionMNIST` or `OxfordPets`.
* `--rounds`: Number of training rounds.
* `--prune`: `1` to enable Adaptive Pruning, `0` to disable.
* `--ala`: `0` to enable FedALA, `1` to use standard FedAvg. **⚠️ Note: the semantics are inverted — `0` means ON.**
* `--model`: `cnn` or `clip`.
* `--strategy`: `lora`, `sora_with_schedule`, or `sora_no_schedule`.

**2. Build and run the simulation:**
```bash
# Build the images and start the containers in the background
docker compose --project-directory .. -f docker-compose.generated.yml up --build -d
```
*(Always use `--build` so the containers capture any recent changes in your local Python scripts).*

**3. Monitor the live logs:**
```bash
# Follow the live logs to monitor the training process
docker compose --project-directory .. -f docker-compose.generated.yml logs -f
```

**4. End of simulation & Cleanup (CRITICAL):**
When the simulation finishes ("Training completed"), the containers will stay running idly. You must tear them down before starting a new experiment:
```bash
docker compose --project-directory .. -f docker-compose.generated.yml down
```
> **⚠️ Important:** DO NOT use the `-v` flag when running `down` (unless you want to do a deep clean). The setup uses a shared `hf-cache` volume to cache HuggingFace models (like the 600MB CLIP model). Using `-v` will delete this cache, forcing the containers to download the heavy model all over again on the next run.

### 🔄 Standard Workflow to Change Parameters
To run a new experiment with different parameters, simply repeat the cycle:
1. Run `generate_compose.py` with the new flags.
2. Run `docker compose ... up --build -d`.
3. Run `docker compose ... logs -f`.
4. Run `docker compose ... down` when finished.

---

## 🚀 Method 2: Tmux Automation Script (Local)

This script automates the setup on the host machine using `tmux` to manage multiple processes, assigning a separate Tmux window (tab) for the Server and each Client. The script safely encapsulates all runs using `uv run`.

```bash
cd src/system/
chmod +x run.sh    # first time only

# View all available arguments
./run.sh --help

# Run with default values (2 clients, MNIST, 5 rounds)
./run.sh

# Example with CLIP + LoRA
./run.sh --model clip --strategy lora --dataset OxfordPets --clients 5 --rounds 50 --num-classes 37

# Example with SoRA + adaptive PaCA
./run.sh --model clip --strategy sora_with_schedule --adaptive-paca --sora-prune --rounds 50

# Example with CLIP + LoRA across multiple rounds and simulations (Flowers102)
./run.sh --simulations 10 --clients 25 --strategy lora --model clip --rounds 150 --dataset Flowers102 --auto-next --skip-train-eval --num-classes 102 -did 0

# Example with DecisionD1 (d1-2B) + QLoRA + SoRA + PUMA-GT Plus + LHDQ + Timeout
./run.sh --model d1 --dataset Banking77 --clients 16 --rounds 20 --strategy sora_with_schedule --qlora --adaptive-paca --sora-prune --delta-coding --timeout 365.9
```

### 📖 `run.sh` Arguments

**Network:**

| Flag | Description | Default |
|------|-------------|---------|
| `-h`, `--host` | Server host | `localhost` |
| `-p`, `--port` | Server port | `9500` |

**Session / Execution:**

| Flag | Description | Default |
|------|-------------|---------|
| `-s`, `--session` | Tmux session name | `fl_puma` |
| `--simulations` | Number of sequential simulations | `1` |
| `--start-run` | Index of the first simulation run | `1` |
| `--exp-name` | Custom experiment name | auto-generated |
| `--auto-next` | Do not pause between simulations | disabled |

**Training:**

| Flag | Description | Default |
|------|-------------|---------|
| `-c`, `--clients` | Number of clients | `2` |
| `-r`, `--rounds` | Number of rounds | `5` |
| `--timeout` | Fixed per-round collection deadline (seconds) | disabled |
| `-d`, `--dataset` | Dataset (`MNIST`, `Cifar10`, `Cifar100`, `Banking77`, `CFColor`, `ChessBench`, `OxfordPets`, `Flowers102`, etc. — any dataset with `generate_<Name>.py`) | `MNIST` |
| `--dataset-clients` | Partition count used when generating/checking dataset | `--clients` |
| `--skip-dataset` | Skip dataset generation/validation check | disabled |
| `--batch-size` | Batch size | `32` |
| `--max-clients` | Maximum allowed clients | `22` |
| `--ala` | 0=FedALA, 1=FedAvg | `1` |

**Model:**

| Flag | Description | Default |
|------|-------------|---------|
| `-m`, `--model` | Model type (`cnn`, `clip`, `slm`, `lfm`, or `d1`) | `cnn` |
| `--strategy` | Strategy (`lora`, `sora_with_schedule`, etc.) | `lora` |
| `--rank` | LoRA/SoRA rank | `8` |
| `--config` | Path to YAML config file (required for CLIP) | `lora_clip/train_config.yml` |

**Device:**

| Flag | Description | Default |
|------|-------------|---------|
| `--device` | Device (`cuda`, `cpu`, `mps`) | auto-detected |
| `-did`, `--device-id` | GPU ID | `0` |
| `--cpu` | Force CPU usage | disabled |

**Pruning:**

| Flag | Description | Default |
|------|-------------|---------|
| `--prune` | Enable pruning (`0` or `1`) | `1` |
| `--prune-freq` | Pruning frequency | `1` |
| `--sora-prune` | Enable SoRA pruning | disabled |

**PaCA:**

| Flag | Description | Default |
|------|-------------|---------|
| `--paca` | Fixed PaCA value | `12` |
| `--adaptive-paca` | Adaptive PaCA on server | disabled |
| `--random-paca` | Random PaCA per client | disabled |
| `--paca-min` | Minimum PaCA (random mode) | `1` |
| `--paca-max` | Maximum PaCA (random mode) | `12` |
| `--paca-list` | List of PaCA per client (e.g. `"4,8,12"`) | — |

**Adaptive Rank:**

| Flag | Description | Default |
|------|-------------|---------|
| `--adaptive-rank` | Enable adaptive rank on server | disabled |
| `--adaptive-rank-min` | Minimum rank in adaptive mode | `2` |
| `--adaptive-rank-max` | Maximum rank in adaptive mode | `8` |

**Architecture and Classification:**

| Flag | Description | Default |
|------|-------------|---------|
| `--in-features` | Input channels (CNN) | `3` |
| `--dim` | Intermediate dimension (CNN) | `1600` |
| `--num-classes` | Number of dataset classes (e.g. `10` for MNIST/Cifar10, `37` for OxfordPets, `102` for Flowers102) | `10` |
| `-t`, `--test-client-idx` | Test client index | `0` |

**Model Persistence:**

| Flag | Description | Default |
|------|-------------|---------|
| `--save [path]` | Save model (optional custom path) | disabled |
| `--load [path]` | Load model (optional custom path) | disabled |

**Evaluation Optimization:**

| Flag | Description | Default |
|------|-------------|---------|
| `--skip-train-eval` | Skip evaluation on the training set post-training (speeds up round completion) | disabled |
| `--skip-post-eval` | Skip all local post-training evaluations (retains only Global Model Test Acc) | disabled |

**Compression:**

| Flag | Description | Default |
|------|-------------|---------|
| `--delta-coding` | Enable LHDQ (Low Huffman-coded Delta Quantization) instead of int8 | disabled |

**Progressive Layer Dropping (PLD):**

| Flag | Description | Default |
|------|-------------|---------|
| `--pld` | Enable Progressive Layer Dropping orthogonal to PaCA | disabled |
| `--pld-theta` | Retention threshold $\bar{\theta} \in (0, 1]$ | `0.5` |
| `--pld-mode` | Drop granularity (`round` or `batch`) | `round` |
| `--pld-direction` | Depth direction (`top_drop`, `bottom_drop`, `uniform`) | `top_drop` |
| `--pld-decay` | Temporal decay constant ($\gamma_{\text{pld}} = \text{decay} / \text{rounds}$) | `5.0` |

**QLoRA:**

| Flag | Description | Default |
|------|-------------|---------|
| `--qlora` | 4-bit NF4 + DoubleQuant backbone with 16-bit LoRA/SoRA adapters (`slm`, `lfm`, or `d1`) | disabled |

### 🖥️ Quick Tmux Guide

The script runs the session in the background (detached). Each process (server + clients) is assigned its own **window** (tab) inside the tmux session.

**Attach and detach:**
```bash
# Attach to the session (default name: fl_puma)
tmux attach -t fl_puma

# Detach without terminating processes (from inside tmux)
# Press: Ctrl+b, then d
```

**Window navigation (tabs):**

| Shortcut | Action |
|----------|--------|
| `Ctrl+b n` | Next window |
| `Ctrl+b p` | Previous window |
| `Ctrl+b w` | List windows (select with arrow keys + Enter) |
| `Ctrl+b 0..9` | Jump directly to window by number |

**Scroll and search in logs:**

| Shortcut | Action |
|----------|--------|
| `Ctrl+b [` | Enter scroll mode (use arrow keys / PgUp / PgDn) |
| `q` | Exit scroll mode |
| `Ctrl+b [` → `/` | Search text in log (inside scroll mode) |

**Session management (from outside tmux):**
```bash
# List active sessions
tmux ls

# Terminate a specific session
tmux kill-session -t fl_puma

# Terminate all tmux sessions
tmux kill-server
```

> **Tip:** If training hangs and you want to force shutdown, run `tmux kill-session -t fl_puma` from another terminal. This terminates the server and all clients at once.

---

## 🚀 Method 3: V2V-OTA Simulation

Using [SUMO](https://eclipse.dev/sumo/) for vehicle mobility and Docker clients, this method numerically simulates **V2V Over-the-Air (OTA) aggregation** with path loss, fading, beamforming and thermal noise. Vehicles train locally and exchange model weights over TCP within communication range, following D-PSGD without a central server.

### Prerequisites

In addition to the base prerequisites (Docker, docker-tc), you need **SUMO** installed:

```bash
sudo apt install sumo sumo-tools
```

Verify the installation:
```bash
sumo --version
```

### Step 1: Generate the Non-IID Dataset

```bash
uv run python src/dataset/generate_MNIST.py noniid - dir
```

### Step 2: Run the V2V Simulation

Navigate to the `v2v_fl` directory and execute the orchestrator:

```bash
cd src/v2v_fl/

# First run or after code changes
sg docker -c "uv run python3 v2v_docker_orchestrator.py \
    --sumo-cfg maps/marambaia.sumocfg \
    --build --gui"

# Default run (headless, 5 vehicles, MNIST, max 4 encounters)
sg docker -c "uv run python3 v2v_docker_orchestrator.py \
    --sumo-cfg maps/marambaia.sumocfg"

# With SUMO GUI + custom parameters
sg docker -c "uv run python3 v2v_docker_orchestrator.py \
    --sumo-cfg maps/marambaia.sumocfg \
    --gui \
    --total-clients 5 \
    --encounters 4 \
    --radius 300 \
    --dataset MNIST \
    --warmup 60 \
    --cooldown 30"
```

> **Note:** `sg docker -c "..."` runs the command with Docker group permissions. Alternatively, run `sudo chmod 666 /var/run/docker.sock` once to avoid wrapping every command.

### 📖 Orchestrator Arguments

**SUMO & Simulation:**

| Flag | Description | Default |
|------|-------------|---------|
| `--sumo-cfg` | Path to the `.sumocfg` file (**required**) | — |
| `--gui` | Open SUMO graphical interface | headless |
| `--step-length` | Duration of each SUMO step in seconds | `1.0` |

**V2V Communication:**

| Flag | Description | Default |
|------|-------------|---------|
| `--radius` | V2V communication radius in meters | `300` |
| `--min-clients` | Minimum vehicles to form a cluster | `2` |
| `--min-contact-time` | Minimum ETC (seconds) to trigger encounter | `6.0` |

**Simulation Control:**

| Flag | Description | Default |
|------|-------------|---------|
| `--total-clients` | Total vehicle containers to create | `5` |
| `--encounters` | Maximum viable encounters before stopping | `4` |
| `--warmup` | Startup wait in seconds before the first training round | `60` |
| `--cooldown` | SUMO seconds between consecutive encounters | `15` |

**Training:**

| Flag | Description | Default |
|------|-------------|---------|
| `--dataset` | Dataset: `MNIST`, `Cifar10`, `Cifar100` | `MNIST` |
| `--prune` | Adaptive pruning: `0`=yes, `1`=no | `1` |
| `--ala` | FedALA: `0`=yes, `1`=no (FedAvg) | `1` |
| `--build` | Force Docker image rebuild | disabled |

### Step 3: Monitor the Simulation

The orchestrator prints real-time logs showing encounter formation, ETC values, and training synchronization:

```
10:27:42 [INFO] Encontro 1/4! Veiculos ['veh_0', 'veh_3'] (Clientes [0, 3]) | ETC=120.0s | (Vezes: 1)
10:27:57 [INFO] SUMO RETOMADO.
10:27:57 [INFO] --- Iniciando Treino (Rodada 1) ---
10:27:57 [INFO] Aguardando todos os 5 clientes completarem a época da rodada 1...
10:28:20 [INFO] Todos os clientes completaram a época!
```

To inspect individual container logs during execution:
```bash
sg docker -c "docker logs -f fl-client-v2v-0"
```

## 🚀 Method 4: V2I-OTA Simulation

V2I uses fixed Road Side Units (RSUs) as OTA receivers. Vehicles train locally;
the host simulates path loss, Rayleigh fading, reception beamforming, and thermal
noise using the same OTA pipeline as V2V. Every vehicle in an encounter transmits
with equal aggregation weight. The RSU contributes no model of its own and keeps
no model between encounters. Knowledge remains in the vehicles.

Prepare the environment and generate enough dataset partitions for the clients:

```bash
uv sync
PYTHONPATH=src uv run python src/dataset/generate_MNIST.py noniid - dir --num-clients 5
```

The Marambaia scenario uses `marambaia.sumocfg`, `marambaia.net.xml`,
`marambaia.rou.xml`, and `rsu_config_marambaia.json` in `src/v2v_fl/maps/`.
To generate RSUs at randomly selected junctions instead:

```bash
uv run python src/v2v_fl/maps/randomAntenna.py \
    --net-file src/v2v_fl/maps/marambaia.net.xml \
    --n-antennas 5 --n-antennas-per-antenna 16 \
    --radius 1000 --near-junctions --seed 42 \
    --output src/v2v_fl/maps/rsu_config_marambaia.json
```

Run from the repository root, with Docker and SUMO available:

```bash
PYTHONPATH=src uv run python -m v2v_fl.v2i_docker_orchestrator \
    --sumo-cfg src/v2v_fl/maps/marambaia.sumocfg \
    --rsu-config src/v2v_fl/maps/rsu_config_marambaia.json \
    --total-clients 5 --encounters 6 --dataset MNIST --model cnn \
    --ala 1 --prune 1 --build
```

Add `--gui` to view traffic. The generated Compose currently reserves NVIDIA
GPUs, so Docker requires NVIDIA Container Toolkit and a compatible GPU.

- `--min-contact-time`: minimum estimated remaining coverage time (default: 4 s).
- `--warmup`: wall-clock startup delay (default: 60 s).
- `--cooldown`: simulation-time delay per RSU (default: 15 s).
- `--ota-epsilon`: channel estimation error in `[0, 1)` (default: 0.1).
- `--ota-bandwidth-hz`: bandwidth for thermal noise (default: 100000 Hz).
- `n_antennas` in the RSU JSON sets the receiver's antenna count (default: 16).

SUMO pauses during weight exchange and training. Shared files transport tensors;
OTA degradation is simulated numerically on the host, rather than by `docker-tc`.
Only vehicles associated with the first `--total-clients` containers participate.
`--encounters` counts encounters across all RSUs; the same unchanged group is
suppressed until it changes or leaves coverage.

Client metrics are saved in `src/results/default_exp_v2i/`, and events in
`src/results/v2i_events.jsonl`. Encounter weights are discarded after exchange;
no `rsu_global_*.pt` checkpoints are created. V2I and V2V share the Compose and
encounter directory, so run these modes separately. Repeated V2I runs overwrite
the default metrics and event log.

## 🚀 Method 5: Manual Execution

To isolate logs and debug specific client-server interactions, open multiple terminal windows manually. There is no need to activate virtual environments.

**Terminal 1 (Server):**
```bash
cd src/system/
uv run server.py --dataset Cifar100 --clients-per-round 3 --rounds 5 --prune 1
```

**Terminal 2 (Client 0):**
```bash
cd src/system/
uv run client.py --client-idx 0 --dataset Cifar100 --rounds 5 --ala 0
```

**Terminal 3 (Client 1):**
```bash
cd src/system/
uv run client.py --client-idx 1 --dataset Cifar100 --rounds 5 --ala 0
```
*(Repeat for as many clients as specified in `--clients-per-round`)*

---

## 📊 Results & Outputs

After the simulation completes, performance metrics (Accuracy, Loss, Model Size variations) and logs are generated.

- **Logs & Results**: Saved in the `src/results/<experiment_name>/` directory.
- **Model Weights**: Saved in the `src/system/saved_weights/` directory (if saving is enabled).
- **Aggregated Data**: May also be exported to `src/system/dados_compartilhados/`.

---

## 🧪 Verification & Unit Tests

Run static checks and dedicated PEFT/VLM unit tests from the repository root:

```bash
# Static lint and formatting checks
uvx ruff check src/
uvx ruff format --check src/

# PaCA, PLD, LHDQ, FedALA, and PUMA timeout-rescue unit tests
PYTHONPATH=src:src/system uv run --no-sync python src/system/peft_common/test_paca_pld.py

# DecisionD1 (d1-2B) tokenization, payload isolation, PaCA, and benchmark loader tests
PYTHONPATH=src:src/system uv run --no-sync python src/system/lora_d1/test_d1_pipeline.py
```

---

## ❓ Troubleshooting

| Problem | Cause | Solution |
|---------|-------|----------|
| `CUDA not available` inside containers | NVIDIA Container Toolkit not installed | Install `nvidia-container-toolkit`, or remove the `deploy.resources` GPU block from `generate_compose.py` to run on CPU |
| Clients exit immediately with data errors | Dataset not generated, or fewer partitions than clients | Ensure `num_clients` in the generator script ≥ `--clients` in compose, then regenerate the dataset |
| `docker-tc` rules not applying | Daemon not running | Check with `docker ps | grep docker-tc`; restart if needed |
| First Docker build is very slow | Downloading all Python dependencies | Subsequent builds are cached; only rebuilds if `pyproject.toml` or `uv.lock` change |
| Port conflict on `9000` | Another service using the port | Change `--port` in server args or stop the conflicting service |
| Build context is huge (several GB) | `.dockerignore` not filtering `.venv`/data | Ensure `.dockerignore` excludes `.venv/`, `src/dataset/*/data/`, and other large directories |