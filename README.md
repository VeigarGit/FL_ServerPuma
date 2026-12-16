# FL_ServerPuma: Adaptive Federated Learning Simulator

## Source organization

The Python implementations live in `src/fl_serverpuma`, grouped into algorithms,
models, execution, communication, data, experiment analysis and simulation.
Execute Python entrypoints with `uv run python -m fl_serverpuma.<module>`.
Legacy Python forwarding files have been removed. Working directories,
configuration files, datasets and result locations are preserved. See [AGENTS.md](AGENTS.md) for development rules, architecture, file responsibilities and scope.
The [Dependency outline](docs/sumario-dependencias.md) shows internal imports as numbered chapters with nested dependencies and references to functions and methods.

## 📋 Overview

**FL_ServerPuma** is a research-focused Federated Learning simulator designed to evaluate the performance of distributed training under constrained network and hardware conditions. 

The system features:
* **Adaptive Structural Pruning:** The server dynamically calculates and applies pruning masks based on network latency bottlenecks and computational complexity (FLOPs).
* **FedALA Support:** Integrates Adaptive Local Aggregation to handle Non-IID data distribution efficiently.
* **Network Simulation:** Uses `docker-tc` to accurately simulate real-world conditions like bandwidth limits (e.g., 1Mbit/s) and packet loss (e.g., 10%).
* **Modern Reproducible Infrastructure:** Powered by `uv` and Multi-stage Docker builds, ensuring hermetic, extremely fast, and deterministic executions across any hardware without dependency conflicts.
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

1. **Sync the hermetic environment (installs Python and all dependencies from `uv.lock`):**
   ```bash
   uv sync
   ```

2. **Generate the Non-IID Dataset:**
   ```bash
   # Example with MNIST (lightest, recommended for initial testing)
   uv run python -m fl_serverpuma.data.generators.generate_MNIST noniid - dir

   # Example with Cifar100
   uv run python -m fl_serverpuma.data.generators.generate_Cifar100 noniid - dir

   # Example with Flowers102
   uv run python -m fl_serverpuma.data.generators.generate_Flowers102 noniid - dir
   ```

> **⚠️ Important:** The number of data partitions is defined by the `num_clients` variable **inside each dataset generator script** (e.g., `generate_MNIST.py`). Make sure this value matches or exceeds the `--clients` count you plan to use in Docker Compose. Otherwise, some clients will have no data and the experiment will fail.

---

## 🚀 Method 1: Docker Execution

This method containerizes the server and clients using highly optimized Multi-stage builds, automatically applying network constraints and mounting local volumes to save results persistently.

**1. Generate the Docker Compose file dynamically:**
Use `fl_serverpuma.simulation.docker.compose` to set up your experiment parameters.
```bash
cd docker/
uv run python -m fl_serverpuma.simulation.docker.compose --clients 5 --dataset Cifar100 --rounds 5 --prune 1 --ala 0
```
*Parameters:*
* `--clients`: Number of clients to simulate.
* `--dataset`: `Cifar100`, `Cifar10`, `MNIST`, `FashionMNIST` or `OxfordPets`.
* `--rounds`: Number of training rounds.
* `--prune`: `1` to enable Adaptive Pruning, `0` to disable.
* `--ala`: `0` to enable FedALA, `1` to use standard FedAvg. **⚠️ Note: the semantics are inverted — `0` means ON.**
* `--model`: `cnn`, `clip`, `slm`, `vgg`, `vgg11`, `vgg13`, `vgg16` or `vgg19`.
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
1. Run `fl_serverpuma.simulation.docker.compose` with the new flags.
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
| `-d`, `--dataset` | Dataset (`MNIST`, `Cifar10`, `Cifar100`, `OxfordPets`, `Flowers102`, etc. — any dataset with `generate_<Name>.py`) | `MNIST` |
| `--batch-size` | Batch size | `32` |
| `--max-clients` | Maximum allowed clients | `25` |
| `--ala` | 0=FedALA, 1=FedAvg | `1` |

**Model:**

| Flag | Description | Default |
|------|-------------|---------|
| `-m`, `--model` | Model type (`cnn`, `clip`, `slm`, `vgg`, `vgg11`, `vgg13`, `vgg16` or `vgg19`) | `cnn` |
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

## 🚀 Method 3: V2V-Docker Execution

This method simulates **Vehicular Federated Learning (V2V)** using [SUMO](https://eclipse.dev/sumo/) for urban vehicle mobility and Docker containers as decentralized FL clients. Vehicles train locally and exchange model weights via **D-PSGD (Decentralized Parallel SGD)** when they come within communication range; no central server is required.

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
uv run python -m fl_serverpuma.data.generators.generate_MNIST noniid - dir
```

### Step 2: Run the V2X Simulation

Navigate to the `sumo_adapter` directory and execute the orchestrator:

```bash
cd src/sumo_adapter/

# First run or after code changes
sg docker -c "uv run python3 -m fl_serverpuma.simulation.sumo.orchestrator \
    --sumo-cfg maps/grid.sumocfg \
    --build --gui"

# Default run (headless, 5 vehicles, MNIST, max 4 encounters)
sg docker -c "uv run python3 -m fl_serverpuma.simulation.sumo.orchestrator \
    --sumo-cfg maps/grid.sumocfg"

# With SUMO GUI + custom parameters
sg docker -c "uv run python3 -m fl_serverpuma.simulation.sumo.orchestrator \
    --sumo-cfg maps/grid.sumocfg \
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
| `--warmup` | Seconds to wait before signaling encounters (containers boot + first epoch) | `60` |
| `--cooldown` | Seconds between consecutive encounters (prevents encounter spam) | `30` |

**Training:**

| Flag | Description | Default |
|------|-------------|---------|
| `--dataset` | Dataset: `MNIST`, `Cifar10`, `Cifar100` | `MNIST` |
| `--prune` | Adaptive pruning: `0`=yes, `1`=no | `1` |
| `--ala` | FedALA: `0`=yes, `1`=no (FedAvg) | `1` |
| `--build` | Force Docker image rebuild | disabled |

### Step 3: Monitor the Simulation

The orchestrator prints real-time logs showing encounter formation, ETC values, and P2P exchange progress:

```
10:27:42 [INFO] Encontro 1/4! Veiculos ['veh_0', 'veh_3'] (Clientes [0, 1]) | ETC=120.0s
10:27:42 [INFO] SUMO PAUSADO. Aguardando 2 clientes completarem troca P2P do encontro 1...
10:27:57 [INFO]   ... 1/2 .pt recebidos (15s)
10:28:20 [INFO] Todos os 2 .pt recebidos em 38s! Aguardando 5s para agregacao...
10:28:25 [INFO] SUMO RETOMADO.
```

To inspect individual container logs during execution:
```bash
sg docker -c "docker compose -f docker-compose.v2x.yml logs -f fl-client-v2v-0"
```

## 🚀 Method 4: Manual Execution

To isolate logs and debug specific client-server interactions, open multiple terminal windows manually. There is no need to activate virtual environments.

**Terminal 1 (Server):**
```bash
cd src/system/
uv run python -m fl_serverpuma.execution.server --dataset Cifar100 --clients-per-round 3 --rounds 5 --prune 1
```

**Terminal 2 (Client 0):**
```bash
cd src/system/
uv run python -m fl_serverpuma.execution.client --client-idx 0 --dataset Cifar100 --rounds 5 --ala 0
```

**Terminal 3 (Client 1):**
```bash
cd src/system/
uv run python -m fl_serverpuma.execution.client --client-idx 1 --dataset Cifar100 --rounds 5 --ala 0
```
*(Repeat for as many clients as specified in `--clients-per-round`)*

---

## 📊 Results & Outputs

After the simulation completes, performance metrics (Accuracy, Loss, Model Size variations) and logs are generated.

- **Logs & Results**: Saved in the `src/results/<experiment_name>/` directory.
- **Model Weights**: Saved in the `src/system/saved_weights/` directory (if saving is enabled).
- **Aggregated Data**: May also be exported to `src/system/dados_compartilhados/`.

---

## ❓ Troubleshooting

| Problem | Cause | Solution |
|---------|-------|----------|
| `CUDA not available` inside containers | NVIDIA Container Toolkit not installed | Install `nvidia-container-toolkit`, or remove the `deploy.resources` GPU block from `fl_serverpuma.simulation.docker.compose` to run on CPU |
| Clients exit immediately with data errors | Dataset not generated, or fewer partitions than clients | Ensure `num_clients` in the generator script ≥ `--clients` in compose, then regenerate the dataset |
| `docker-tc` rules not applying | Daemon not running | Check with `docker ps | grep docker-tc`; restart if needed |
| First Docker build is very slow | Downloading all Python dependencies | Subsequent builds are cached; only rebuilds if `pyproject.toml` or `uv.lock` change |
| Port conflict on `9000` | Another service using the port | Change `--port` in server args or stop the conflicting service |
| Build context is huge (several GB) | `.dockerignore` not filtering `.venv`/data | Ensure `.dockerignore` excludes `.venv/`, `src/dataset/*/data/`, and other large directories |

### VGG

`--model vgg` selects VGG11; `vgg11`, `vgg13`, `vgg16` and `vgg19` select an
explicit depth. Use the same model and dataset on server and clients. Based on the
[commented VGG block in PFLlib](https://github.com/TsingZ0/PFLlib/blob/master/system/flcore/trainmodel/models.py),
with BatchNorm and a 512→512→512→classes classifier, initialized from scratch.
Unlike that reference, this implementation returns logits for CrossEntropyLoss,
uses adaptive final pooling, and pads MNIST from 28×28 to 32×32 on the right/bottom.
Channels/classes are selected from the dataset: MNIST (1/10), Cifar10 (3/10),
Cifar100 (3/100). The CNN-specific `--dim`, `--in-features` and `--num-classes`
settings do not override these VGG dimensions.

From `src/system`, in separate terminals, use this short integration check with
existing MNIST partitions. Stop the old client with Ctrl+C first.

```bash
# Terminal 1: server
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 ../../.venv/bin/python -m fl_serverpuma.execution.server \
  --model vgg11 --dataset MNIST --device cpu --host 127.0.0.1 --port 9011 \
  --prune 0 --clients-per-round 1 --rounds 2 --batch-size 16 \
  --max-samples 64 --round-timeout 600 --exp-name teste_vgg11_curto \
  --timestamp "$(date +%Y%m%d_%H%M%S)"

# Terminal 2: client
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 ../../.venv/bin/python -m fl_serverpuma.execution.client \
  --model vgg11 --dataset MNIST --device cpu --host 127.0.0.1 --port 9011 \
  --prune 0 --ala 1 --client-idx 0 --rounds 2 --batch-size 16 \
  --max-samples 64 --exp-name teste_vgg11_curto \
  --timestamp "$(date +%Y%m%d_%H%M%S)"
```

Expect 4 train/test batches, progress messages (`Avaliação: 4/4 batches`,
`Treino local: 4/4 batches`), `Aggregating 1 updates` in both rounds, and normal
termination of both processes. Results go to `src/results/teste_vgg11_curto/`.
`--max-samples` uses the first N samples of each partition in memory; it never
rewrites the NPZ files. HDF5 outputs record the limit in the `max_samples` attribute. This is an integration check, not a representative accuracy
experiment. Omit the flag (default 0) to use the complete partitions.

VGG starts with a 1800-second server round timeout by default. `--round-timeout`
overrides that initial value and establishes a floor for subsequent adaptive
values. If a worker is still active at the deadline, or a round receives no
updates, the server closes the connections and aborts with an error instead of
starting another round on the same socket or reporting success. An aborted run
does not export a final checkpoint/results. A client doing computation detects
disconnection at its next communication, not immediately.

Evaluation and CNN/VGG training report their start, progress approximately every
10 seconds (at batch boundaries), and their final batch. VGG pre-training
evaluation now loads both the received global parameters and BatchNorm buffers
without replacing the local model used for personalization.

For `run.sh`, pass `--model vgg --prune 0 --ala 1` explicitly; it also forwards
`--max-samples` and `--round-timeout`. The Compose and
SUMO model selectors also accept all VGG names. VGG supports the dedicated
centralized pruning described below. LoRA/SoRA/PaCA do not
apply to VGG. `--ala 1` selects FedAvg; `--ala 0` uses the existing ALA implementation.
VGG loads all global buffers before FedAvg training; with ALA, parameters are
personalized and BatchNorm buffers are copied from the global state. Floating
BatchNorm statistics use weighted aggregation; integer batch counters use the
weighted mean truncated to their original dtype (as in the existing P2P flow).
LHDQ transmits integer buffers exactly.

### Structural pruning for VGG

For centralized VGG, use `--prune 1 --pm OPALA` on the server and `--prune 1`
on clients. Use the short test above with these flags and **3 rounds** to exercise
both the first compact model and a subsequent update. Use a separate experiment
name such as `teste_vgg11_poda` in both terminals. The first round uses the full
model; pruning starts in round 2. No additional dependency is required.

The existing adaptive policy determines the per-client rate. The dedicated VGG
implementation keeps the largest L2-norm output filters/hidden neurons (ties use
original order), slices the input axes of following layers, and carries BatchNorm
parameters/statistics with their channels. It retains at least one channel/neuron
per pruned layer and never removes output classes. The rate is a fraction of
channels/neurons per layer, not a promised percentage of total bytes or FLOPs.

Indices and rate are fixed per client after round 2. Later rounds extract the
same subnetwork from the updated global weights. The server retains the full
architecture and aggregates by original coordinates; weights not covered by any
client remain unchanged. The client model is compacted in place, and ALA's mixing
weights are reset once for the new dimensions. Global checkpoints saved by the
server remain full-size; this does not export a standalone compact checkpoint.

The log reports `VGG cliente ...: poda ...%, estado ... -> ... MB`. Pruned VGG
adds a metadata dictionary (rate and channel indices) after the pruning flag;
server and clients must run matching versions. Metadata bytes are included in
VGG downlink accounting. The CNN message format is unchanged. Quantization int8
and LHDQ remain available; fixed indices keep delta references consistent.

Only OPALA's existing adaptive rate plus L2 structural selection is integrated
for VGG. SNIP/NISP are rejected for pruned VGG. Decentralized VGG must use
`--prune 0`: heterogeneous compact models cannot use the existing P2P mean.
LoRA/SoRA/PaCA still do not apply to VGG.

Run the focused CPU tests from the project root:

```bash
.venv/bin/python -m unittest discover -s tests -p test_vgg_pruning.py -v
```

Validation on 15/12/2026: four focused CPU tests passed, including all four VGG
depths, rate boundaries and differently shaped/noncontiguous client updates.
Three-round MNIST smoke runs with 64 samples passed with two int8/FedAvg clients
(`[2, 2, 2]` aggregated updates) and one LHDQ/FedALA client (`[1, 1, 1]`).
The observed 20% per-layer pruning reduced tensor storage from 37.23 to 23.88 MiB.
Dataset hashes were unchanged. These checks do not establish convergence,
GPU performance, or Docker/SUMO compatibility for pruning.
