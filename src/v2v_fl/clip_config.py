"""Configuração comum dos experimentos veiculares com CLIP."""

import json
from pathlib import Path

CLIP_MODEL = "openai/clip-vit-base-patch32"


def validate_clip(dataset, strategy, rank, paca, batch_size, ala):
    if dataset != "OxfordPets" or strategy != "lora" or ala != 1:
        raise ValueError("CLIP veicular requer OxfordPets, LoRA e FedAvg (--ala 1).")
    if rank < 1 or not 1 <= paca <= 12 or batch_size < 1:
        raise ValueError("Rank e lote devem ser positivos. PaCA deve estar entre 1 e 12.")


def configure_training(args, root: Path):
    if args.training_timeout <= 0:
        raise ValueError("--training-timeout deve ser positivo.")
    if args.batch_size is None:
        args.batch_size = 16 if args.model == "clip" else 32
    if args.batch_size < 1:
        raise ValueError("--batch-size deve ser positivo.")
    if args.model != "clip":
        if args.dataset == "OxfordPets":
            raise ValueError("No V2X, OxfordPets requer --model clip.")
        return
    validate_clip(args.dataset, args.strategy, args.rank, args.paca, args.batch_size, args.ala)
    args.prune = 0
    folder = args.dataset_dir or Path("src/dataset") / args.dataset
    metadata = json.loads((root / folder / "config.json").read_text())
    args.num_classes = metadata["num_classes"]
    if args.num_classes != 37:
        raise ValueError("OxfordPets requer 37 classes. Confira a partição selecionada.")
    args.backbone = CLIP_MODEL


def prepare_clip_files():
    """Resolve os dois arquivos de uma mesma revisão antes de iniciar os veículos."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    try:
        try:
            config = Path(hf_hub_download(CLIP_MODEL, "config.json", local_files_only=True))
        except LocalEntryNotFoundError:
            config = Path(hf_hub_download(CLIP_MODEL, "config.json"))
        revision = config.parent.name
        for filename in ("model.safetensors", "pytorch_model.bin"):
            local = config.with_name(filename)
            if local.is_file():
                return config, local
        try:
            weights = hf_hub_download(CLIP_MODEL, "model.safetensors", revision=revision)
        except EntryNotFoundError:
            weights = hf_hub_download(CLIP_MODEL, "pytorch_model.bin", revision=revision)
        return config, Path(weights)
    except Exception as exc:
        raise RuntimeError(f"Falha ao preparar o cache de {CLIP_MODEL}: {exc}") from exc


def verify_clip_initialization(run_dir: Path, clients):
    """A primeira barreira de treino precede qualquer troca V2X."""
    from utils.model_utils import write_json_atomic

    records = [
        json.loads((run_dir / "encounters" / f"initial_clip_{client}.json").read_text())
        for client in clients
    ]
    hashes = {record["initial_model_sha256"] for record in records}
    if len(hashes) != 1:
        raise RuntimeError("Clientes CLIP iniciaram com pesos diferentes.")
    path = run_dir / "run.json"
    manifest = json.loads(path.read_text())
    manifest["initial_model_sha256"] = hashes.pop()
    manifest["client_initialization"] = records
    write_json_atomic(manifest, path)
