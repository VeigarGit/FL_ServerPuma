import argparse
import copy
import logging
import math
import os
import pickle
import socket
import struct
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path

# Desativa checagem online redundante do Hugging Face Hub (usa cache local instantaneamente)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

import torch
import torch.nn as nn

#Para o Lora
from lora_clip.clip_setup import (
    build_model,
    build_run_config,
    load_config,
    resolve_run_modes,
)
from lora_clip.sora import get_trainable_state_dict

from utils.fl_math import resize_model_to_pruned

from lora_clip.clip_sora_utils import reduce_sora_state_dict_rank

# Imports SLM
from lora_slm.slm_setup import (
    load_config as load_config_slm, resolve_run_modes as resolve_run_modes_slm, 
    build_run_config as build_run_config_slm, build_model as build_model_slm
)
from lora_slm.sora import get_trainable_state_dict as get_trainable_state_dict_slm
from lora_slm.qlora import enable_qlora_in_config, get_qlora_state_dict, set_qlora_state_dict


# --- HACK PERMITIDO: Inserindo a pasta 'src' no path do Python ---
current_dir = Path(__file__).resolve().parent
parent_dir = current_dir.parent
if str(parent_dir) not in sys.path:
    sys.path.append(str(parent_dir))
# -----------------------------------------------------------------

from model import SimpleModel
from prunning import prune_and_restructure
from size_mode import get_trainable_size_and_params
from synexp import LayerComplexityCalculator
from prunning_nisp import prune_fc1
from prunning_snip import snip_pruning, apply_mask
from round_protocol import (
    CONTROL_TIMEOUT, RoundInbox, RoundSender, is_round_message, round_message,
)
from utils.network_utils import prepare_frame, recv_data, send_data
from utils.fl_math import quantization, dequantization, evaluate_model
from utils.lhdq import lhdq_encode, lhdq_decode, is_lhdq_encoded
from server_puma import PumaEngineMixin
from server_alignment import ServerAlignmentMixin
from server_data import ServerDataMixin, get_state_dict_size_mb

# --- CONFIGURAÇÃO DE OBSERVABILIDADE (LOGGING) ---
logging.basicConfig(
    level=logging.DEBUG,
    format='%(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)
# -------------------------------------------------

class FederatedLearningServer(PumaEngineMixin, ServerAlignmentMixin, ServerDataMixin):
    def __init__(self, args):
        self.args = args
        self.config = None
        self.slm_collator = None
        self.test_loaders_cache = {}
        
        # Uso do Structural Pattern Matching (Substituindo a cadeia de IFs)
        match args.model:
            case 'cnn':
                match args.dataset:
                    case 'MNIST':
                        self.global_model = SimpleModel(in_features=1, num_classes=10, dim=1024)
                        self.input_size = (1, 1, 28, 28)
                    case 'Cifar10':
                        self.global_model = SimpleModel(in_features=args.in_features, num_classes=10, dim=args.dim)
                        self.input_size = (1, 3, 32, 32)
                    case 'Cifar100':
                        self.global_model = SimpleModel(in_features=args.in_features, num_classes=args.num_classes, dim=args.dim)
                        self.input_size = (1, 3, 32, 32)
                    case _:
                        logger.error(f"Dataset não reconhecido: {args.dataset}")
                        raise ValueError(f"Dataset inválido: {args.dataset}")
            case 'clip' | 'slm':
                if args.model == 'clip':
                    config = load_config(args.config)
                else:
                    config = load_config_slm(args.config)
                self.config = config
                
                # --- INÍCIO DA SOBRESCRITA DA ESTRATÉGIA ---
                # Pega a flag do terminal (--strategy) e força o modo no dicionário do YAML
                strategy_to_mode = {
                    'lora': 'with_lora',
                    'sora_no_schedule': 'with_sora_no_schedule',
                    'sora_with_schedule': 'with_sora_schedule',
                    'full_ft': 'without_lora',
                    'adalora': 'with_adalora',
                }
                if args.strategy in strategy_to_mode:
                    config["model"]["lora"]["mode"] = strategy_to_mode[args.strategy]
                    logger.debug(f"Estratégia {args.strategy} aplicada em {args.model}.")

                if getattr(args, 'qlora', False):
                    if args.model != 'slm':
                        raise ValueError("--qlora é suportado apenas com --model slm")
                    enable_qlora_in_config(config, args.strategy)
                    mode_tag = "QSoRA" if "sora" in args.strategy else "QLoRA"
                    adapter_tag = "SoRA" if "sora" in args.strategy else "LoRA"
                    logger.info(
                        f"{mode_tag} ATIVADO: backbone 4-bit NF4 (não agregado), "
                        f"FedAvg só nos adaptadores {adapter_tag} 16 bits."
                    )
                    
                if "paca" not in config["model"]:
                    config["model"]["paca"] = {}
                    
                if "lora" in config["model"]:
                    config["model"]["lora"]["r"] = args.rank
                
                if args.paca is not None and args.paca > 0:
                    config["model"]["paca"]["enabled"] = True
                    config["model"]["paca"]["upper_layers"] = args.paca
                else:
                    config["model"]["paca"]["enabled"] = False
                    config["model"]["paca"]["upper_layers"] = None
                config["model"]["paca"]["adaptive"] = bool(getattr(args, "adaptive_paca", False))
                config["model"]["paca"]["keep_all_trainable"] = bool(
                    getattr(args, "adaptive_paca", False) or getattr(args, "pld", False)
                )
                config["model"]["pld"] = {"enabled": bool(getattr(args, "pld", False))}

                config["model"]["paca"]["adaptive"] = bool(getattr(args, "adaptive_paca", False))
                config["model"]["pld"] = {"enabled": bool(getattr(args, "pld", False))}

                if args.model == 'clip':
                    run_mode = resolve_run_modes(config)[0]
                    run_config = build_run_config(config, run_mode=run_mode)
                    
                    self.global_model = build_model(
                        config=run_config, 
                        num_classes=args.num_classes, 
                        device=args.device
                    )
                    self.input_size = (1, 3, 224, 224)
                else:
                    run_mode = resolve_run_modes_slm(config)[0]
                    run_config = build_run_config_slm(config, run_mode=run_mode)
                    
                    self.global_model = build_model_slm(
                        config=run_config, 
                        num_classes=args.num_classes, 
                        device=args.device
                    )
                    self.input_size = None # SLM usa o processor
                    
                    try:
                        from lora_slm.slm_setup import CustomCollator
                        from transformers import AutoProcessor
                        model_name = self.config.get("model", {}).get("name", "Qwen/Qwen3-VL-2B-Instruct") if self.config else "Qwen/Qwen3-VL-2B-Instruct"
                        processor = AutoProcessor.from_pretrained(model_name)
                        label_to_idx = {i: i for i in range(1000)}
                        label_to_idx.update({str(i): i for i in range(1000)})
                        self.slm_collator = CustomCollator(processor, label_to_idx)
                    except Exception as e:
                        logger.warning(f"Não foi possível pré-carregar CustomCollator para SLM na inicialização: {e}")
            case 'lfm':
                import yaml
                from lora_lfm.lfm_setup import LFMCollator, setup_lfm_model

                config_path = (
                    Path(args.config) if args.config else Path("src/system/lora_lfm/train_config.yml")
                )
                if not config_path.exists():
                    config_path = Path("lora_lfm/train_config.yml")
                with config_path.open("r", encoding="utf-8") as f:
                    config = yaml.safe_load(f)
                self.config = config

                lfm_strategy_to_mode = {
                    "lora": "with_lora",
                    "sora_with_schedule": "with_sora_schedule",
                    "sora_no_schedule": "with_sora_no_schedule",
                }
                if args.strategy not in lfm_strategy_to_mode:
                    raise ValueError(
                        f"--model lfm suporta apenas --strategy em {tuple(lfm_strategy_to_mode)} "
                        f"(recebido: '{args.strategy}')."
                    )
                config["model"]["lora"]["mode"] = lfm_strategy_to_mode[args.strategy]

                if args.rank:
                    config["model"]["lora"]["r"] = args.rank
                    config["model"]["lora"]["alpha"] = 2 * args.rank

                if args.paca is not None and args.paca > 0:
                    config["model"]["paca"]["enabled"] = True
                    config["model"]["paca"]["upper_layers"] = args.paca
                else:
                    config["model"]["paca"]["enabled"] = False
                    config["model"]["paca"]["upper_layers"] = None
                config["model"]["paca"]["adaptive"] = bool(getattr(args, "adaptive_paca", False))
                config["model"]["paca"]["keep_all_trainable"] = bool(
                    getattr(args, "adaptive_paca", False) or getattr(args, "pld", False)
                )
                config["model"]["pld"] = {"enabled": bool(getattr(args, "pld", False))}

                config["is_qlora"] = bool(getattr(args, "qlora", False))
                self.global_model, tokenizer = setup_lfm_model(
                    config, args.device, is_qlora=bool(getattr(args, "qlora", False))
                )
                self.input_size = None
                self.lfm_collator = LFMCollator(tokenizer.pad_token_id)
                self.lfm_tokenizer = tokenizer
            case 'd1':
                from lora_d1.d1_setup import (
                    prepare_d1_run_config,
                    resolve_release_vision,
                    setup_d1_model,
                )

                config = prepare_d1_run_config(args)
                paca_cfg = config.setdefault("model", {}).setdefault("paca", {})
                paca_cfg["adaptive"] = bool(getattr(args, "adaptive_paca", False))
                paca_cfg["keep_all_trainable"] = bool(
                    getattr(args, "adaptive_paca", False) or getattr(args, "pld", False)
                )
                config["model"]["pld"] = {"enabled": bool(getattr(args, "pld", False))}
                self.config = config
                release_vision = resolve_release_vision(
                    config, args.dataset, getattr(args, "dataset_dir", None)
                )
                self.global_model, tokenizer = setup_d1_model(
                    config,
                    args.device,
                    is_qlora=bool(getattr(args, "qlora", False)),
                    dataset=args.dataset,
                    num_classes=args.num_classes,
                    release_vision=release_vision,
                )
                self.input_size = None
                self.d1_tokenizer = tokenizer
                        
                        
        self.qlora = getattr(args, 'qlora', False)

        if args.load_model:
            logger.info(f"Carregando pesos salvos de: {args.load_model}")
            state_dict = torch.load(args.load_model, map_location=args.device)
            
            if self.args.model == 'd1':
                from lora_d1.d1_setup import set_d1_state_dict
                set_d1_state_dict(self.global_model, state_dict)
            elif self.args.model == 'lfm':
                from lora_lfm.lfm_setup import set_lfm_state_dict
                set_lfm_state_dict(self.global_model, state_dict)
            elif self.qlora:
                # QLoRA: o checkpoint contém apenas adaptadores + head
                set_qlora_state_dict(self.global_model, state_dict)
            else:
                # 1. Redimensiona a arquitetura do modelo em memória para o tamanho podado
                self.global_model = resize_model_to_pruned(self.global_model, state_dict)
                
                # 2. Agora os formatos coincidem, podemos carregar os pesos com segurança
                self.global_model.load_state_dict(state_dict, strict=False)
                self.global_state = self.global_model.state_dict()
                

        if not self.qlora and self.args.model != 'd1':  # QLoRA: backbone 4-bit já alocado via device_map
            self.global_model = self.global_model.to(args.device)
        self.rs_test_acc = []
        self.rs_test_loss = []
        self.rs_aux_simple_avg_acc = []  # Média simples das acurácias reportadas pelos clientes (usada pelo PaCA/Rank adaptativo)
        # QLoRA / PEFT: o estado agregável contém SOMENTE adaptadores LoRA + head (backbone nunca é agregado)
        if self.args.model == 'd1':
            self.global_state = self._d1_trainable_state(trainable_only=False)
        elif self.args.model == 'lfm':
            self.global_state = self._lfm_trainable_state(trainable_only=False)
        elif self.qlora:
            self.global_state = get_qlora_state_dict(self.global_model, trainable_only=False)
        else:
            self.global_state = self.global_model.state_dict()
        self.lock = threading.Lock()
        self.client_data = {}
        self.client_connections = []
        self.client_addresses = []
        self.size_fc = 25
        self.client_idx = []
        self.clients_info = {}
        self.prune = args.prune
        self.sended_ammount = [0]
        self.sended_withouquant = [0]
        self.received_ammount = [0]
        self.total_transmitted_per_round = []
        self.rs_client_paca = []
        self.rs_client_rank = []
        self.rs_client_gamma = []  # Índice de Capacidade γ^c por cliente (Eq. analítica do PUMA)
        self.rs_client_training_time = []
        self.rs_client_comm_time = []
        self.rs_client_eval_time = []
        self.rs_server_processing_time = []
        self.server_pruning_time = []
        self.aggregated_clients = []
        self.round_time = []
        self.model_size_per_round = []
        self.trainable_params_per_round = []
        self.bit = []
        self.complexity_calculated = False
        
        # Performance tracking variables
        self.time_threshold = 0.0
        self.mean_training_time = 0.0
        self.current_server_round = 0
        
        # LHDQ: cache do estado anterior por cliente (para delta coding)
        self.previous_sent_state = {}   # client_id → state_dict enviado na rodada anterior
        self.previous_recv_state = {}   # client_id → state_dict recebido na rodada anterior
        
        if self.args.model in ['slm', 'lfm', 'd1']:
            alpha_list, beta_list = [0], [0]
            logger.info("Cálculo de complexidade ignorado para SLM/LFM/d1.")
        else:
            calculator = LayerComplexityCalculator(self.global_model, self.input_size)
            alpha_list, beta_list = calculator.calculate_alpha_beta()
            
        self.alpha_list = alpha_list
        self.beta_list = beta_list
        self.complexity_calculated = True
        
        logger.info(f"Calculado: {len(alpha_list)} camadas")
        logger.info(f"Total α: {sum(alpha_list):,} parâmetros")
        logger.info(f"Total β: {sum(beta_list):,} FLOPs")
        
        # Detectar total de encoder layers dinamicamente (para PaCA)
        if hasattr(self.global_model, 'vision_model') and hasattr(self.global_model.vision_model, 'encoder'):
            self.total_encoder_layers = len(self.global_model.vision_model.encoder.layers)
        elif self.args.model == 'slm':
            from lora_slm.slm_setup import _get_encoder_layers
            layers = _get_encoder_layers(self.global_model)
            self.total_encoder_layers = len(layers) if layers else self.args.paca
        elif self.args.model == 'lfm':
            from lora_lfm.lfm_setup import _get_encoder_layers
            layers = _get_encoder_layers(self.global_model)
            self.total_encoder_layers = len(layers) if layers else (self.args.paca or 24)
        elif self.args.model == 'd1':
            from lora_d1.d1_setup import _get_encoder_layers
            layers = _get_encoder_layers(self.global_model)
            self.total_encoder_layers = len(layers) if layers else (self.args.paca or 24)
        else:
            self.total_encoder_layers = self.args.paca  # fallback
        logger.info(f"Total encoder layers detectado: {self.total_encoder_layers}")
        
        # Dicionário para armazenar máscaras por cliente
        self.client_masks = {}
        
        if args.model in ['slm', 'lfm', 'd1']:
            self.test_loader = None
            logger.info(f"Modelo {args.model}: Avaliação global configurada via agregação federada ponderada dos clientes (Zero Data Leakage).")
        else:
            self.test_loader = self.load_test_data(args.dataset, args.test_client_idx, args.batch_size)
            if self.test_loader is not None:
                self.test_loaders_cache[args.test_client_idx if args.test_client_idx is not None else 0] = self.test_loader
            else:
                logger.warning("Could not load test data. Evaluation will be skipped.")

    def _slm_trainable_state(self):
        """Estado do SLM que trafega/é salvo. No QLoRA: apenas adaptadores LoRA 16 bits + head."""
        if self.qlora:
            return get_qlora_state_dict(self.global_model, trainable_only=False)
        return get_trainable_state_dict_slm(self.global_model)

    def _lfm_trainable_state(self, trainable_only: bool = False):
        """Estado do LFM que trafega/é salvo (apenas adaptadores LoRA + DecisionHead)."""
        from lora_lfm.lfm_setup import get_lfm_state_dict
        return get_lfm_state_dict(self.global_model, trainable_only=trainable_only)

    def _d1_trainable_state(self, trainable_only: bool = False):
        """Estado do d1-2B que trafega/é salvo (apenas adaptadores LoRA)."""
        from lora_d1.d1_setup import get_d1_state_dict
        return get_d1_state_dict(self.global_model, trainable_only=trainable_only)

    def _resolve_layer_agg_mode(self, total_active: int) -> str:
        """Resolve o modo de agregação heterogênea por camada sob PaCA/PLD."""
        args = getattr(self, "args", None)
        has_hetero_layers = bool(
            getattr(self, "total_encoder_layers", 0) > 0
            and (getattr(args, "adaptive_paca", False) or getattr(args, "pld", False))
            and hasattr(self, "clients_info")
            and total_active >= 2
        )
        if not has_hetero_layers:
            return "none"
        if getattr(args, "no_layer_quorum", False):
            return "none"
        mode = getattr(args, "layer_agg_mode", "anchored")
        if mode == "quorum" and total_active < 4:
            return "none"
        return mode

    def _resolve_sora_prune_freq(self) -> int:
        """Resolve a frequência efetiva de poda iterativa SoRA (0 = desativada)."""
        args = getattr(self, "args", None)
        if getattr(args, "model", None) not in ("clip", "slm", "lfm", "d1"):
            return 0
        if "sora" not in str(getattr(args, "strategy", "")):
            return 0
        prune_freq = int(getattr(args, "prune_freq", 0) or 0)
        if prune_freq > 0:
            return prune_freq
        if getattr(args, "sora_prune", False):
            return max(1, int(getattr(args, "rounds", 1)) // 2)
        return 0

    def _should_run_sora_prune(self, round_id: int) -> bool:
        """Indica se a poda iterativa SoRA deve executar ao fim da rodada round_id (1-based)."""
        eff_freq = self._resolve_sora_prune_freq()
        if eff_freq <= 0:
            return False
        total_rounds = int(getattr(self.args, "rounds", 1))
        if round_id >= total_rounds:
            return False
        return (round_id % eff_freq) == 0

    def _apply_sora_pruning(self, aggregated_state: dict, round_id: int) -> tuple[dict, float]:
        """Executa poda estrutural SoRA fiel ao limiar |gate| <= threshold e min_rank."""
        logger.info(f"--- SERVER: Iniciando Poda Iterativa do SoRA (Round {round_id}) ---")
        sora_prune_start = time.time()
        threshold = float(getattr(self.args, "sora_threshold", 1e-4))
        min_rank = int(getattr(self.args, "min_rank", 2))
        logger.info(f"   SoRA threshold: {threshold:.6g} | min_rank: {min_rank}")

        if self.args.model in ("slm", "lfm", "d1"):
            from peft_common.sora_utils import (
                reduce_sora_state_dict_rank as reduce_sora_state_dict_rank_peft,
            )

            prune_fn = reduce_sora_state_dict_rank_peft
        else:
            prune_fn = reduce_sora_state_dict_rank

        pruned_state, before, after, ranks_info = prune_fn(
            aggregated_state,
            threshold=threshold,
            min_rank=min_rank,
        )
        elapsed = time.time() - sora_prune_start

        if before > 0:
            reduction = (1 - after / before) * 100
            logger.info(
                f"   SoRA Params: {before:,} -> {after:,} ({reduction:.2f}% reduzido) "
                f"em {elapsed:.2f}s"
            )
            if after < before:
                for info in ranks_info[:5]:
                    logger.info(f"   - {info}")
            return pruned_state, elapsed
        return aggregated_state, elapsed

    def aggregate_models(self, model_list, global_model, client_weights=None, client_ids=None):
        agg_state = global_model.copy()
        
        if client_weights is None:
            client_weights = [1.0] * len(model_list)
        
        if client_ids is None:
            client_ids = range(len(model_list))
        client_ids = list(client_ids)
        total_weight = sum(client_weights)
        normalized_weights = [w / total_weight for w in client_weights]

        active_cids = (
            [cid for cid, info in self.clients_info.items() if info.get("active", True)]
            if hasattr(self, "clients_info")
            else []
        )
        if not active_cids:
            active_cids = client_ids
        total_active = len(active_cids)

        layer_agg_mode = self._resolve_layer_agg_mode(total_active)
        use_layer_quorum = layer_agg_mode == "quorum"
        use_anchored = layer_agg_mode == "anchored"

        if use_anchored:
            observed_weights = {
                cid: float(w) for cid, w in zip(client_ids, client_weights, strict=False) if w > 0
            }
            for cid in active_cids:
                if cid in observed_weights:
                    continue
                info = self.clients_info.get(cid, {})
                ds_size = info.get("dataset_size", 0)
                if (
                    info.get("data") is not None
                    and isinstance(ds_size, (int, float))
                    and ds_size > 0
                ):
                    observed_weights[cid] = float(ds_size)
            mean_obs_weight = (
                sum(observed_weights.values()) / len(observed_weights)
                if observed_weights
                else 1.0
            )
            total_global_weight = sum(
                observed_weights.get(cid, mean_obs_weight) for cid in active_cids
            )
            if total_global_weight <= 0:
                total_global_weight = total_weight
            effective_weights = [w / total_global_weight for w in client_weights]
            alpha_values = []
        else:
            effective_weights = normalized_weights

        if use_layer_quorum:
            from peft_common.pld import extract_layer_idx

            total_layers = int(self.total_encoder_layers)
            min_paca_quorum = math.ceil(0.5 * total_active)
            min_update_quorum = max(2, math.ceil(0.35 * total_active))
            layer_paca_coverage = {}
            for l_idx in range(total_layers):
                cov = 0
                for cid in active_cids:
                    paca_c = int(
                        self.clients_info.get(cid, {}).get("current_paca", total_layers)
                        or total_layers
                    )
                    if l_idx >= total_layers - paca_c:
                        cov += 1
                layer_paca_coverage[l_idx] = cov
            skipped_layers = set()
        
        for key in global_model.keys():
            l_idx = extract_layer_idx(key) if use_layer_quorum else None
            if (
                l_idx is not None
                and layer_paca_coverage.get(l_idx, len(model_list)) < min_paca_quorum
            ):
                skipped_layers.add(l_idx)
                continue

            weighted_sum = None
            total_weight_for_key = 0.0
            contributors_for_key = 0
            global_val = global_model[key]
            
            for idx, model_state in enumerate(model_list):
                if key in model_state:
                    local_val = model_state[key]
                    
                    if self._are_compatible_with_pruning(local_val, global_val, key):
                        if not isinstance(global_val, torch.Tensor):
                            global_val = torch.tensor(global_val, device=self.args.device)
                        
                        if not isinstance(local_val, torch.Tensor):
                            local_val = torch.tensor(local_val, device=global_val.device)
                        else:
                            local_val = local_val.to(global_val.device)

                        aligned_val = self._align_to_global_structure(
                            local_val, global_val, key, model_state, client_ids[idx]
                        )
                        
                        weight = effective_weights[idx]
                        
                        if weighted_sum is None:
                            # Acumula em fp32 quando os tensores são 16 bits (ex.: adaptadores QLoRA bf16)
                            out_dtype = aligned_val.dtype
                            acc_dtype = torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
                            weighted_sum = torch.zeros_like(aligned_val, dtype=acc_dtype)
                        
                        weighted_sum += aligned_val.to(weighted_sum.dtype) * weight
                        total_weight_for_key += weight
                        contributors_for_key += 1
            
            if l_idx is not None and contributors_for_key < min_update_quorum:
                skipped_layers.add(l_idx)
                continue

            if weighted_sum is not None and total_weight_for_key > 0:
                if use_anchored:
                    alpha_values.append(total_weight_for_key)
                    if total_weight_for_key >= 1.0 - 1e-9:
                        agg_state[key] = (weighted_sum / total_weight_for_key).to(out_dtype)
                    else:
                        anchor_weight = 1.0 - total_weight_for_key
                        global_tensor = (
                            global_val
                            if isinstance(global_val, torch.Tensor)
                            else torch.tensor(global_val)
                        ).to(device=weighted_sum.device, dtype=weighted_sum.dtype)
                        agg_state[key] = (anchor_weight * global_tensor + weighted_sum).to(
                            out_dtype
                        )
                else:
                    agg_state[key] = (weighted_sum / total_weight_for_key).to(out_dtype)
        
        if use_anchored and alpha_values:
            logger.info(
                f"Agregação ancorada (Δ=0): α_min={min(alpha_values):.3f}, "
                f"α_max={max(alpha_values):.3f} ({len(model_list)}/{total_active} clientes)"
            )
        if use_layer_quorum and skipped_layers:
            logger.info(
                f"Quórum de agregação PaCA: preservando camadas {sorted(skipped_layers)} sem quórum "
                f"(cobertura < {min_paca_quorum}/{total_active} ou updates < {min_update_quorum})"
            )
        return agg_state

    def _deactivate_client(self, client_id, conn, *, shutdown: bool = True) -> None:
        """Marca um cliente como inativo e encerra seu socket com tolerância a erros."""
        self.clients_info[client_id]['active'] = False
        if shutdown:
            with suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)
        with suppress(OSError):
            conn.close()

    def _cleanup_pending_round_threads(
        self, round_num, active_round_threads, round_cancel_event, *, log_timeout: bool = True
    ) -> None:
        """Sinaliza cancelamento e encerra threads de clientes bloqueadas ao fim da rodada."""
        round_cancel_event.set()
        for cid, conn, thread in active_round_threads:
            if thread.is_alive():
                if log_timeout:
                    logger.warning(
                        f"Round {round_num}: Cliente {cid} não respondeu até o fim da "
                        "rodada. Encerrando conexão e thread."
                    )
                self._deactivate_client(cid, conn)
                thread.join(timeout=2.0)

    def set_threshold(self):
        tot_time = 0
        clients_with_time = 0
        max_client_time = 0.0
        for info in self.clients_info.values():
            if not info.get('active', True):
                continue
            t_train = info.get('training_time', 0.0) or 0.0
            t_eval = info.get('client_eval_time', 0.0) or 0.0
            t_proc = info.get('server_processing_time', 0.0) or 0.0
            t_comm = info.get('comm_time', 0.0) or 0.0
            total_client_time = t_train + t_eval + t_proc + t_comm
            
            if total_client_time > 0:
                tot_time += total_client_time
                clients_with_time += 1
                if total_client_time > max_client_time:
                    max_client_time = total_client_time
        
        if clients_with_time == 0:
            logger.warning("No clients reported training time. Sticking to default threshold.")
            return

        mean_time = tot_time / clients_with_time
        self.mean_training_time = mean_time
        
        # Meta de latência adaptativa do cluster: média dos clientes + 15% de tolerância
        # Utilizada pelo PaCA e Rank adaptativos para identificar stragglers relativos
        self.target_latency = mean_time * 1.15

        if self.args.timeout is not None:
            self.target_latency = min(self.target_latency, self.args.timeout * 0.90)
            return

        # Pisos físicos realistas por tipo de modelo para evitar colapso de timeout
        if self.args.model in ['slm', 'lfm', 'd1']:
            min_floor = 240.0
        elif self.args.model == 'clip':
            min_floor = 60.0
        else:
            min_floor = 15.0

        # Limiar realista alinhado ao PUMA-GT Plus: 1.5x a meta de latência (ou 1.25x o pior)
        calculated_threshold = max(
            min_floor, 1.50 * self.target_latency, 1.25 * max_client_time
        )

        # Amortecimento ágil: impede quedas bruscas, permitindo redução de até 40% por rodada
        if getattr(self, 'time_threshold', 0) and self.time_threshold > 0:
            self.time_threshold = max(
                calculated_threshold, self.time_threshold * 0.60, min_floor
            )
        else:
            self.time_threshold = calculated_threshold

        logger.info(
            f"Limiares definidos: timeout_socket={self.time_threshold:.2f}s | "
            f"target_latency={self.target_latency:.2f}s (mean_time={mean_time:.2f}s)"
        )
    
    def prepare_client_model(self, round_num, client_id):
        current_global_state = self.current_round_state.copy()

        # --- PaCA DINÂMICO (para CLIP, SLM, LFM e d1, a partir do round 2, se ativado) ---
        if (
            self.args.model in ("clip", "slm", "lfm", "d1")
            and round_num >= 2
            and getattr(self.args, 'adaptive_paca', False)
        ):
            ideal_paca = self.calculate_adaptive_paca(client_id)
            self.clients_info[client_id]['current_paca'] = ideal_paca

            min_layer = self.total_encoder_layers - ideal_paca
            if min_layer > 0:
                keys_before = len(current_global_state)
                current_global_state = {
                    k: v for k, v in current_global_state.items()
                    if not self._is_excluded_by_paca(k, min_layer)
                }
                keys_after = len(current_global_state)
                if keys_before != keys_after:
                    logger.info(f"PaCA filtro {client_id}: {keys_before} -> {keys_after} chaves "
                                f"(PaCA={ideal_paca}/{self.total_encoder_layers})")

        # --- RANK ADAPTATIVO (para CLIP, SLM, LFM e d1, a partir do round 2, se ativado) ---
        if self.args.model in ("clip", "slm", "lfm", "d1") and round_num >= 2 and getattr(self.args, 'adaptive_rank', False):
            ideal_rank = self.calculate_adaptive_rank(client_id)
            self.clients_info[client_id]['current_rank'] = ideal_rank

            # Slicing de Rank
            for k, v in current_global_state.items():
                if '.lora_A' in k:
                    current_global_state[k] = v[:ideal_rank, :].clone()
                elif '.lora_B' in k or k.endswith('.gate') or '.sora.gate' in k:
                    current_global_state[k] = v[:, :ideal_rank].clone()
            logger.info(f"Rank filtro {client_id}: rank={ideal_rank}/{self.args.rank}")

        info = self.clients_info[client_id]
        client_paca = info['current_paca']
        client_rank = info['current_rank']
        max_amount = None

        pruned = round_num >= 2 and self.prune == 1 and self.args.model == 'cnn'
        if pruned:
            logger.info("--- SERVER: PRUNING START (Round %s) ---", round_num)
            cnn_prune_start = time.time()
            if self.clients_info[client_id]['original_model_size'] is None:
                max_amount = self.new_set_amount_prune(client_id)
                self.clients_info[client_id]['pruning_rate'] = max_amount
            else:
                max_amount = self.clients_info[client_id]['pruning_rate']

            self.clients_info[client_id]['original_model_size'] = get_state_dict_size_mb(self.global_model)
            logger.info(f"--- SERVER: Calculated pruning rate: {max_amount:.4f}")

            g_model_pruned = copy.deepcopy(self.global_model)
            mask = None

            if self.args.pm == 'OPALA':
                g_model_pruned, mask = prune_and_restructure(model=g_model_pruned, pruning_rate=max_amount, size_fc=self.size_fc, data=self.args.dataset)
            elif self.args.pm == 'NISP':
                trainloader = self.load_test_data("Cifar10", client_id, 32)
                g_model_pruned, _ = prune_fc1(model=g_model_pruned, dataloader=trainloader, pruning_ratio=max_amount, device=self.args.device)
                g_model_pruned, mask = prune_and_restructure(model=g_model_pruned, pruning_rate=0.0, size_fc=self.size_fc, data=self.args.dataset)
            elif self.args.pm == 'SNIP':
                trainloader = self.load_test_data("Cifar10", client_id, 32)
                self.mask = snip_pruning(model=g_model_pruned, dataloader=trainloader, criterion=nn.CrossEntropyLoss(), pruning_ratio=max_amount, device=self.args.device)
                g_model_pruned = apply_mask(g_model_pruned, self.mask)
                g_model_pruned, mask = prune_and_restructure(model=g_model_pruned, pruning_rate=0.0, size_fc=self.size_fc, data=self.args.dataset)

            self.client_masks[client_id] = mask
            current_global_state = g_model_pruned.state_dict()
            cnn_prune_time = time.time() - cnn_prune_start
            self.clients_info[client_id]['server_pruning_time'] = cnn_prune_time
            logger.info(f"--- SERVER: PRUNING COMPLETE ({cnn_prune_time:.2f}s) ---")

        started = time.monotonic()
        if self.args.timeout is not None:
            current_global_state = {key: tensor.cpu() for key, tensor in current_global_state.items()}
        if pruned:
            size_before = (len(pickle.dumps(current_global_state)) + 4) / (1024 * 1024)
        else:
            cache_key = (client_paca, client_rank)
            with self.lock:
                if cache_key not in self.size_before_cache:
                    self.size_before_cache[cache_key] = (len(pickle.dumps(current_global_state)) + 4) / (1024 * 1024)
                size_before = self.size_before_cache[cache_key]

        if self.args.delta_coding:
            previous = self.previous_sent_state.get(client_id)
            if previous is not None and round_num >= 2:
                current_global_state, reference = lhdq_encode(
                    current_global_state, previous, return_reference=True
                )
            else:
                reference = {key: tensor.clone() for key, tensor in current_global_state.items()}
            if getattr(self.args, "pld", False):
                self.previous_sent_state[client_id] = {**(previous or {}), **reference}
            else:
                self.previous_sent_state[client_id] = reference
        else:
            current_global_state = quantization(current_global_state)

        elapsed = time.monotonic() - started
        return current_global_state, client_paca, client_rank, max_amount, size_before, elapsed

    def record_model_sent(self, size_before, sent_bytes):
        with self.lock:
            self.sended_withouquant.append(self.sended_withouquant[-1] + size_before)
            self.sended_ammount.append(self.sended_ammount[-1] + sent_bytes / (1024 * 1024))

    def process_client_update(
        self, client_id, update, receive_bytes, quant_time, elapsed, *, validate=False,
    ):
        state, data, ala, training_time, accuracy, loss, overhead = update
        decode_start = time.monotonic()
        if is_lhdq_encoded(state):
            state = lhdq_decode(state, self.previous_recv_state.get(client_id, {}))
        elif not self.args.delta_coding:
            state = dequantization(state)

        if validate and (not state or any(
            not isinstance(weight, torch.Tensor) or not weight.numel() or not torch.isfinite(weight).all()
            for weight in state.values()
        ) or not any(
            key in self.global_state and self._are_compatible_with_pruning(weight, self.global_state[key], key)
            for key, weight in state.items()
        )):
            raise ValueError("pesos inválidos ou incompatíveis")

        if self.args.delta_coding:
            if getattr(self.args, "pld", False):
                prev_recv = self.previous_recv_state.get(client_id, {})
                self.previous_recv_state[client_id] = {**prev_recv, **state}
            else:
                self.previous_recv_state[client_id] = state
        info = self.clients_info[client_id]
        self.client_data[client_id] = data
        dataset_size = data if isinstance(data, (int, float)) else 1.0
        info["dataset_size"] = dataset_size
        info["data"] = data
        self.argalgo = ala
        if accuracy is not None:
            info["last_loss"] = loss
            info["acc_history"].append(accuracy)

        if (
            self.args.model in ("clip", "slm", "lfm", "d1")
            and self.args.adaptive_paca
        ):
            min_layer = self.total_encoder_layers - info["current_paca"]
            if min_layer > 0:
                state = {
                    key: value
                    for key, value in state.items()
                    if not self._is_excluded_by_paca(key, min_layer)
                }

        if getattr(self.args, 'pld', False) and self.args.model in ("clip", "slm", "lfm", "d1"):
            from peft_common.pld import extract_layer_idx

            trained_layers = sorted(
                {
                    layer_idx
                    for key in state
                    if (layer_idx := extract_layer_idx(key)) is not None
                }
            )
            logger.info(
                f"PLD update cliente {client_id}: {len(trained_layers)}/{self.total_encoder_layers}"
                f" camadas treinadas {trained_layers}"
            )
            if trained_layers:
                info["last_pld_layers"] = len(trained_layers)

        processing_time = quant_time + (time.monotonic() - decode_start)
        training_time = training_time if isinstance(training_time, (int, float)) else elapsed
        overhead = overhead if isinstance(overhead, (int, float)) else 0.0
        comm_time = max(0.001, elapsed - training_time - overhead - processing_time)
        received_mb = receive_bytes / (1024 * 1024)
        info.update(
            training_time=training_time, bandwidth=received_mb / comm_time, comm_time=comm_time,
            client_eval_time=overhead, server_processing_time=processing_time,
        )
        with self.lock:
            self.received_ammount.append(self.received_ammount[-1] + received_mb)
        logger.info(
            "Client %s tempos: treino=%.2fs, comm_rede=%.2fs, client_overhead=%.2fs, server_proc=%.2fs",
            client_id, training_time, comm_time, overhead, processing_time,
        )
        return state, dataset_size, accuracy, loss

    def handle_client(
        self,
        conn,
        client_updates,
        client_weights,
        round_num,
        client_id,
        client_accuracies,
        client_losses,
        round_closed_event=None,
        round_cancel_event=None,
        completed_clients=None,
        contributing_ids=None,
    ):
        lock_timeout = max(5.0, self.time_threshold if self.time_threshold > 0 else 60.0)
        acquired = self.clients_info[client_id]['socket_lock'].acquire(timeout=lock_timeout)
        if not acquired:
            logger.warning(
                f"Round {round_num}: Cliente {client_id} com socket_lock retido por "
                "thread anterior. Desativando cliente."
            )
            self._deactivate_client(client_id, conn)
            return

        cancelled_fn = (
            round_cancel_event.is_set if round_cancel_event is not None else None
        )
        base_timeout = self.time_threshold if self.time_threshold > 0 else 60.0
        deadline = time.monotonic() + max(15.0, base_timeout * 1.5)
        try:
            start_time = time.time()
            logger.info(f"Round {round_num}: Handling client {client_id}")
            
            model, paca, rank, amount, size_before, quant_time = self.prepare_client_model(round_num, client_id)
            if self.args.model != "cnn":
                send_data(conn, paca, deadline=deadline, cancelled=cancelled_fn)
                send_data(conn, rank, deadline=deadline, cancelled=cancelled_fn)
            size = send_data(conn, model, deadline=deadline, cancelled=cancelled_fn)
            send_data(conn, self.prune, deadline=deadline, cancelled=cancelled_fn)
            if amount is not None:
                send_data(conn, amount, deadline=deadline, cancelled=cancelled_fn)
            self.record_model_sent(size_before, size)

            state, _, received_bytes = recv_data(
                conn, return_bytes=True, deadline=deadline, cancelled=cancelled_fn,
            )
            metadata = [recv_data(conn, deadline=deadline, cancelled=cancelled_fn)[0] for _ in range(6)]
            with self.lock:
                if round_closed_event is not None and round_closed_event.is_set():
                    return
            update = self.process_client_update(
                client_id, (state, *metadata), received_bytes, quant_time, time.time() - start_time,
            )
            with self.lock:
                if round_closed_event is not None and round_closed_event.is_set():
                    return
                updated_state, weight, accuracy, loss = update
                client_updates.append(updated_state)
                client_weights.append(weight)
                client_accuracies.append(accuracy)
                client_losses.append(loss)
                contributing_ids.append(client_id)
                completed_clients.add(client_id)
        except (OSError, pickle.PickleError, struct.error) as e:
            logger.warning(
                f"Round {round_num}: Cliente {client_id} excedeu o timeout "
                f"ou desconectou ({type(e).__name__})."
            )
            self._deactivate_client(client_id, conn)
        except Exception:
            logger.exception(f"Round {round_num}: Critical error handling client {client_id}")
        finally:
            self.clients_info[client_id]['socket_lock'].release()

    def _fixed_round_reuses_result(self, round_id: int) -> bool:
        return (
            round_id > 1
            and not self.args.adaptive_paca
            and not self.args.adaptive_rank
            and not (self.args.model == "cnn" and self.prune == 1)
        )

    def collect_fixed_round(self, round_id, model_version, inbox, senders):
        quant_times = {}
        frames = {}
        reuse_result = self._fixed_round_reuses_result(round_id)
        for client_id in senders:
            if reuse_result:
                model, paca, rank, size_before, quant_time = None, self.args.paca, self.args.rank, 0.0, 0.0
            else:
                model, paca, rank, _, size_before, quant_time = self.prepare_client_model(round_id, client_id)
            frame = prepare_frame(round_message(
                "start", round_id, timeout=self.args.timeout, version=model_version,
                model=model, paca=paca, rank=rank, prune=self.prune,
            ))
            self.record_model_sent(size_before, len(frame))
            frames[client_id] = frame
            quant_times[client_id] = quant_time

        started = time.monotonic()
        deadline = started + self.args.timeout
        logger.info(
            "Round %s: start t=%.6f deadline=%.6f timeout=%.6fs model=v%s",
            round_id, started, deadline, self.args.timeout, model_version,
        )
        for client_id, frame in frames.items():
            senders[client_id].send(frame)
        frames.clear()

        updates = {}
        expected = set(senders)
        while updates.keys() != expected:
            incoming = inbox.get(deadline, expected - updates.keys())
            if incoming is None:
                break
            received, client_id, message, size = incoming
            if not is_round_message(message, "update"):
                continue
            if message["round"] != round_id or message.get("version") != model_version or client_id in updates:
                logger.warning(
                    "Round %s: discarded client %s update from round %s t=%.6f",
                    round_id, client_id, message["round"], received,
                )
                continue
            update = message.get("update")
            if not self.valid_update_metadata(update):
                logger.warning("Round %s: invalid update from client %s", round_id, client_id)
                continue
            try:
                updates[client_id] = self.process_client_update(
                    client_id, update, size, quant_times[client_id], received - started, validate=True,
                )
            except (ValueError, TypeError, KeyError, RuntimeError):
                logger.warning("Round %s: invalid weights from client %s", round_id, client_id)
                continue
            if client_id in self.clients_info:
                self.clients_info[client_id]["consecutive_timeouts"] = 0
            logger.info("Round %s: accepted client %s t=%.6f", round_id, client_id, received)

        missing = expected - updates.keys()
        if missing:
            logger.info(
                "Round %s: cutoff t=%.6f deadline=%.6f pending=%s",
                round_id, time.monotonic(), deadline, sorted(missing),
            )
            for client_id in missing:
                info = self.clients_info.get(client_id)
                if info is not None:
                    cur_paca = info.get("current_paca")
                    if isinstance(cur_paca, int) and cur_paca > 1:
                        prev_cap = info.get("max_safe_paca")
                        new_cap = cur_paca - 1
                        info["max_safe_paca"] = new_cap if prev_cap is None else min(prev_cap, new_cap)
                    consec = int(info.get("consecutive_timeouts", 0) or 0) + 1
                    info["consecutive_timeouts"] = consec
                    timeout_penalty = self.args.timeout * (1.15 + 0.20 * (consec - 1))
                    prev_t = (info.get("training_time") or 0.0) + (
                        info.get("client_eval_time") or 0.0
                    )
                    if prev_t < timeout_penalty:
                        info["training_time"] = timeout_penalty
                        info["client_eval_time"] = 0.0
                        info["comm_time"] = 0.0
                        info["server_processing_time"] = 0.0
            cancel = prepare_frame(round_message("cancel", round_id))
            for client_id in missing:
                senders[client_id].send(cancel)
        return updates, started

    @staticmethod
    def valid_update_metadata(update):
        return (
            isinstance(update, (tuple, list)) and len(update) == 7 and isinstance(update[0], dict)
            and type(update[1]) is int and update[1] > 0
            and type(update[2]) is int and update[2] in (0, 1)
            and all(type(value) in (int, float) and math.isfinite(value) for value in update[3:])
        )

    def round_model_state(self):
        if self.args.model == "clip":
            return get_trainable_state_dict(self.global_model)
        if self.args.model == "slm":
            return self._slm_trainable_state()
        if self.args.model == "lfm":
            return self._lfm_trainable_state()
        if self.args.model == "d1":
            return self._d1_trainable_state()
        return self.global_state.copy()

    def publish_round_model(self, round_id, model_version, updates, inbox, senders):
        self._last_round_evals = {}
        accepted_set = set(updates)
        needs_result_model = (round_id == self.args.rounds) or self._fixed_round_reuses_result(round_id + 1)
        if not needs_result_model:
            frame = prepare_frame(round_message(
                "result", round_id, version=model_version, model=None, accepted=sorted(updates),
            ))
            for sender in senders.values():
                sender.send(frame)
            self.record_model_sent(0.0, len(frame) * len(senders))
        else:
            state = {key: tensor.cpu() for key, tensor in self.round_model_state().items()}
            size_before = (len(pickle.dumps(state)) + 4) / (1024 * 1024)
            if self.args.delta_coding:
                use_pld = bool(getattr(self.args, "pld", False))
                for client_id, sender in senders.items():
                    previous = self.previous_sent_state.get(client_id)
                    if previous is not None:
                        encoded_state, reference = lhdq_encode(
                            state, previous, return_reference=True
                        )
                    else:
                        encoded_state = state
                        reference = {key: tensor.clone() for key, tensor in state.items()}
                    self.previous_sent_state[client_id] = (
                        {**(previous or {}), **reference} if use_pld else reference
                    )
                    frame = prepare_frame(round_message(
                        "result", round_id, version=model_version,
                        model=encoded_state, accepted=sorted(updates),
                    ))
                    sender.send(frame)
                    self.record_model_sent(size_before, len(frame))
            else:
                encoded_state = quantization(state)
                frame = prepare_frame(round_message(
                    "result", round_id, version=model_version,
                    model=encoded_state, accepted=sorted(updates),
                ))
                for sender in senders.values():
                    sender.send(frame)
                self.record_model_sent(size_before * len(senders), len(frame) * len(senders))

        pending = set(senders)
        deadline = time.monotonic() + CONTROL_TIMEOUT
        while pending:
            incoming = inbox.get(deadline, pending)
            if incoming is None:
                break
            received, client_id, message, _ = incoming
            if is_round_message(message, "applied") and message["round"] == round_id and message.get("version") == model_version:
                pending.discard(client_id)
                eval_acc = message.get("eval_acc")
                eval_loss = message.get("eval_loss")
                eval_samples = message.get("eval_samples")
                if (
                    type(eval_acc) in (int, float)
                    and math.isfinite(eval_acc)
                    and type(eval_loss) in (int, float)
                    and math.isfinite(eval_loss)
                    and type(eval_samples) is int
                    and eval_samples > 0
                ):
                    self._last_round_evals[client_id] = (
                        float(eval_acc),
                        float(eval_loss),
                        int(eval_samples),
                    )
                    if client_id not in accepted_set and client_id in self.clients_info:
                        self.clients_info[client_id]["acc_history"].append(float(eval_acc))
                        self.clients_info[client_id]["last_loss"] = float(eval_loss)
                logger.info("Round %s: client %s applied v%s t=%.6f", round_id, client_id, model_version, received)
            elif is_round_message(message, "update"):
                logger.warning(
                    "Round %s: discarded late/duplicate update from client %s for round %s t=%.6f",
                    round_id, client_id, message["round"], received,
                )
        if pending:
            logger.warning("Round %s: clients without result confirmation: %s", round_id, sorted(pending))

    def run_server(self, times):
        logger.info("=== Federated Learning Server ===")
        logger.info(f"Host: {self.args.host}:{self.args.port}")
        logger.info(f"Dataset: {self.args.dataset}")
        logger.info(f"Clients per round: {self.args.clients_per_round}")
        logger.info(f"Total rounds: {self.args.rounds}")
        if getattr(self.args, "adaptive_paca", False) or getattr(self.args, "pld", False):
            if getattr(self.args, "no_layer_quorum", False):
                logger.info("Agregação heterogênea por camada: none (--no-layer-quorum)")
            else:
                mode = getattr(self.args, "layer_agg_mode", "anchored")
                logger.info(f"Agregação heterogênea por camada: {mode}")
        eff_sora_freq = self._resolve_sora_prune_freq()
        if eff_sora_freq > 0:
            sora_thr = float(getattr(self.args, "sora_threshold", 1e-4))
            sora_min_r = int(getattr(self.args, "min_rank", 2))
            logger.info(
                f"Poda iterativa SoRA: freq={eff_sora_freq}, threshold={sora_thr:.6g}, "
                f"min_rank={sora_min_r} (última rodada bloqueada)"
            )
        logger.info("=======================================")
        
        if self.args.timeout is not None:
            self.time_threshold = self.args.timeout
        elif self.args.model in ['slm', 'lfm', 'd1']:
            self.time_threshold = 600.0
        elif self.args.model == 'clip':
            self.time_threshold = 180.0
        else:
            self.time_threshold = 60.0
        
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((self.args.host, self.args.port))
            s.listen(self.args.max_clients)
            
            logger.info(f"Server listening on {self.args.host}:{self.args.port}")
            logger.info(f"Waiting for {self.args.clients_per_round} clients to connect...")
            
            clientsid = []
            self.client_data = {index: None for index in range(1, self.args.clients_per_round + 1)}
            
            while len(self.client_connections) < self.args.clients_per_round:
                conn, addr = s.accept()
                idx, rate = recv_data(conn)
                logger.info(f"Client idx: {idx}") 
                clientsid.append(idx)
                
                self.clients_info[idx] = {
                    'active': True,
                    'socket_lock': threading.Lock(),
                    'training_time': None, 
                    'bandwidth': None, 
                    'original_model_size': None, 
                    'pruning_rate': None,
                    'data_size': None,
                    'last_flops': None,
                    'last_params': None,
                    'dataset_size': 1.0,
                    'current_paca': self.args.paca,  # PaCA atual do cliente (dinâmico)
                    'current_rank': self.args.rank,  # Rank atual do cliente (dinâmico)
                    'paca_before_change': None,
                    'paca_acc_at_reduction': None,
                    'last_paca_reduction_round': -999,
                    'rank_before_change': None,
                    'rank_acc_at_reduction': None,
                    'last_rank_reduction_round': -999,
                    'acc_history': [],
                }
                
                logger.info(f"Client {len(self.client_connections) + 1} connected: {addr}")
                self.client_idx.append(idx)
                self.client_connections.append(conn)
                self.client_addresses.append(addr)
            
            logger.info(f"All {self.args.clients_per_round} clients connected. Starting training...")
            
            inbox = RoundInbox() if self.args.timeout is not None else None
            senders = {}
            model_version = 0
            if inbox is not None:
                for client_id, conn in zip(clientsid, self.client_connections, strict=True):
                    conn.settimeout(CONTROL_TIMEOUT)
                    senders[client_id] = RoundSender(conn, client_id)
                    threading.Thread(target=inbox.receive, args=(conn, client_id), daemon=True).start()

            for round_num in range(self.args.rounds):
                if inbox is None:
                    time.sleep(5)
                self.bit = []
                logger.info(f"\n--- Round {round_num + 1}/{self.args.rounds} ---")
                
                round_id = round_num + 1
                round_pruning_time = 0.0
                sent_before, received_before = self.sended_ammount[-1], self.received_ammount[-1]
                self.current_round_state = self.round_model_state()
                self.size_before_cache = {}
                if inbox is not None:
                    updates, init_time = self.collect_fixed_round(round_id, model_version, inbox, senders)
                    contributing_ids = sorted(updates)
                    client_updates = [updates[cid][0] for cid in contributing_ids]
                    client_weights = [updates[cid][1] for cid in contributing_ids]
                    client_accuracies = [updates[cid][2] for cid in contributing_ids]
                    client_losses = [updates[cid][3] for cid in contributing_ids]
                    round_duration = time.monotonic() - init_time
                else:
                    client_updates, client_weights = [], []
                    client_accuracies, client_losses = [], []
                    contributing_ids = []
                    self.current_server_round = round_id
                    round_closed_event = threading.Event()
                    round_cancel_event = threading.Event()
                    completed_clients = set()
                    active_round_threads = []
                    for i, conn in enumerate(self.client_connections):
                        cid = clientsid[i]
                        if not self.clients_info[cid].get('active', True):
                            continue
                        t = threading.Thread(
                            target=self.handle_client,
                            daemon=True,
                            args=(
                                conn,
                                client_updates,
                                client_weights,
                                round_num + 1,
                                cid,
                                client_accuracies,
                                client_losses,
                                round_closed_event,
                                round_cancel_event,
                                completed_clients,
                                contributing_ids,
                            ),
                        )
                        t.start()
                        active_round_threads.append((cid, conn, t))

                    init_time = time.time()
                    for _, _, t in active_round_threads:
                        remaining_time = max(0.0, self.time_threshold - (time.time() - init_time))
                        t.join(timeout=remaining_time)

                    # Fecha a janela de agregação desta rodada (bloqueia updates tardios)
                    with self.lock:
                        round_closed_event.set()

                    round_duration = time.time() - init_time

                if round_num <= 2 or client_updates:
                    self.set_threshold()
                    
                self.round_time.append(round_duration)
                
                logger.info(f"Round {round_num + 1} duration: {round_duration:.2f} seconds")
                logger.debug(f"Client updates length: {len(client_updates)}")
                
                if client_updates:
                    logger.info(
                        "Round %s: Aggregating %s updates clients=%s t=%.6f",
                        round_id, len(client_updates), sorted(contributing_ids), time.monotonic(),
                    )
                    self.aggregated_clients.append(len(client_updates))
                    
                    # Garantir acesso seguro no momento de ler os updates!
                    with self.lock:
                        safe_client_updates = list(client_updates)
                        safe_client_weights = list(client_weights)
                    
                    aggregated_state = self.aggregate_models(
                        safe_client_updates, self.global_state, safe_client_weights, contributing_ids,
                    )
                    
                    if self._should_run_sora_prune(round_id):
                        aggregated_state, sora_prune_time = self._apply_sora_pruning(
                            aggregated_state, round_id
                        )
                        round_pruning_time += sora_prune_time
                        if self.args.model not in ("d1", "lfm") and not self.qlora:
                            self.global_model = resize_model_to_pruned(
                                self.global_model, aggregated_state
                            )
                    
                    with self.lock:
                        self.global_state = aggregated_state
                        if self.args.model == 'd1':
                            from lora_d1.d1_setup import set_d1_state_dict
                            set_d1_state_dict(self.global_model, self.global_state)
                        elif self.args.model == 'lfm':
                            from lora_lfm.lfm_setup import set_lfm_state_dict
                            set_lfm_state_dict(self.global_model, self.global_state)
                        elif self.qlora:
                            set_qlora_state_dict(self.global_model, self.global_state)
                        else:
                            self.global_model.load_state_dict(self.global_state, strict=False)
                    
                    if inbox is not None:
                        model_version += 1
                        self.publish_round_model(round_id, model_version, contributing_ids, inbox, senders)

                    if self.args.model in ['slm', 'lfm', 'd1']:
                        # Avaliação Federada Justa: média ponderada por eval_samples sobre TODOS os clientes
                        all_evals = getattr(self, "_last_round_evals", None) if inbox is not None else None
                        if all_evals:
                            tot_eval_samples = sum(n for _, _, n in all_evals.values())
                            final_accuracy = (
                                sum(acc * n for acc, _, n in all_evals.values()) / tot_eval_samples
                                if tot_eval_samples > 0
                                else 0.0
                            )
                            final_loss = (
                                sum(loss_v * n for _, loss_v, n in all_evals.values()) / tot_eval_samples
                                if tot_eval_samples > 0
                                else 0.0
                            )
                            self.rs_test_acc.append(final_accuracy)
                            self.rs_test_loss.append(final_loss)
                            logger.info(
                                f"Round {round_num + 1}: Unbiased Federated Weighted Test Acc "
                                f"(all {len(all_evals)}/{len(senders)} clients): {final_accuracy:.2f}% | Loss: {final_loss:.4f}"
                            )
                        else:
                            # Avaliação Federada Canônica: Média ponderada reportada pelos clientes
                            if client_accuracies and safe_client_weights and len(client_accuracies) == len(safe_client_weights):
                                tot_weight = sum(safe_client_weights)
                                final_accuracy = sum(w * a for w, a in zip(safe_client_weights, client_accuracies)) / tot_weight if tot_weight > 0 else 0.0
                                final_loss = sum(w * l for w, l in zip(safe_client_weights, client_losses)) / tot_weight if tot_weight > 0 else 0.0
                            elif client_accuracies:
                                final_accuracy = sum(client_accuracies) / len(client_accuracies)
                                final_loss = sum(client_losses) / len(client_losses) if client_losses else 0.0
                            else:
                                final_accuracy, final_loss = 0.0, 0.0
                            self.rs_test_acc.append(final_accuracy)
                            self.rs_test_loss.append(final_loss)
                            logger.info(f"Round {round_num + 1}: Federated Weighted Test Acc (from clients): {final_accuracy:.2f}% | Loss: {final_loss:.4f}")
                    elif self.test_loader is not None or self.client_idx:
                        try:
                            total_correct_weight = 0.0
                            total_loss_weight = 0.0
                            total_samples = 0
                            eval_clients = self.client_idx if self.client_idx else ([self.args.test_client_idx] if self.args.test_client_idx is not None else [0])
                            for i in eval_clients:
                                if i not in self.test_loaders_cache:
                                    self.test_loaders_cache[i] = self.load_test_data(self.args.dataset, i, self.args.batch_size)
                                client_loader = self.test_loaders_cache[i]
                                if client_loader is not None:
                                    accuracy, avg_loss = evaluate_model(self.global_model, client_loader)
                                    n_samples = len(client_loader.dataset)
                                    total_correct_weight += accuracy * n_samples
                                    total_loss_weight += avg_loss * n_samples
                                    total_samples += n_samples
                            
                            final_accuracy = total_correct_weight / total_samples if total_samples > 0 else 0.0
                            final_loss = total_loss_weight / total_samples if total_samples > 0 else 0.0
                            self.rs_test_acc.append(final_accuracy)
                            self.rs_test_loss.append(final_loss)
                            logger.info(f"Round {round_num + 1}: Test Acc: {final_accuracy:.2f}% | Loss: {final_loss:.4f}")
                        except Exception as e:
                            logger.exception(f"Round {round_num + 1}: Erro durante avaliação global no servidor: {e}")
                            if client_accuracies:
                                fallback_acc = sum(client_accuracies) / len(client_accuracies)
                                fallback_loss = sum(client_losses) / len(client_losses) if client_losses else 0.0
                                self.rs_test_acc.append(fallback_acc)
                                self.rs_test_loss.append(fallback_loss)
                                logger.warning(f"Round {round_num + 1}: Usando fallback de acurácia reportada pelos clientes: {fallback_acc:.2f}%")
                            else:
                                self.rs_test_acc.append(0.0)
                                self.rs_test_loss.append(0.0)
                    else:
                        logger.info(f"Round {round_num + 1}: Model aggregated (no test data)")
                    
                    # Acurácia auxiliar (média simples dos clientes) — usada pelo PaCA/Rank adaptativo
                    all_evals = getattr(self, "_last_round_evals", None) if inbox is not None else None
                    if self.args.model in ['slm', 'lfm', 'd1'] and all_evals:
                        aux_simple_avg = sum(acc for acc, _, _ in all_evals.values()) / len(all_evals)
                        self.rs_aux_simple_avg_acc.append(aux_simple_avg)
                        logger.info(
                            f"Round {round_num + 1}: Aux Simple Avg Acc (all {len(all_evals)} clients): {aux_simple_avg:.2f}%"
                        )
                    elif client_accuracies:
                        aux_simple_avg = sum(client_accuracies) / len(client_accuracies)
                        self.rs_aux_simple_avg_acc.append(aux_simple_avg)
                        logger.info(f"Round {round_num + 1}: Aux Simple Avg Acc (from clients): {aux_simple_avg:.2f}%")
                    else:
                        self.rs_aux_simple_avg_acc.append(0.0)
                    
                    size_trainable_mb, num_trainable_params = get_trainable_size_and_params(self.global_model)
                    logger.info(f'Size Trainable Adapters: {size_trainable_mb:.2f} MB | Trainable Params: {num_trainable_params:,}')
                    self.model_size_per_round.append(size_trainable_mb)
                    self.trainable_params_per_round.append(num_trainable_params)
                    
                    if inbox is None:
                        # Cancela e limpa qualquer thread de cliente bloqueada no socket
                        self._cleanup_pending_round_threads(
                            round_num + 1, active_round_threads, round_cancel_event
                        )

                        successful_notifications = 0
                        for cid, conn, _ in active_round_threads:
                            if (
                                cid not in completed_clients
                                or not self.clients_info[cid].get('active', True)
                            ):
                                continue
                            try:
                                if self.args.model in ['slm', 'lfm', 'd1']:
                                    send_data(conn, "end")
                                else:
                                    conn.send('end'.encode('utf-8'))
                                successful_notifications += 1
                            except (OSError, BrokenPipeError, ConnectionResetError) as e:
                                logger.error(f"Error notifying client {cid}: {e}")
                                self._deactivate_client(cid, conn, shutdown=False)

                        logger.info(
                            f"Round {round_num + 1}: Notified {successful_notifications} clients."
                        )
                elif inbox is not None:
                    logger.warning("Round %s: no valid updates, retaining v%s", round_id, model_version)
                    self.aggregated_clients.append(0)
                    self.publish_round_model(round_id, model_version, contributing_ids, inbox, senders)
                    all_evals = getattr(self, "_last_round_evals", None)
                    if self.args.model in ['slm', 'lfm', 'd1'] and all_evals:
                        tot_eval_samples = sum(n for _, _, n in all_evals.values())
                        final_accuracy = (
                            sum(acc * n for acc, _, n in all_evals.values()) / tot_eval_samples
                            if tot_eval_samples > 0
                            else float("nan")
                        )
                        final_loss = (
                            sum(loss_v * n for _, loss_v, n in all_evals.values()) / tot_eval_samples
                            if tot_eval_samples > 0
                            else float("nan")
                        )
                        aux_simple_avg = sum(acc for acc, _, _ in all_evals.values()) / len(all_evals)
                        self.rs_test_acc.append(final_accuracy)
                        self.rs_test_loss.append(final_loss)
                        self.rs_aux_simple_avg_acc.append(aux_simple_avg)
                        logger.info(
                            f"Round {round_num + 1}: Unbiased Federated Weighted Test Acc "
                            f"(0 updates, {len(all_evals)}/{len(senders)} evals): {final_accuracy:.2f}%"
                        )
                    else:
                        self.rs_test_acc.append(self.rs_test_acc[-1] if self.rs_test_acc else float("nan"))
                        self.rs_test_loss.append(self.rs_test_loss[-1] if self.rs_test_loss else float("nan"))
                        self.rs_aux_simple_avg_acc.append(0.0)
                    size, params = get_trainable_size_and_params(self.global_model)
                    self.model_size_per_round.append(size)
                    self.trainable_params_per_round.append(params)
                else:
                    logger.warning("Round %s: nenhuma atualização recebida.", round_id)
                    self._cleanup_pending_round_threads(
                        round_id, active_round_threads, round_cancel_event, log_timeout=False,
                    )
                    if not any(info.get('active', True) for info in self.clients_info.values()):
                        logger.error("Nenhum cliente ativo restante. Encerrando treinamento.")
                        break

                if client_updates or inbox is not None:
                    use_pld = getattr(self.args, 'pld', False)
                    use_adaptive_paca = getattr(self.args, 'adaptive_paca', False)
                    sorted_cids = sorted(self.clients_info.keys())
                    paca_budget_list = [
                        self.clients_info[cid].get('current_paca', self.args.paca)
                        for cid in sorted_cids
                    ]
                    pld_active_list = [
                        self.clients_info[cid].get(
                            "last_pld_layers",
                            self.clients_info[cid].get("current_paca", self.args.paca),
                        )
                        for cid in sorted_cids
                    ]
                    recorded_paca = (
                        pld_active_list if (use_pld and not use_adaptive_paca) else paca_budget_list
                    )
                    self.rs_client_paca.append(recorded_paca)
                    if use_adaptive_paca and paca_budget_list:
                        paca_counts = {p: paca_budget_list.count(p) for p in sorted(set(paca_budget_list))}
                        avg_paca = sum(paca_budget_list) / len(paca_budget_list)
                        logger.info(
                            f"Round {round_num + 1}: PaCA budget distribution: {paca_counts} "
                            f"(min={min(paca_budget_list)}, max={max(paca_budget_list)}, avg={avg_paca:.1f})"
                        )
                    if use_pld and pld_active_list:
                        pld_counts = {p: pld_active_list.count(p) for p in sorted(set(pld_active_list))}
                        avg_pld = sum(pld_active_list) / len(pld_active_list)
                        logger.info(
                            f"Round {round_num + 1}: PLD active layers distribution: {pld_counts} "
                            f"(min={min(pld_active_list)}, max={max(pld_active_list)}, avg={avg_pld:.1f})"
                        )
                    
                    rank_list = [self.clients_info[cid].get('current_rank', self.args.rank) for cid in sorted(self.clients_info.keys())]
                    self.rs_client_rank.append(rank_list)
                    if getattr(self.args, 'adaptive_rank', False) and rank_list:
                        rank_counts = {r: rank_list.count(r) for r in sorted(set(rank_list))}
                        logger.info(f"Round {round_num + 1}: Rank distribution: {rank_counts} (min={min(rank_list)}, max={max(rank_list)}, avg={sum(rank_list)/len(rank_list):.1f})")
                    
                    # Índice de Capacidade γ^c por cliente
                    gamma_list = [self.clients_info[cid].get('capacity_index', 1.0) for cid in sorted(self.clients_info.keys())]
                    self.rs_client_gamma.append(gamma_list)
                    if gamma_list:
                        logger.info(f"Round {round_num + 1}: γ distribution: min={min(gamma_list):.3f}, max={max(gamma_list):.3f}, avg={sum(gamma_list)/len(gamma_list):.3f}")
                    
                    for field, history in (
                        ("training_time", self.rs_client_training_time),
                        ("comm_time", self.rs_client_comm_time),
                        ("client_eval_time", self.rs_client_eval_time),
                        ("server_processing_time", self.rs_server_processing_time),
                    ):
                        history.append([
                            float(self.clients_info[cid].get(field) or 0.0)
                            if cid in contributing_ids else float("nan")
                            for cid in sorted(self.clients_info)
                        ])
                    self.server_pruning_time.append(round_pruning_time)
                    self.total_transmitted_per_round.append(
                        self.sended_ammount[-1] - sent_before
                        + self.received_ammount[-1] - received_before
                    )

            for sender in senders.values():
                sender.close()

            logger.info(f"\nTraining completed after {self.args.rounds} rounds!")
            
            # Tratamento tolerante para fechamento residual dos soquetes TCP 
            for conn in self.client_connections:
                try:
                    conn.close()
                except OSError as e:
                    logger.debug(f"Socket close exception (safe to ignore): {e}")
            logger.info("All client connections closed.")
            
        if self.args.save_model:
            logger.info("Salvando adaptadores e gates treinados...")
            save_path = Path(self.args.save_model)
            save_path.parent.mkdir(parents=True, exist_ok=True)

            if self.args.model == 'clip':
                # Salva APENAS o LoRA/SoRA e a Head de classificação para economizar espaço
                weights_to_save = get_trainable_state_dict(self.global_model)
            elif self.args.model == 'slm':
                weights_to_save = self._slm_trainable_state()
            elif self.args.model == 'lfm':
                weights_to_save = self._lfm_trainable_state()
            elif self.args.model == 'd1':
                weights_to_save = self._d1_trainable_state()
            else:
                weights_to_save = self.global_model.state_dict()

            torch.save(weights_to_save, save_path)
            logger.info(f"Modelo salvo com sucesso em: {save_path}")
            
        self.save_results(times)

def parse_args():
    parser = argparse.ArgumentParser(description='Federated Learning Server')
    parser.add_argument('--host', type=str, default='0.0.0.0')
    parser.add_argument('--port', type=int, default=9000)
    parser.add_argument('--clients-per-round', type=int, default=8)
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--timeout', type=float, help='Prazo fixo de coleta por rodada, em segundos')
    parser.add_argument('--dataset', type=str, default='Cifar10')
    parser.add_argument(
        '--dataset-dir',
        type=Path,
        default=None,
        help='Diretório com config.json, train/ e test/; mantém o nome lógico do dataset',
    )
    parser.add_argument('--seed', type=int, default=42, help='Semente aleatória do servidor')
    parser.add_argument('--test-client-idx', type=int, default=0)
    parser.add_argument('--in-features', type=int, default=3)
    parser.add_argument('--num-classes', type=int, default=100)
    parser.add_argument('--dim', type=int, default=1600)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--max-clients', type=int, default=10)
    parser.add_argument('--prune', type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda", "mps"])
    parser.add_argument('--pm', type=str, default='OPALA', choices=['OPALA', 'SNIP', 'NISP'])
    parser.add_argument('-did', "--device_id", type=str, default="0")
    parser.add_argument('--experiments', type=int, default=1)
    parser.add_argument('--model', type=str, default="cnn", choices=["cnn", "clip", "slm", "lfm", "d1"])
    parser.add_argument('--config', type=str, default="lora_clip/train_config.yml")
    parser.add_argument('--prune-freq', type=int, default=0)
    
    parser.add_argument('--save-model', type=str, default=None, help='Caminho para salvar os pesos treinados (.pt)')
    parser.add_argument('--load-model', type=str, default=None, help='Caminho para carregar pesos pré-treinados (.pt)')
    
    parser.add_argument('--run-id', type=int, default=1, help='ID da simulação atual')
    parser.add_argument('--exp-name', type=str, default='default_exp', help='Nome da sessão')
    parser.add_argument('--timestamp', type=str, default='', help='Timestamp para diferenciar rodadas de simulação')
    parser.add_argument('--strategy', type=str, default='lora', choices=['lora', 'adalora', 'sora_with_schedule', 'sora_no_schedule'])
    parser.add_argument('--rank', type=int, default=8, help='Rank para o SoRA/LoRA')
    parser.add_argument('--paca', type=int, default=12, help='Número de camadas do modelo base para injetar adaptadores (PaCA)')
    parser.add_argument('--adaptive-paca', action='store_true', help='Ativa PaCA dinâmico: servidor ajusta automaticamente o número de camadas por cliente baseado em latência')
    parser.add_argument(
        '--layer-agg-mode',
        type=str,
        default='anchored',
        choices=['anchored', 'quorum', 'none'],
        help=(
            "Modo de agregação heterogênea por camada sob PaCA/PLD: "
            "anchored (FedAvg ancorado no global, Δ=0 para camadas congeladas/ausentes), "
            "quorum (quórum binário 50%/35%) ou none (média simples sobre quem enviou)"
        ),
    )
    parser.add_argument(
        '--no-layer-quorum',
        action='store_true',
        help='Alias legado para --layer-agg-mode none (desativa quórum/ancoragem)',
    )
    parser.add_argument('--adaptive-paca-min', type=int, default=2, help='Número mínimo de camadas que o PaCA adaptativo pode alcançar (default: 2)')
    parser.add_argument('--annealing-ratio', type=float, default=0.82, help='Fração de rodadas a partir da qual congela busca e poda estrutural (default: 0.82)')
    parser.add_argument('--adaptive-rank', action='store_true', help='Ativa rank adaptativo: servidor ajusta automaticamente o rank por cliente baseado em γ^c')
    parser.add_argument('--adaptive-rank-min', type=int, default=4, help='Rank mínimo para o rank adaptativo (default: 4)')
    parser.add_argument('--adaptive-rank-max', type=int, default=8, help='Rank máximo para o rank adaptativo')
    parser.add_argument('--min-rank', type=int, default=2, help='Rank mínimo permitido por módulo SoRA durante poda iterativa')
    parser.add_argument('--sora-prune', action='store_true', help='Ativa poda iterativa de rank do SoRA (independente do --prune CNN)')
    parser.add_argument(
        '--sora-threshold',
        type=float,
        default=1e-4,
        help=(
            'Limiar |gate| <= threshold para poda estrutural SoRA '
            '(default: 1e-4, fiel ao SoRA original)'
        ),
    )
    parser.add_argument('--delta-coding', action='store_true', help='Ativa LHDQ (Low Huffman-coded Delta Quantization) em vez de int8')
    parser.add_argument('--adaptive-paca-cooldown', type=int, default=2, help='Número de rodadas de cooldown entre reduções consecutivas de PaCA (default: 2)')
    parser.add_argument('--adaptive-rank-cooldown', type=int, default=3, help='Número de rodadas de cooldown para reduções de Rank (default: 3)')
    parser.add_argument('--allow-rank-upscale', action='store_true', default=True, help='Permite subida de rank quando condições melhoram ou para reversão de pânico (default: True)')
    parser.add_argument('--gamma-delta', type=float, default=0.5, help='Expoente de sensibilidade da acurácia no índice de capacidade γ (default: 0.5)')
    parser.add_argument('--plateau-phi-min', type=float, default=0.45, help='Piso mínimo de capacidade no platô (default: 0.45)')
    parser.add_argument('--plateau-decay-rate', type=float, default=0.025, help='Taxa de decaimento por rodada no platô (default: 0.025)')
    parser.add_argument('--qlora', action='store_true', help='Ativa QLoRA/QSoRA (slm/lfm/d1 com lora ou sora_*): backbone 4-bit NF4, agrega só adaptadores 16 bits')
    parser.add_argument(
        '--pld',
        action='store_true',
        help='Ativa Progressive Layer Dropping (Zhang & He, NeurIPS 2020)',
    )
    parser.add_argument(
        '--pld-theta',
        type=float,
        default=0.5,
        help='Taxa limite de retenção θ_bar ∈ (0, 1] no PLD (default: 0.5)',
    )
    parser.add_argument(
        '--pld-mode',
        type=str,
        default='round',
        choices=['round', 'batch'],
        help='Modo de sorteio PLD: round ou batch (default: round)',
    )
    parser.add_argument(
        '--pld-direction',
        type=str,
        default='top_drop',
        choices=['top_drop', 'bottom_drop', 'uniform'],
        help='Direção do drop por profundidade no PLD (default: top_drop)',
    )
    parser.add_argument(
        '--pld-decay',
        type=float,
        default=5.0,
        help='Constante de decaimento temporal γ_pld = decay / rounds (default: 5.0)',
    )
    args = parser.parse_args()
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error('--timeout deve ser positivo e finito (segundos).')
    return args

def main():
    import random
    import numpy as np

    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Configuração inteligente de device: MPS > CUDA > CPU
    if args.device == "mps":
        if torch.backends.mps.is_available():
            logger.info("Using Metal Performance Shaders (MPS) for MacBook GPU acceleration.")
        else:
            logger.warning("MPS is not available. Falling back to CUDA if available, otherwise CPU.")
            if torch.cuda.is_available():
                args.device = "cuda"
            else:
                args.device = "cpu"
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            logger.warning("CUDA is not available. Checking for MPS...")
            if torch.backends.mps.is_available():
                logger.info("Falling back to Metal Performance Shaders (MPS).")
                args.device = "mps"
            else:
                logger.warning("CUDA and MPS not available. Using CPU.")
                args.device = "cpu"
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id
    
    logger.info(f"Device set to: {args.device}")
    
    for i in range(args.experiments):
        logger.info(f"\n=== Iniciando Experimento {i+1}/{args.experiments} ===")
        server = FederatedLearningServer(args)
        server.run_server(i)

if __name__ == '__main__':
    main()
