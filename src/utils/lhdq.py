"""
LHDQ — Low Huffman-coded Delta Quantization
=============================================
Comprime atualizações de modelo para Aprendizado Federado usando:
1. Delta Quantization: transmite ΔP = P_t − P_{t-1} em vez dos pesos brutos.
2. 3-Level Quantization: mapeia ΔP para {−1, 0, +1} usando limites estatísticos.
3. Huffman Bit-Packing: codifica os 3 símbolos em ~1.67 bits/parâmetro.

Uso:
    from utils.lhdq import lhdq_encode, lhdq_decode

    encoded = lhdq_encode(current_state, previous_state)
    recovered = lhdq_decode(encoded, previous_state)
"""

import logging
import math

import numpy as np
import torch

logger = logging.getLogger(__name__)

# ─── Códigos de Huffman para 3 símbolos equiprováveis ────────────────────────
# Símbolo  | Código | Bits
# ---------|--------|-----
#   0      |   1    |  1
#  -1      |  01    |  2
#  +1      |  00    |  2
# Média teórica: (1/3)*1 + (1/3)*2 + (1/3)*2 = 5/3 ≈ 1.67 bits/param
#
# Mapeamento interno: -1 → 0,  0 → 1,  +1 → 2
HUFFMAN_CODES = {
    1: (0b1, 1),    # símbolo 0  → '1'    (1 bit)
    0: (0b01, 2),   # símbolo -1 → '01'   (2 bits)
    2: (0b00, 2),   # símbolo +1 → '00'   (2 bits)
}

# Tabela de decodificação (prefixo → símbolo)
# Lemos bit a bit: se o primeiro bit é 1 → símbolo 0
# Se o primeiro bit é 0, lemos o próximo: 1 → símbolo -1, 0 → símbolo +1
DECODE_FIRST_BIT_IS_1 = 1   # → símbolo 0
DECODE_SECOND_BIT_IS_1 = 0  # → símbolo -1
DECODE_SECOND_BIT_IS_0 = 2  # → símbolo +1

# Tensores minúsculos ou gates do SoRA são enviados em raw para preservar zeros exatos.
LHDQ_MIN_ELEMENTS = 64


def _should_send_raw(key: str, tensor: torch.Tensor) -> bool:
    """Evita quantização ternária lossy em tensores minúsculos ou gates do SoRA."""
    return tensor.numel() <= LHDQ_MIN_ELEMENTS or key == "gate" or key.endswith(".gate")


def _huffman_pack(symbols: np.ndarray) -> tuple:
    """
    Empacota um array de símbolos {0, 1, 2} em bytes usando Huffman.
    Implementação 100% vetorizada com Numpy para máxima performance.
    
    Returns:
        (packed_bytes: bytes, total_bits: int)
    """
    # Define os tamanhos: símbolo 1 usa 1 bit, os demais usam 2 bits
    lens = np.full(symbols.shape, 2, dtype=np.int32)
    lens[symbols == 1] = 1
    
    total_bits = int(lens.sum())
    
    # Aloca um array de bits preenchido com zeros
    bits = np.zeros(total_bits, dtype=np.uint8)
    
    # Calcula os índices iniciais de cada símbolo no array flat
    starts = np.empty_like(lens)
    starts[0] = 0
    np.cumsum(lens[:-1], out=starts[1:])
    
    # O primeiro bit é 1 para sym==1, e 0 para os demais
    bits[starts] = (symbols == 1)
    
    # O segundo bit só existe para símbolos != 1
    mask_2bits = (symbols != 1)
    starts_2bits = starts[mask_2bits]
    
    # Símbolo 0 vira '01' (segundo bit = 1)
    # Símbolo 2 vira '00' (segundo bit = 0)
    bits[starts_2bits + 1] = (symbols[mask_2bits] == 0)
    
    # O np.packbits agrupa os bits em bytes MSB e faz padding do último byte com zeros
    packed_bytes = np.packbits(bits).tobytes()
    return packed_bytes, total_bits


def _huffman_unpack(packed_bytes: bytes, total_bits: int, n_elements: int) -> np.ndarray:
    """
    Desempacota bytes Huffman de volta para um array de símbolos {0, 1, 2}.

    Implementação 100% vetorizada em NumPy (libera o GIL e é bit-a-bit idêntica):
    no código {'1'→1, '01'→0, '00'→2}, todo bit '1' encerra um símbolo e
    reinicia o estado do autômato para 0; logo o estado s(i) ∈ {0, 1} ao entrar
    no bit i é a paridade da quantidade de '0's consecutivos imediatamente antes de i.
    """
    if n_elements <= 0:
        return np.empty(0, dtype=np.int8)
    if not n_elements <= total_bits <= 2 * n_elements:
        raise ValueError("Comprimento Huffman incompatível com o número de símbolos.")
    if len(packed_bytes) != (total_bits + 7) // 8:
        raise ValueError("Fluxo Huffman truncado ou excedente.")

    bits = np.unpackbits(np.frombuffer(packed_bytes, dtype=np.uint8))[:total_bits]
    idx = np.arange(total_bits, dtype=np.int32)
    last_one = np.maximum.accumulate(np.where(bits == 1, idx, -1))

    s = np.empty(total_bits, dtype=np.int8)
    s[0] = 0
    if total_bits > 1:
        s[1:] = (idx[1:] - 1 - last_one[:-1]) & 1

    end_mask = (s == 1) | (bits == 1)
    b_end = bits[end_mask]
    s_end = s[end_mask]
    symbols = np.where(
        b_end == 0,
        DECODE_SECOND_BIT_IS_0,
        DECODE_FIRST_BIT_IS_1 - s_end,
    ).astype(np.int8)
    if not end_mask[-1]:
        raise ValueError("Símbolo Huffman incompleto.")
    if symbols.size != n_elements:
        raise ValueError("Quantidade de símbolos Huffman incompatível.")
    return symbols


def _quantize_delta_3level(delta: torch.Tensor) -> tuple:
    """
    Quantiza um tensor delta em 3 níveis baseado em percentis reais (quantiles),
    centrado em mu para evitar inversão de sinal quando mu != 0.

    Returns:
        (symbols, mu, sigma) — o passo de reconstrução é recalculado pelo receptor.
    """
    delta_flat = delta.float().flatten()

    mu = delta_flat.mean().item()
    if not math.isfinite(mu):
        mu = 0.0
    sigma = delta_flat.std().item() if delta_flat.numel() > 1 else 0.0

    if not math.isfinite(sigma) or sigma < 1e-10:
        n = delta_flat.numel()
        symbols = np.ones(n, dtype=np.int8)
        return symbols, mu, 0.0

    # Usa percentis reais para definir os limites de cada terço
    probs = torch.tensor([1.0 / 3.0, 2.0 / 3.0], device=delta_flat.device)
    quantiles = torch.quantile(delta_flat, probs)
    lower_bound = quantiles[0].item()
    upper_bound = quantiles[1].item()

    if lower_bound < upper_bound:
        low_mask = delta_flat < lower_bound
        if not low_mask.any():
            low_mask = delta_flat <= lower_bound
        high_mask = delta_flat > upper_bound
        if not high_mask.any():
            high_mask = delta_flat >= upper_bound
        high_mask = high_mask & ~low_mask
    else:
        low_mask = delta_flat < lower_bound
        high_mask = delta_flat > upper_bound

    # Computa símbolos diretamente na GPU (muito mais rápido e transfere 4x menos dados)
    symbols_pt = torch.ones_like(delta_flat, dtype=torch.uint8)
    symbols_pt[low_mask] = 0
    symbols_pt[high_mask] = 2

    # Transfere apenas o array uint8 final para a CPU
    symbols = symbols_pt.cpu().numpy()

    return symbols, mu, sigma


def _compute_step(sigma: float) -> float:
    """
    Calcula o passo não-negativo de reconstrução em torno de mu:
        step = 0.88 * max(sigma, 0.0) * sqrt(2)

    Garante monotonicidade (mu - step <= mu <= mu + step) mesmo quando mu < 0.
    """
    return 0.88 * max(float(sigma), 0.0) * math.sqrt(2)


def _compute_p_delta(mu: float, sigma: float) -> float:
    """
    Calcula o nível superior (mu + step) conforme a parametrização LHDQ.
    Mantido por compatibilidade; a reconstrução usa _compute_step(sigma).
    """
    return float(mu) + _compute_step(sigma)


def _dequantize_3level(
    symbols: np.ndarray, mu: float, sigma: float, shape: tuple, device, dtype
) -> torch.Tensor:
    """
    Reconstrói o tensor delta a partir dos símbolos quantizados centrados em mu.

    Mapeamento: 0 → mu - step,  1 → mu,  2 → mu + step (com step >= 0).
    """
    step = _compute_step(sigma)
    mu_val = float(mu)

    # Transfere os símbolos para a GPU antes de mapear
    symbols_pt = torch.from_numpy(symbols).to(device=device)

    # Reconstrói em float32 para preservar precisão antes do cast final para dtype
    delta_values = torch.full((len(symbols),), mu_val, device=device, dtype=torch.float32)
    if step > 0.0:
        delta_values[symbols_pt == 0] = mu_val - step
        delta_values[symbols_pt == 2] = mu_val + step

    return delta_values.to(dtype=dtype).reshape(shape)


def lhdq_encode(
    current_state: dict,
    previous_state: dict,
    *,
    return_reference: bool = False,
) -> dict | tuple[dict, dict]:
    """
    Codifica a diferença entre o estado atual e o anterior usando LHDQ.

    Args:
        current_state: state_dict atual (pesos float)
        previous_state: state_dict da rodada anterior (pesos float)
        return_reference: quando True, retorna também o estado reconstruído
            diretamente a partir de `symbols` sem precisar chamar lhdq_decode().

    Returns:
        dict codificado (ou tupla `(encoded, reference)` quando `return_reference=True`) com
        a estrutura:
        {
            '__lhdq__': True,  # flag de identificação
            'keys': {
                'layer_name': {
                    'packed': bytes,      # bitstream Huffman
                    'total_bits': int,
                    'n_elements': int,
                    'shape': tuple,
                    'mu': float,          # quantizado em float16
                    'sigma': float,       # quantizado em float16
                    'dtype': torch.dtype,
                    'device': str,
                }
            }
        }
    """
    encoded = {'__lhdq__': True, 'keys': {}}
    reference = {} if return_reference else None

    total_original_bytes = 0
    total_compressed_bytes = 0
    total_quantized_elements = 0

    for key in current_state:
        current_val = current_state[key]

        if not isinstance(current_val, torch.Tensor):
            # Valores não-tensoriais (ex: contadores) são passados diretamente
            encoded['keys'][key] = {'raw': current_val}
            if reference is not None:
                reference[key] = current_val
            continue

        prev_val = previous_state.get(key)

        if (
            prev_val is None
            or prev_val.shape != current_val.shape
            or _should_send_raw(key, current_val)
        ):
            # Chave nova, shape alterado, tensor minúsculo ou gate SoRA → fallback raw
            encoded['keys'][key] = {'raw': current_val.clone()}
            if reference is not None:
                reference[key] = current_val.clone()
            continue

        # Calcula o delta
        delta = current_val.float() - prev_val.float().to(current_val.device)

        # Quantiza em 3 níveis
        symbols, mu, sigma = _quantize_delta_3level(delta)

        # Quantiza μ e σ em float16 conforme a literatura (16 bits cada)
        mu_f16 = torch.tensor(mu, dtype=torch.float16).item()
        sigma_f16 = max(0.0, float(torch.tensor(sigma, dtype=torch.float16).item()))

        # Empacota com Huffman
        packed_bytes, total_bits = _huffman_pack(symbols)

        # Estatísticas de compressão
        original_bytes = current_val.numel() * current_val.element_size()
        compressed_bytes = len(packed_bytes) + 4  # +4 bytes para mu/sigma (2 × float16)
        total_original_bytes += original_bytes
        total_compressed_bytes += compressed_bytes
        total_quantized_elements += current_val.numel()

        encoded['keys'][key] = {
            'packed': packed_bytes,
            'total_bits': total_bits,
            'n_elements': current_val.numel(),
            'shape': tuple(current_val.shape),
            'mu': mu_f16,
            'sigma': sigma_f16,
            'dtype': current_val.dtype,
            'device': str(current_val.device),
        }
        if reference is not None:
            reconstructed_delta = _dequantize_3level(
                symbols,
                mu_f16,
                sigma_f16,
                tuple(current_val.shape),
                prev_val.device,
                prev_val.dtype,
            )
            reference[key] = prev_val + reconstructed_delta

    if total_original_bytes > 0:
        ratio = total_compressed_bytes / total_original_bytes
        bpp = (total_compressed_bytes * 8) / max(1, total_quantized_elements)
        logger.info(
            f"LHDQ encode: {total_original_bytes/1024/1024:.2f} MB → "
            f"{total_compressed_bytes/1024/1024:.2f} MB "
            f"(ratio={ratio:.3f}, ~{bpp:.2f} bits/param)"
        )

    return (encoded, reference) if return_reference else encoded


def lhdq_decode(encoded_state: dict, previous_state: dict) -> dict:
    """
    Decodifica um estado LHDQ de volta para um state_dict de tensores.
    
    Args:
        encoded_state: dicionário produzido por lhdq_encode()
        previous_state: state_dict da rodada anterior (mesmos pesos usados no encode)
    
    Returns:
        state_dict reconstruído com tensores float
    """
    decoded = {}
    
    for key, entry in encoded_state['keys'].items():
        # Valores raw (não-tensoriais ou fallback)
        if 'raw' in entry:
            decoded[key] = entry['raw']
            continue
        
        # Desempacota Huffman
        symbols = _huffman_unpack(
            entry['packed'], 
            entry['total_bits'], 
            entry['n_elements']
        )
        
        # Determina o device correto: prefere o do previous_state
        prev_val = previous_state.get(key)
        if prev_val is not None:
            device = prev_val.device
            dtype = prev_val.dtype
        else:
            device = torch.device(entry.get('device', 'cpu'))
            dtype = entry.get('dtype', torch.float32)
        
        # Reconstrói o delta (p_delta é recalculado a partir de μ e σ)
        reconstructed_delta = _dequantize_3level(
            symbols, 
            entry['mu'], 
            entry['sigma'], 
            entry['shape'],
            device,
            dtype
        )
        
        # Soma ao estado anterior para recuperar P_t
        if prev_val is not None:
            decoded[key] = prev_val.to(dtype=dtype) + reconstructed_delta
        else:
            decoded[key] = reconstructed_delta
    
    return decoded


def is_lhdq_encoded(state: dict) -> bool:
    """Verifica se um state_dict é um payload LHDQ codificado."""
    return isinstance(state, dict) and state.get('__lhdq__', False)
