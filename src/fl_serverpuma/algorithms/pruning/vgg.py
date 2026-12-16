# Responsabilidade: Seleciona e compacta canais VGG preservando BatchNorm e índices globais.

import math

import torch
from torch import nn

from fl_serverpuma.models.vgg import VGG


@torch.no_grad()
def select_vgg_channels(model, pruning_rate):
    """Seleciona por norma L2; preserva ao menos uma saída e todas as classes.

    Retorna índices globais por eixo de cada tensor do state_dict. A seleção usa
    os pesos completos; empates mantêm a ordem original. Não altera o modelo.
    """
    if not isinstance(model, VGG):
        raise TypeError("A seleção de canais requer VGG")
    if not math.isfinite(pruning_rate) or not 0 <= pruning_rate <= 1:
        raise ValueError("pruning_rate deve estar entre 0 e 1")
    indices = {}
    previous = list(range(model.features[0].in_channels))
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            size = module.weight.shape[0]
            if name == 'classifier.4':
                kept = list(range(size))
            else:
                count = max(1, size - round(size * pruning_rate))
                scores = module.weight.detach().float().flatten(1).norm(dim=1)
                kept = scores.argsort(descending=True, stable=True)[:count].sort().values.tolist()
            indices[f'{name}.weight'] = [kept, previous]
            if module.bias is not None:
                indices[f'{name}.bias'] = [kept]
            previous = kept
        elif isinstance(module, nn.BatchNorm2d):
            for suffix in ('weight', 'bias', 'running_mean', 'running_var'):
                indices[f'{name}.{suffix}'] = [previous]
            indices[f'{name}.num_batches_tracked'] = []
    return indices


@torch.no_grad()
def slice_vgg_state(state, indices):
    """Extrai os tensores compactos segundo índices globais, sem modificar a origem."""
    if state.keys() != indices.keys():
        raise ValueError("Índices VGG não cobrem exatamente o state_dict")
    compact = {}
    for key, tensor in state.items():
        axes = indices[key]
        if len(axes) > tensor.ndim:
            raise ValueError(f"Número de eixos inválido: {key}")
        selected = tensor
        for axis, positions in enumerate(axes):
            if (not positions or any(type(i) is not int for i in positions)
                    or positions != sorted(set(positions))
                    or positions[0] < 0 or positions[-1] >= tensor.shape[axis]):
                raise ValueError(f"Índices inválidos: {key}, eixo {axis}")
            index = torch.tensor(positions, device=tensor.device, dtype=torch.long)
            selected = selected.index_select(axis, index)
        compact[key] = selected.clone()
    return compact


@torch.no_grad()
def compact_vgg(model, indices):
    """Compacta uma VGG em memória antes de criar o otimizador; preserva sua identidade.

    Parâmetros, buffers, dtype, dispositivo e requires_grad são preservados. O mesmo
    plano não deve ser aplicado duas vezes: seus índices referem-se ao modelo global.
    """
    if not isinstance(model, VGG):
        raise TypeError("A compactação requer VGG")
    state = slice_vgg_state(model.state_dict(), indices)
    if state['classifier.4.weight'].shape[0] != model.classifier[4].out_features:
        raise ValueError("A poda VGG não pode remover classes")
    for name, parameter in model.named_parameters():
        parameter.data = state[name]
        parameter.grad = None
    for name, buffer in model.named_buffers():
        buffer.data = state[name]
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            module.out_channels, module.in_channels = module.weight.shape[:2]
        elif isinstance(module, nn.Linear):
            module.out_features, module.in_features = module.weight.shape
        elif isinstance(module, nn.BatchNorm2d):
            module.num_features = module.weight.numel()
    return model
