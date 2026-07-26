import torch
from torch import nn


def fgsm_attack(
    images: torch.Tensor,
    gradients: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Aplica x_adv = clip(x + epsilon * sign(grad), 0, 1)."""
    if epsilon < 0:
        raise ValueError("epsilon não pode ser negativo")
    return torch.clamp(images + epsilon * gradients.sign(), 0.0, 1.0).detach()


def generate_adversarial(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    criterion: nn.Module | None = None,
) -> torch.Tensor:
    """Gera exemplos FGSM white-box sem acumular gradientes nos parâmetros."""
    criterion = criterion or nn.CrossEntropyLoss()
    was_training = model.training
    model.eval()
    inputs = images.detach().clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    loss = criterion(model(inputs), labels)
    gradient = torch.autograd.grad(loss, inputs)[0]
    adversarial = fgsm_attack(inputs.detach(), gradient.detach(), epsilon)
    model.train(was_training)
    return adversarial
