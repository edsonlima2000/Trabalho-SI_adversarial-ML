import torch

from src.fgsm import fgsm_attack, generate_adversarial
from src.model import FashionCNN


def test_fgsm_respects_epsilon_and_pixel_range():
    images = torch.full((2, 1, 28, 28), 0.5)
    gradients = torch.cat((torch.ones_like(images[:1]), -torch.ones_like(images[:1])))
    result = fgsm_attack(images, gradients, 0.15)
    assert torch.all(result >= 0)
    assert torch.all(result <= 1)
    assert torch.max(torch.abs(result - images)).item() <= 0.150001


def test_generate_adversarial_shape_and_detached_result():
    model = FashionCNN()
    images = torch.rand(2, 1, 28, 28)
    labels = torch.tensor([0, 1])
    result = generate_adversarial(model, images, labels, 0.15)
    assert result.shape == images.shape
    assert not result.requires_grad
