import torch

from src.model import FashionCNN


def test_model_output_shape():
    model = FashionCNN()
    output = model(torch.rand(4, 1, 28, 28))
    assert output.shape == (4, 10)


def test_model_has_expected_convolutions():
    model = FashionCNN()
    convolutions = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    assert [(m.in_channels, m.out_channels, m.kernel_size) for m in convolutions] == [
        (1, 32, (3, 3)),
        (32, 64, (3, 3)),
    ]
