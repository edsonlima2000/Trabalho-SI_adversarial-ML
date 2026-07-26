from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from .config import CLASS_NAMES


def save_comparison_chart(metrics: pd.DataFrame, output_path: Path) -> None:
    plot_data = metrics.set_index("model")[
        ["clean_accuracy", "adversarial_accuracy", "attack_success_rate"]
    ]
    ax = plot_data.plot(kind="bar", figsize=(9, 5), ylim=(0, 1), rot=0)
    ax.set_ylabel("Proporção")
    ax.set_title("Desempenho limpo e sob ataque FGSM (ε=0,15)")
    ax.legend(["Acurácia limpa", "Acurácia adversarial", "Sucesso do ataque"])
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_examples(
    originals: torch.Tensor,
    adversarials: torch.Tensor,
    labels: torch.Tensor,
    clean_predictions: torch.Tensor,
    adversarial_predictions: torch.Tensor,
    output_path: Path,
    count: int = 5,
) -> None:
    count = min(count, originals.size(0))
    fig, axes = plt.subplots(3, count, figsize=(2.4 * count, 6.5))
    if count == 1:
        axes = axes.reshape(3, 1)
    for i in range(count):
        original = originals[i, 0].cpu().numpy()
        adversarial = adversarials[i, 0].cpu().numpy()
        perturbation = adversarial - original
        axes[0, i].imshow(original, cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(
            f"Real: {CLASS_NAMES[labels[i]]}\nPred.: {CLASS_NAMES[clean_predictions[i]]}"
        )
        axes[1, i].imshow(perturbation, cmap="seismic", vmin=-0.15, vmax=0.15)
        axes[1, i].set_title("Perturbação")
        axes[2, i].imshow(adversarial, cmap="gray", vmin=0, vmax=1)
        axes[2, i].set_title(f"FGSM: {CLASS_NAMES[adversarial_predictions[i]]}")
        for row in range(3):
            axes[row, i].axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
