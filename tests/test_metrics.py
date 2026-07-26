import numpy as np

from src.metrics import attack_success_rate, calculate_metrics


def test_attack_success_only_counts_originally_correct():
    labels = np.array([0, 1, 2, 3])
    clean = np.array([0, 1, 9, 3])
    adversarial = np.array([9, 1, 2, 8])
    assert attack_success_rate(labels, clean, adversarial) == 2 / 3


def test_metrics_values():
    labels = np.array([0, 1])
    clean = np.array([0, 1])
    adversarial = np.array([1, 1])
    metrics = calculate_metrics(
        labels, clean, adversarial,
        np.array([0.9, 0.8]), np.array([0.7, 0.6]), 0.5,
    )
    assert metrics.clean_accuracy == 1.0
    assert metrics.adversarial_accuracy == 0.5
    assert metrics.attack_success_rate == 0.5
    assert metrics.accuracy_drop == 0.5
