import argparse

from .config import ADVERSARIAL_MODEL_PATH, SETTINGS
from .training import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina a CNN com FGSM 50/50.")
    parser.add_argument("--epochs", type=int, default=SETTINGS.epochs)
    parser.add_argument("--limit-train", type=int)
    args = parser.parse_args()
    train(True, ADVERSARIAL_MODEL_PATH, args.epochs, args.limit_train)


if __name__ == "__main__":
    main()
