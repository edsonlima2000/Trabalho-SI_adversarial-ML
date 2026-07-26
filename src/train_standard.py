import argparse

from .config import SETTINGS, STANDARD_MODEL_PATH
from .training import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina a CNN padrão.")
    parser.add_argument("--epochs", type=int, default=SETTINGS.epochs)
    parser.add_argument("--limit-train", type=int)
    args = parser.parse_args()
    train(False, STANDARD_MODEL_PATH, args.epochs, args.limit_train)


if __name__ == "__main__":
    main()
