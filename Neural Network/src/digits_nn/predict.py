#"""CLI para experimentar previsões do modelo em exemplos do conjunto de dígitos."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits

from network import NeuralNetwork


def main() -> None:
    parser = argparse.ArgumentParser(description="Mostra uma previsão do modelo em um dígito de exemplo.")
    parser.add_argument("--model", type=Path, default=Path("models/digits_model.npz"), help="Arquivo NPZ do modelo.")
    parser.add_argument("--index", type=int, default=0, help="Índice do exemplo no conjunto digits (0 a 1796).")
    args = parser.parse_args()

    if not args.model.exists():
        parser.error(f"Modelo não encontrado: {args.model}. Execute primeiro: python -m digits_nn.train")

    digits = load_digits()
    if not 0 <= args.index < len(digits.data):
        parser.error(f"O índice deve estar entre 0 e {len(digits.data) - 1}.")

    model = NeuralNetwork.load(str(args.model))
    image = digits.images[args.index]
    probabilities = model.predict_proba((image.reshape(1, -1) / 16.0).astype(np.float64))[0]
    prediction = int(np.argmax(probabilities))

    print("\n".join("".join("██" if value >= 8 else "▓▓" if value >= 4 else "··" if value > 0 else "  " for value in row) for row in image))
    print(f"\nRótulo real: {digits.target[args.index]}")
    print(f"Previsão: {prediction} ({probabilities[prediction]:.1%} de confiança)")
    top_classes = np.argsort(probabilities)[::-1][:3]
    print("Top 3: " + ", ".join(f"{digit}: {probabilities[digit]:.1%}" for digit in top_classes))


if __name__ == "__main__":
    main()
