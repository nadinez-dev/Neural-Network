#"""CLI para treinar e avaliar a rede no conjunto de dígitos do scikit-learn."""

from __future__ import annotations

import argparse
from pathlib import Path

from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from network import NeuralNetwork


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina uma rede neural NumPy para reconhecer dígitos.")
    parser.add_argument("--epochs", type=int, default=80, help="Número máximo de épocas (padrão: 80).")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória para reproduzir o treino.")
    parser.add_argument("--output", type=Path, default=Path("models/digits_model.npz"), help="Caminho do modelo salvo.")
    args = parser.parse_args()

    digits = load_digits()
    x = digits.data.astype("float64") / 16.0
    y = digits.target.astype("int64")
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=args.seed, stratify=y
    )
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_train, y_train, test_size=0.15, random_state=args.seed, stratify=y_train
    )

    model = NeuralNetwork(input_size=64, hidden_size=64, output_size=10, seed=args.seed)
    model.fit(
        x_train,
        y_train,
        x_validation,
        y_validation,
        epochs=args.epochs,
        seed=args.seed,
    )

    predictions = model.predict(x_test)
    print(f"\nAcurácia no teste: {accuracy_score(y_test, predictions):.2%}\n")
    print(classification_report(y_test, predictions, digits=3, zero_division=0))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.output))
    print(f"Modelo salvo em: {args.output}")


if __name__ == "__main__":
    main()
