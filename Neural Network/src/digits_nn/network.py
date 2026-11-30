#Rede neural totalmente conectada, treinada com gradiente descendente."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass
class TrainingHistory:
    #Métricas registradas ao fim de cada época."""

    loss: list[float]
    validation_accuracy: list[float]


class NeuralNetwork:
    #Classificador 64→hidden→classes com ReLU e softmax."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int, seed: int = 42):
        if min(input_size, hidden_size, output_size) <= 0:
            raise ValueError("As dimensões da rede devem ser positivas.")

        rng = np.random.default_rng(seed)
        self.w1 = rng.standard_normal((input_size, hidden_size)) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros((1, hidden_size), dtype=np.float64)
        self.w2 = rng.standard_normal((hidden_size, output_size)) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros((1, output_size), dtype=np.float64)

    @staticmethod
    def _softmax(logits: FloatArray) -> FloatArray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_values = np.exp(shifted)
        return exp_values / np.sum(exp_values, axis=1, keepdims=True)

    def _forward(self, x: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        hidden_pre_activation = x @ self.w1 + self.b1
        hidden = np.maximum(0.0, hidden_pre_activation)
        probabilities = self._softmax(hidden @ self.w2 + self.b2)
        return hidden_pre_activation, hidden, probabilities

    def predict_proba(self, x: FloatArray) -> FloatArray:
        #Retorna uma probabilidade por classe para cada amostra."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.w1.shape[0]:
            raise ValueError(f"Esperava uma matriz com {self.w1.shape[0]} atributos por amostra.")
        return self._forward(x)[2]

    def predict(self, x: FloatArray) -> NDArray[np.int64]:
        #Retorna a classe mais provável para cada amostra."""
        return np.argmax(self.predict_proba(x), axis=1)

    def fit(
        self,
        x_train: FloatArray,
        y_train: NDArray[np.int64],
        x_validation: FloatArray,
        y_validation: NDArray[np.int64],
        *,
        epochs: int = 80,
        batch_size: int = 32,
        learning_rate: float = 0.05,
        patience: int = 12,
        seed: int = 42,
    ) -> TrainingHistory:
        #Treina a rede e restaura os melhores pesos pela acurácia de validação 
        x_train = np.asarray(x_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.int64)
        x_validation = np.asarray(x_validation, dtype=np.float64)
        y_validation = np.asarray(y_validation, dtype=np.int64)
        if len(x_train) != len(y_train) or len(x_validation) != len(y_validation):
            raise ValueError("Cada amostra precisa ter exatamente um rótulo.")
        if epochs <= 0 or batch_size <= 0 or learning_rate <= 0 or patience <= 0:
            raise ValueError("Épocas, lote, taxa de aprendizado e paciência devem ser positivos.")

        rng = np.random.default_rng(seed)
        history = TrainingHistory(loss=[], validation_accuracy=[])
        best_accuracy = -1.0
        best_weights = self._weights_copy()
        epochs_without_improvement = 0
        n_samples = len(x_train)

        for epoch in range(epochs):
            order = rng.permutation(n_samples)
            epoch_loss = 0.0

            for start in range(0, n_samples, batch_size):
                indices = order[start : start + batch_size]
                x_batch = x_train[indices]
                y_batch = y_train[indices]
                hidden_pre, hidden, probabilities = self._forward(x_batch)
                batch_rows = np.arange(len(indices))
                loss = -np.mean(np.log(np.clip(probabilities[batch_rows, y_batch], 1e-12, 1.0)))
                epoch_loss += loss * len(indices)

                # Gradiente da entropia cruzada com softmax.
                d_logits = probabilities.copy()
                d_logits[batch_rows, y_batch] -= 1.0
                d_logits /= len(indices)
                grad_w2 = hidden.T @ d_logits
                grad_b2 = np.sum(d_logits, axis=0, keepdims=True)
                d_hidden = d_logits @ self.w2.T
                d_hidden[hidden_pre <= 0] = 0.0
                grad_w1 = x_batch.T @ d_hidden
                grad_b1 = np.sum(d_hidden, axis=0, keepdims=True)

                self.w2 -= learning_rate * grad_w2
                self.b2 -= learning_rate * grad_b2
                self.w1 -= learning_rate * grad_w1
                self.b1 -= learning_rate * grad_b1

            validation_accuracy = float(np.mean(self.predict(x_validation) == y_validation))
            history.loss.append(epoch_loss / n_samples)
            history.validation_accuracy.append(validation_accuracy)
            print(
                f"Época {epoch + 1:03d}/{epochs} | "
                f"perda: {history.loss[-1]:.4f} | "
                f"acurácia validação: {validation_accuracy:.2%}"
            )

            if validation_accuracy > best_accuracy:
                best_accuracy = validation_accuracy
                best_weights = self._weights_copy()
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    print("Parada antecipada: a validação não melhorou.")
                    break

        self._restore_weights(best_weights)
        return history

    def _weights_copy(self) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        return tuple(array.copy() for array in (self.w1, self.b1, self.w2, self.b2))  # type: ignore[return-value]

    def _restore_weights(self, weights: tuple[FloatArray, FloatArray, FloatArray, FloatArray]) -> None:
        self.w1, self.b1, self.w2, self.b2 = (array.copy() for array in weights)

    def save(self, path: str) -> None:
        #Salva os parâmetros em NPZ sem serialização de objetos Python."""
        np.savez_compressed(path, w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2)

    @classmethod
    def load(cls, path: str) -> "NeuralNetwork":
        #Carrega os parâmetros de um arquivo NPZ."""
        with np.load(path, allow_pickle=False) as saved:
            w1, b1, w2, b2 = (saved[name] for name in ("w1", "b1", "w2", "b2"))
        if w1.ndim != 2 or w2.ndim != 2 or b1.shape != (1, w1.shape[1]) or b2.shape != (1, w2.shape[1]):
            raise ValueError("O arquivo do modelo contém parâmetros com formatos inválidos.")
        model = cls(w1.shape[0], w1.shape[1], w2.shape[1])
        model.w1, model.b1, model.w2, model.b2 = w1, b1, w2, b2
        return model
