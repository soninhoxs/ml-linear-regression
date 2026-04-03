from __future__ import annotations

from pathlib import Path
from typing import Callable, Tuple

import math
import numpy as np
import matplotlib.pyplot as plt


ArrayLike = np.ndarray


def load_training_data() -> Tuple[ArrayLike, ArrayLike]:
    """
    Carrega os dados APENAS de ./data/ex1data1.txt
    """
    data_path = Path(__file__).resolve().parent / "data" / "ex1data1.txt"

    if not data_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {data_path}")

    data = np.loadtxt(data_path, delimiter=",")

    if data.size == 0:
        raise ValueError(f"O arquivo está vazio: {data_path}")

    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError(f"Formato inválido em {data_path}. Esperado: 2 colunas.")

    return data[:, 0], data[:, 1]


def compute_cost(x: ArrayLike, y: ArrayLike, w: float, b: float) -> float:
    """
    Calcula o custo da regressão linear:
    J(w,b) = (1 / 2m) * soma((f_wb(x_i) - y_i)^2)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.shape != y.shape:
        raise ValueError("x e y precisam ter o mesmo shape.")

    m = x.shape[0]
    predictions = w * x + b
    errors = predictions - y
    total_cost = np.sum(errors ** 2) / (2 * m)
    return float(total_cost)


def compute_gradient(x: ArrayLike, y: ArrayLike, w: float, b: float) -> Tuple[float, float]:
    """
    Calcula os gradientes em relação a w e b.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.shape != y.shape:
        raise ValueError("x e y precisam ter o mesmo shape.")

    m = x.shape[0]
    errors = (w * x + b) - y

    dj_dw = np.dot(errors, x) / m
    dj_db = np.sum(errors) / m

    return float(dj_dw), float(dj_db)


def gradient_descent(
    x: ArrayLike,
    y: ArrayLike,
    w_in: float,
    b_in: float,
    cost_function: Callable[[ArrayLike, ArrayLike, float, float], float],
    gradient_function: Callable[[ArrayLike, ArrayLike, float, float], Tuple[float, float]],
    alpha: float,
    num_iters: int,
) -> Tuple[float, float, list[float], list[float]]:
    """
    Executa gradient descent batch.
    """
    if num_iters <= 0:
        raise ValueError("num_iters deve ser maior que 0.")
    if alpha <= 0:
        raise ValueError("alpha deve ser maior que 0.")

    J_history: list[float] = []
    w_history: list[float] = []

    w = float(w_in)
    b = float(b_in)

    log_interval = max(1, math.ceil(num_iters / 10))

    for i in range(num_iters):
        dj_dw, dj_db = gradient_function(x, y, w, b)

        w -= alpha * dj_dw
        b -= alpha * dj_db

        cost = cost_function(x, y, w, b)
        J_history.append(cost)

        if i % log_interval == 0 or i == num_iters - 1:
            w_history.append(w)
            print(f"Iteração {i:4d} | custo = {cost:10.4f} | w = {w:8.4f} | b = {b:8.4f}")

    return w, b, J_history, w_history


def predict(x: ArrayLike | float, w: float, b: float) -> ArrayLike | float:
    """
    Faz previsão usando y = wx + b
    """
    x_array = np.asarray(x, dtype=float)
    predictions = w * x_array + b

    if np.isscalar(x):
        return float(predictions)

    return predictions


def plot_data_and_fit(x: ArrayLike, y: ArrayLike, w: float, b: float) -> None:
    """
    Plota os dados e a reta ajustada.
    """
    predicted = predict(x, w, b)

    plt.figure(figsize=(8, 5))
    plt.scatter(x, y, marker="x", label="Dados de treino")
    plt.plot(x, predicted, label="Regressão linear")
    plt.title("Profits vs. Population per city")
    plt.xlabel("Population of City in 10,000s")
    plt.ylabel("Profit in $10,000")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_cost_history(cost_history: list[float]) -> None:
    """
    Plota a evolução do custo.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(cost_history)
    plt.title("Evolução do custo")
    plt.xlabel("Iteração")
    plt.ylabel("Custo")
    plt.tight_layout()
    plt.show()


def main() -> None:
    x_train, y_train = load_training_data()

    print("Tipo de x_train:", type(x_train))
    print("Primeiros 5 elementos de x_train:\n", x_train[:5])
    print("Tipo de y_train:", type(y_train))
    print("Primeiros 5 elementos de y_train:\n", y_train[:5])
    print("Shape de x_train:", x_train.shape)
    print("Shape de y_train:", y_train.shape)
    print("Número de exemplos (m):", len(x_train))

    initial_w = 2.0
    initial_b = 1.0
    cost = compute_cost(x_train, y_train, initial_w, initial_b)
    print(f"Custo inicial com w={initial_w} e b={initial_b}: {cost:.3f}")

    dj_dw, dj_db = compute_gradient(x_train, y_train, 0.0, 0.0)
    print(f"Gradiente inicial com w=0 e b=0: dj_dw={dj_dw:.3f}, dj_db={dj_db:.3f}")

    iterations = 1500
    alpha = 0.01

    w, b, cost_history, _ = gradient_descent(
        x_train,
        y_train,
        w_in=0.0,
        b_in=0.0,
        cost_function=compute_cost,
        gradient_function=compute_gradient,
        alpha=alpha,
        num_iters=iterations,
    )

    print(f"\nParâmetros finais encontrados: w={w:.4f}, b={b:.4f}")

    predict1 = predict(3.5, w, b)
    predict2 = predict(7.0, w, b)

    print(f"Para população = 35.000, lucro previsto = ${predict1 * 10000:.2f}")
    print(f"Para população = 70.000, lucro previsto = ${predict2 * 10000:.2f}")

    plot_data_and_fit(x_train, y_train, w, b)
    plot_cost_history(cost_history)


if __name__ == "__main__":
    main()