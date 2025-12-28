import torch

from _00_pytorch_fundamentals.linear_regression import LinearRegression
from _00_pytorch_fundamentals.plotter import plot_predictions

if __name__ == "__main__":
    print(torch.backends.mps.is_available())

    weight = 0.7
    bias = 0.3

    start = 0
    end = 1
    step = 0.02
    X = torch.arange(start, end, step).unsqueeze(dim=1)

    Y = weight * X + bias
    print(X[:10], Y[:10])

    train_split = int(0.8 * len(X))

    X_train, Y_train = X[:train_split], Y[:train_split]
    X_test, Y_test = X[train_split:], Y[train_split:]

    print(len(X_train), len(X_test), len(Y_train), len(Y_test))

    plot_predictions(X_train, Y_train, X_test, Y_test)

    torch.manual_seed(42)
    model_0 = LinearRegression()
    model_0.inference(X_train, Y_train, X_test, Y_test)
    model_0.training_loop(X_train, Y_train, X_test, Y_test)

    print("\nAnd the original values for weights and bias are:")
    print(f"weights: {weight}, bias: {bias}")

    model_0.evaluation_loop(X_train, Y_train, X_test, Y_test)

    model_0.inference(X_train, Y_train, X_test, Y_test)
