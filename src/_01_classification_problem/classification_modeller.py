import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split

from _01_classification_problem.circle_model import CircleModelV0
from _01_classification_problem.circle_model_v1 import CircleModelV1
from _01_classification_problem.circle_model_v2 import CircleModelV2


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


class ClassificationModeller:
    def __init__(self):
        super().__init__()
        self.device = get_device()
        self.sample = 1000

    def make_data(self):
        X,y = make_circles(self.sample,noise=0.03, random_state=42)
        return X,y

    def execute(self):
        X,y = self.make_data()
        print(f"X: {X[:10]}, Y: {y[:10]}" )
        print(f"X shape: {X.shape}, Y shape: {y.shape}" )
        circles = pd.DataFrame({"X1":X[:,0], "X2":X[:,1],"Label": y})
        print(circles.head(10))
        print(circles.Label.value_counts())
        plt.scatter(x=X[:,0], y=X[:,1], c=y, cmap=plt.cm.RdYlBu)
        plt.show()

        X = torch.from_numpy(X).type(torch.float)
        y = torch.from_numpy(y).type(torch.float)

        print(f"X: {X[:5]}, Y: {y[:5]}" )

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


        print(f"X_train: {len(X_train)}, X_test: {len(X_test)}, y_train: {len(y_train)}, y_test: {len(y_test)}" )


        circle_model = CircleModelV2().to(self.device)

        print(circle_model)

        # Make predictions with the model
        untrained_preds = circle_model(X_test.to(self.device))
        print(f"Length of predictions: {len(untrained_preds)}, Shape: {untrained_preds.shape}")
        print(f"Length of test samples: {len(y_test)}, Shape: {y_test.shape}")
        print(f"\nFirst 10 predictions:\n{untrained_preds[:10]}")
        print(f"\nFirst 10 test labels:\n{y_test[:10]}")

        # ============================================
        # PyTorch Loss Functions & Optimizers Reference
        # ============================================

        # ------------------------------------------------
        # Optimizers
        # ------------------------------------------------

        # Stochastic Gradient Descent (SGD) Optimizer
        # Problem type:
        #   - Classification
        #   - Regression
        #   - Many other optimization problems
        # PyTorch usage:
        #   torch.optim.SGD()
        #
        # Example:
        # optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

        # Adam Optimizer
        # Problem type:
        #   - Classification
        #   - Regression
        #   - Many other optimization problems
        # PyTorch usage:
        #   torch.optim.Adam()
        #
        # Example:
        # optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        # ------------------------------------------------
        # Loss Functions
        # ------------------------------------------------

        # Binary Cross Entropy Loss (Binary Classification)
        # PyTorch provides TWO implementations:
        #
        # 1. torch.nn.BCELoss()
        #    - Measures binary cross entropy between target (labels) and input (predicted probabilities)
        #    - Requires the model output to already be passed through a Sigmoid activation
        #
        # 2. torch.nn.BCEWithLogitsLoss()  ✅ Recommended
        #    - Combines nn.Sigmoid + BCELoss in a single, numerically stable operation
        #    - Expects raw logits as input (no Sigmoid in the model)
        #    - Documentation states this approach is more numerically stable than
        #      using nn.Sigmoid followed by BCELoss separately
        #
        # General guidance:
        #   - Use BCEWithLogitsLoss() in most cases (simpler + more stable)
        #   - It helps prevent issues like vanishing gradients and floating-point underflow
        #
        # Advanced usage:
        #   - You may intentionally separate nn.Sigmoid and BCELoss when:
        #       * You need access to probability outputs during training
        #       * You want custom thresholding, logging, or intermediate loss manipulation
        #       * You are experimenting with non-standard training flows
        #
        # Example (recommended):
        # criterion = torch.nn.BCEWithLogitsLoss()
        #
        # Example (advanced / manual control):
        # model_output = torch.sigmoid(logits)
        # criterion = torch.nn.BCELoss()

        # Cross Entropy Loss
        # Problem type:
        #   - Multi-class classification
        # PyTorch usage:
        #   torch.nn.CrossEntropyLoss()
        #
        # Notes:
        #   - Expects raw logits (NO softmax applied)
        #   - Target should be class indices (not one-hot encoded)
        #
        # Example:
        # criterion = torch.nn.CrossEntropyLoss()

        # Mean Absolute Error (MAE) / L1 Loss
        # Problem type:
        #   - Regression
        # PyTorch usage:
        #   torch.nn.L1Loss()
        #
        # Example:
        # criterion = torch.nn.L1Loss()

        # Mean Squared Error (MSE) / L2 Loss
        # Problem type:
        #   - Regression
        # PyTorch usage:
        #   torch.nn.MSELoss()
        #
        # Example:
        # criterion = torch.nn.MSELoss()


        loss_fn = circle_model.get_loss_fn()
        optimizer = circle_model.get_optimizer(lr=0.1)

        # Going from raw model outputs to predicted labels (logits -> prediction probabilities -> prediction labels)
        y_logits = circle_model(X_test.to(self.device))[:5]
        # what our model is outputing above when it takes in the input data ( X_test in the code) are often
        # referred to as logits.
        print(f"frist 5 outputs of the forward pass on the test data: {y_logits}")
        y_pred_probs = torch.sigmoid(y_logits)
        # If y_pred_probs >= 0.5, y=1 (class 1)
        # If y_pred_probs < 0.5, y=0 (class 0)
        print(f"prediction probabilities: {y_pred_probs}")
        y_preds = torch.round(y_pred_probs)
        print(f"the predicted labels (round the prediction probabilities): {y_preds}")

        # In full
        y_pred_labels = torch.round(torch.sigmoid(circle_model(X_test.to(self.device))[:5]))
        # Check for equality
        print(torch.eq(y_preds.squeeze(), y_pred_labels.squeeze()))
        # Get rid of extra dimension
        print(f"Get rid of extra dimension: {y_preds.squeeze()}")
        #  Now it looks like our model's predictions are in the same form as our truth labels
        print(f"truth labels: {y_test[:5]}")

        X_train, y_train = X_train.to(self.device), y_train.to(self.device)
        X_test, y_test = X_test.to(self.device), y_test.to(self.device)

        circle_model.training_loop(X_train, X_test, y_train, y_test, optimizer, loss_fn)

        # circle_model_2 = CircleModelV2().to(self.device)
        # optimizer = circle_model_2.get_optimizer(lr=0.1)
        # loss_fn = circle_model_2.get_loss_fn()
        # circle_model_2.training_loop(X_train, X_test, y_train, y_test, optimizer, loss_fn,prev_model=circle_model)
