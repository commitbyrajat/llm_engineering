import torch
from torch import nn

from _00_pytorch_fundamentals.model_io import ModelIO
from _00_pytorch_fundamentals.plotter import plot_losses, plot_predictions


class LinearRegression(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(1, dtype=torch.float), requires_grad=True
        )
        self.bias = nn.Parameter(torch.randn(1, dtype=torch.float), requires_grad=True)
        self.loss_fn = nn.L1Loss()
        self.optimizer = torch.optim.SGD(params=self.parameters(), lr=0.01)
        self.model_io = ModelIO("model_0.pth")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x + self.bias

    def inference(self, train_data, train_labels, test_data, test_labels):
        print("Executing inference()")
        model = self.model_io.load()
        if model is not None:
            self.load_state_dict(model)

        model = self
        print(list(model.parameters()))
        print(model.state_dict())

        with torch.inference_mode():
            y_preds = self(test_data)
            print(f"Number of testing samples: {len(test_data)}")
            print(f"Number of predictions made: {len(y_preds)}")
            print(f"Predicted Values: {y_preds}")
            plot_predictions(train_data, train_labels, test_data, test_labels, y_preds)
            print(test_labels - y_preds)

    def training_loop(self, train_data, train_label, test_data, test_label):
        print("Executing training_loop()")
        epochs = 150
        train_loss_values = []
        test_loss_values = []
        epoch_counts = []

        for epoch in range(epochs):
            self.train()
            y_pred = self(train_data)
            loss = self.loss_fn(y_pred, train_label)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            self.eval()

            with torch.inference_mode():
                test_pred = self(test_data)
                test_loss = self.loss_fn(test_pred, test_label.type(torch.float))
                if epoch % 10 == 0:
                    epoch_counts.append(epoch)
                    train_loss_values.append(loss.detach().numpy())
                    test_loss_values.append(test_loss.detach().numpy())
                    print(
                        f"Epoch: {epoch} | MAE Train Loss: {loss} | MAE Test Loss: {test_loss}"
                    )

        plot_losses(epoch_counts, train_loss_values, test_loss_values)
        print("Model learned the following values for weights and biases:")
        print(self.state_dict())
        self.model_io.save(self)

    def evaluation_loop(self, train_data, train_label, test_data, test_label):
        self.eval()
        print("Executing evaluation_loop()")

        with torch.inference_mode():
            y_pred = self(test_data)

        print(f"Y_preds: {y_pred}")
        plot_predictions(train_data, train_label, test_data, test_label, y_pred)
