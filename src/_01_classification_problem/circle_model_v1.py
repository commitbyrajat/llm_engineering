import torch.nn as nn
import torch.optim

from _01_classification_problem.circle_model import CircleModelV0


# Let's see what happens if we add an extra layer to our model, fit for longer (epochs=1000 instead of epochs=100)
# and increase the number of hidden units from 5 to 10.
class CircleModelV1(CircleModelV0):
    def __init__(self):
        super().__init__()
        self.epochs = 1000
        self.layer_1 = nn.Linear(in_features=2, out_features=10)
        self.layer_2 = nn.Linear(in_features=10, out_features=10)
        self.layer_3 = nn.Linear(in_features=10, out_features=1)
        print("Invoking CircleModelV1")

    def forward(self, x):
        return self.layer_3(self.layer_2(self.layer_1(x)))

    def get_optimizer(self, lr):
        return torch.optim.SGD(params=self.parameters(), lr=lr)

