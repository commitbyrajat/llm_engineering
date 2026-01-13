import matplotlib.pyplot as plt
import torch.nn as nn
import torch.optim


# We'll want a model capable of handling our X data as inputs and producing something in the
# shape of our y data as outputs.
#
# In other words, given X (features) we want our model to predict y (label).
#
# This setup where you have features and labels is referred to as supervised learning.
# Because your data is telling your model what the outputs should be given a certain input.

class CircleModelV0(nn.Module):
    def __init__(self):
        super().__init__()
        self.epochs = 100
        self.layer_1 = nn.Linear(in_features=2, out_features=5)
        self.layer_2 = nn.Linear(in_features=5, out_features=1)
        print("Invoking CircleModelV0")

    def forward(self, x):
        # This is known as having 5 hidden units or neurons.
        #
        # This layer turns the input data from having 2 features to 5 features.
        #
        # Why do this?
        #
        # This allows the model to learn patterns from 5 numbers rather than just 2 numbers,
        # potentially leading to better outputs.
        # The number of hidden units you can use in neural network layers is a hyperparameter
        # (a value you can set yourself) and there's no set in stone value you have to use.
        #
        # The only rule with hidden units is that the next layer, in our case, self.layer_2 has to
        # take the same in_features as the previous layer out_features.
        return self.layer_2(self.layer_1(x))

    def get_loss_fn(self):
        return nn.BCEWithLogitsLoss()

    def get_optimizer(self, lr):
        return torch.optim.SGD(params=self.parameters(), lr=lr)

    def accuracy_fn(self, y_true, y_pred):
        correct = torch.eq(y_true, y_pred).sum().item()  # torch.eq() calculates where two tensors are equal
        acc = (correct / len(y_pred)) * 100
        return acc

    def training_loop(self,X_train, X_test, y_train, y_test, optimizer, loss_fn,prev_model=None):
        torch.manual_seed(42)
        for epoch in range(self.epochs):
            self.train()

            # squeeze to remove extra `1` dimensions, this won't work unless model and data are on same device
            y_logits = self(X_train).squeeze()
            y_pred = torch.round(torch.sigmoid(y_logits))

            loss = loss_fn(y_logits, y_train)
            acc = self.accuracy_fn(y_true=y_train, y_pred=y_pred)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            ## Testing
            self.eval()
            with torch.inference_mode():
                test_logits = self(X_test).squeeze()
                test_pred = torch.round(torch.sigmoid(test_logits))

                test_loss = loss_fn(test_logits, y_test)
                test_acc = self.accuracy_fn(y_true=y_test, y_pred=test_pred)

            if epoch % 10 == 0:
                print(
                    f"Epoch: {epoch} | Loss: {loss:.5f}, Accuracy: {acc:.2f}% | Test loss: {test_loss:.5f}, Test acc: {test_acc:.2f}%")


        from _01_classification_problem.helper_functions import plot_decision_boundary

        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        plt.title("Train")
        if prev_model is None:
            plot_decision_boundary(self, X_train, y_train)
        else:
            plot_decision_boundary(prev_model, X_train, y_train)
        plt.subplot(1, 2, 2)
        plt.title("Test")
        plot_decision_boundary(self, X_test, y_test)
        plt.show()

        # it seems like we've found the cause of model's performance issue.
        #
        # It's currently trying to split the red and blue dots using a straight line...
        #
        # That explains the 50% accuracy. Since our data is circular, drawing a straight line can at
        # best cut it down the middle.
        #
        # In machine learning terms, our model is underfitting, meaning it's not learning predictive
        # patterns from the data.