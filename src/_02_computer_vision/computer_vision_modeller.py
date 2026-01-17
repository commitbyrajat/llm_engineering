import random

import torch
import torchvision
import torch.nn as nn
from sympy import false
from torchvision import datasets
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from timeit import default_timer as timer
from tqdm.auto import tqdm

from _02_computer_vision.computer_vision_model_0 import ComputerVisionModel0
from _02_computer_vision.computer_vision_model_1 import ComputerVisionModel1
from _02_computer_vision.computer_vision_model_2 import ComputerVisionModel2
from helper_functions import accuracy_fn


class ComputerVisionModeller:
    def __init__(self):
        super().__init__()
        self.seed = 42
        self.batch_size = 32

    def eval_model(self, model: torch.nn.Module,
                   data_loader: torch.utils.data.DataLoader,
                   loss_fn: torch.nn.Module,
                   accuracy_fn, device):
        """Returns a dictionary containing the results of model predicting on data_loader.

        Args:
            model (torch.nn.Module): A PyTorch model capable of making predictions on data_loader.
            data_loader (torch.utils.data.DataLoader): The target dataset to predict on.
            loss_fn (torch.nn.Module): The loss function of model.
            accuracy_fn: An accuracy function to compare the models predictions to the truth labels.

        Returns:
            (dict): Results of model making predictions on data_loader.
        """
        loss, acc = 0, 0
        model.eval()
        with torch.inference_mode():
            for X, y in data_loader:
                X,y = X.to(device), y.to(device)
                # Make predictions with the model
                y_pred = model(X)

                # Accumulate the loss and accuracy values per batch
                loss += loss_fn(y_pred, y)
                acc += accuracy_fn(y_true=y,
                                   y_pred=y_pred.argmax(
                                       dim=1))  # For accuracy, need the prediction labels (logits -> pred_prob -> pred_labels)

            # Scale loss and acc to find the average loss/acc per batch
            loss /= len(data_loader)
            acc /= len(data_loader)

        return {"model_name": model.__class__.__name__,  # only works when model was created with a class
                "model_loss": loss.item(),
                "model_acc": acc}

    def print_train_time(self, start: float, end: float, device: torch.device = None):
        """Prints difference between start and end time.

        Args:
            start (float): Start time of computation (preferred in timeit format).
            end (float): End time of computation.
            device ([type], optional): Device that compute is running on. Defaults to None.

        Returns:
            float: time between start and end in seconds (higher is longer).
        """
        total_time = end - start
        print(f"Train time on {device}: {total_time:.3f} seconds")
        return total_time

    def get_device(self):
        if torch.backends.mps.is_available():
            return torch.device("mps")
        elif torch.cuda.is_available():
            return torch.device("cuda")
        else:
            return torch.device("cpu")

    def make_predictions(self, model: torch.nn.Module, data: list, device: torch.device):
        pred_probs = []
        model.eval()
        with torch.inference_mode():
            for sample in data:
                # Prepare sample
                sample = torch.unsqueeze(sample, dim=0).to(device)  # Add an extra dimension and send sample to device

                # Forward pass (model outputs raw logit)
                pred_logit = model(sample)

                # Get prediction probability (logit -> prediction probability)
                pred_prob = torch.softmax(pred_logit.squeeze(),
                                          dim=0)  # note: perform softmax on the "logits" dimension, not "batch" dimension (in this case we have a batch size of 1, so can perform on dim=0)

                # Get pred_prob off GPU for further calculations
                pred_probs.append(pred_prob.to(device))

        # Stack the pred_probs to turn list into a tensor
        return torch.stack(pred_probs)

    def execute(self):
        print(f"PyTorch version: {torch.__version__}\ntorchvision version: {torchvision.__version__}")
        device = self.get_device()
        print(f"Device: {device}")

        train_data = datasets.FashionMNIST(
            root="data",
            train=True,
            download=True,
            transform=ToTensor(),
            target_transform=None
        )

        test_data = datasets.FashionMNIST(
            root="data",
            train=False,
            download=True,
            transform=ToTensor()
        )

        image, label = train_data[0]
        print(f"Image: {image}, \n label: {label}")
        print(f"Image Shape: {image.shape}")

        print(f"Length of Train Data: {len(train_data.data)}, Train targets: {len(train_data.targets)}, Test Data: {len(test_data.data)}, Test Targets: {len(test_data.targets)}")
        class_names = train_data.classes
        print(f"Train Data Classes: {class_names}")

        plt.imshow(image.squeeze())
        plt.title(class_names[label])
        plt.show()

        rows,cols = 4,4
        fig = plt.figure(figsize=(9,9))
        for i in range(1, rows*cols+1):
            random_idx = torch.randint(0, len(train_data), size=[1]).item()
            img, lbl = train_data[random_idx]
            fig.add_subplot(rows,cols,i)
            plt.imshow(img.squeeze())
            plt.title(class_names[lbl])
            plt.axis(False)

        plt.show()

        torch.manual_seed(self.seed)
        train_data_loader = DataLoader(train_data, batch_size=self.batch_size, shuffle=True)
        test_data_loader = DataLoader(test_data, batch_size=self.batch_size, shuffle=False)

        print(f"Dataloaders: {train_data_loader, test_data_loader}")
        print(f"Length of Train data loader: {len(train_data_loader)} with batch_size: {self.batch_size}")
        print(f"Length of Test data loader: {len(test_data_loader)} with batch_size: {self.batch_size}")

        # model_0 = ComputerVisionModel0(784, 10, len(class_names)).to(device)
        # model_0 = ComputerVisionModel1(784, 10, len(class_names)).to(device)
        model_0 = ComputerVisionModel2(1, 10, len(class_names)).to(device)
        print(model_0)

        loss_fn = nn.CrossEntropyLoss() # this is also called "criterion"/"cost function" in some places
        optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.1)

        train_time_start_on_cpu = timer()

        epochs = 3

        for epoch in tqdm(range(epochs)):
            print(f"Epoch: {epoch} \n----")
            train_loss = 0
            for batch, (X,y) in enumerate(train_data_loader):
                model_0.train()
                X, y = X.to(device), y.to(device)
                y_pred = model_0(X).to(device)
                loss = loss_fn(y_pred, y)
                train_loss += loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if batch%400 == 0:
                    print(f"Looked at {batch * len(X)}/{len(train_data_loader.dataset)} samples")

            # Divide total train loss by length of train dataloader (average loss per batch per epoch)
            train_loss/=len(train_data_loader)

            test_loss, test_acc = 0,0
            model_0.eval()
            with torch.inference_mode():
                for X,y in test_data_loader:
                    X, y = X.to(device),y.to(device)
                    test_pred = model_0(X)
                    test_loss += loss_fn(test_pred, y)
                    test_acc += accuracy_fn(y_true=y, y_pred=test_pred.argmax(dim=1))

                # Calculations on test metrics need to happen inside torch.inference_mode()
                # Divide total test loss by length of test dataloader (per batch)
                test_loss /= len(test_data_loader)

                # Divide total accuracy by length of test dataloader (per batch)
                test_acc /= len(test_data_loader)

            ## Print out what's happening
            print(f"\nTrain loss: {train_loss:.5f} | Test loss: {test_loss:.5f}, Test acc: {test_acc:.2f}%\n")

        train_time_end_on_cpu = timer()
        total_train_time_model_0 = self.print_train_time(start=train_time_start_on_cpu,
                                                    end=train_time_end_on_cpu,
                                                    device=str(next(model_0.parameters()).device))

        # Calculate model 0 results on test dataset
        model_0_results = self.eval_model(model=model_0, data_loader=test_data_loader,
                                     loss_fn=loss_fn, accuracy_fn=accuracy_fn, device=device
                                     )
        print(f"model_0_results: {model_0_results}")


        test_samples = []
        test_labels = []
        for sample,labels in random.sample(list(test_data), k=9):
            test_samples.append(sample)
            test_labels.append(labels)

        # View the first test sample shape and label
        print(f"Test sample image shape: {test_samples[0].shape}\nTest sample label: {test_labels[0]} ({class_names[test_labels[0]]})")

        pred_probs = self.make_predictions(model_0, test_samples, device)
        # View first two prediction probabilities list
        print(pred_probs[:2])

        pred_classes = pred_probs.argmax(dim=1)
        print(f"Test Labels: {test_labels}\nPred Classes: {pred_classes}")

        plt.figure(figsize=(9,9))
        nrows = 3
        ncols = 3
        for i, sample in enumerate(test_samples):
            plt.subplot(nrows, ncols, i+1)
            plt.imshow(sample.squeeze())
            pred_label = class_names[pred_classes[i]]
            truth_label = class_names[test_labels[i]]

            title_text = f"Prediction: {pred_label} | Truth: {truth_label}"

            if pred_label == truth_label:
                plt.title(title_text, fontsize=10, c="g")
            else:
                plt.title(title_text, fontsize=10, c="r")
            plt.axis(False)

        plt.show()