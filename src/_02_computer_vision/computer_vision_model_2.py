from torch import nn

# It's time to create a Convolutional Neural Network (CNN or ConvNet).
#
# CNN's are known for their capabilities to find patterns in visual data.
#
# And since we're dealing with visual data, let's see if using a CNN model can improve upon our baseline.
#
# The CNN model we're going to be using is known as TinyVGG from the CNN Explainer website.
#
# It follows the typical structure of a convolutional neural network:
#
# Input layer -> [Convolutional layer -> activation layer -> pooling layer] -> Output layer
#
# Where the contents of [Convolutional layer -> activation layer -> pooling layer] can be upscaled and repeated multiple times, depending on requirements.
class ComputerVisionModel2(nn.Module):
    def __init__(self, input_shape, hidden_units, output_shape):
        super().__init__()
        self.block_1 = nn.Sequential(
            nn.Conv2d(in_channels=input_shape, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,stride=2)
        )
        self.block_2 = nn.Sequential(
            nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units*7*7, out_features=output_shape)
        )


    def forward(self, x):
        return self.classifier(self.block_2(self.block_1(x)))