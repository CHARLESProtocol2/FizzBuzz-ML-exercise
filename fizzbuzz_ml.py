import torch
import random
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, accuracy_score
from itertools import product
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

LABEL_MAP = {"fizz": 0, "buzz": 1, "fizzbuzz": 2, "number": 3}
INDEX_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}
N_BITS = 20


def fizzbuzz(number):
    fizz = (number % 3) == 0
    buzz = (number % 5) == 0
    if fizz and buzz:
        return "fizzbuzz"
    elif fizz:
        return "fizz"
    elif buzz:
        return "buzz"
    else:
        return str(number)


def encode_number(n, n_bits=N_BITS):
    return [int(b) for b in format(n, "b").zfill(n_bits)]


def prepare_dataset(numbers, n_bits=N_BITS):
    features = [encode_number(n, n_bits) for n in numbers]
    labels = []
    for n in numbers:
        fb = fizzbuzz(n)
        if fb == "fizzbuzz":
            labels.append(LABEL_MAP["fizzbuzz"])
        elif fb == "fizz":
            labels.append(LABEL_MAP["fizz"])
        elif fb == "buzz":
            labels.append(LABEL_MAP["buzz"])
        else:
            labels.append(LABEL_MAP["number"])
    return (
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long),
    )


def analyze_dataset(numbers, n_bits=N_BITS):
    """Analyze the dataset to ensure suitability for the model."""
    features, labels = prepare_dataset(numbers, n_bits)
    label_counts = {INDEX_TO_LABEL[label]: (labels == label).sum().item() for label in LABEL_MAP.values()}
    logger.info("Dataset Analysis:")
    logger.info(f"Number of samples: {len(numbers)}")
    logger.info(f"Label distribution: {label_counts}")
    return label_counts


class FizzBuzzNet(nn.Module):
    def __init__(self, n_bits, hidden_sizes=(256, 128, 64), dropout_rate=0.3):
        super(FizzBuzzNet, self).__init__()
        self.layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        input_size = n_bits

        for hidden_size in hidden_sizes:
            self.layers.append(nn.Linear(input_size, hidden_size))
            self.batch_norms.append(nn.BatchNorm1d(hidden_size))
            self.layers.append(nn.LeakyReLU(negative_slope=0.01))  # Use Leaky ReLU
            self.layers.append(nn.Dropout(dropout_rate))
            input_size = hidden_size

        self.layers.append(nn.Linear(input_size, 4))
        self._initialize_weights()

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            if isinstance(layer, nn.Linear):
                x = layer(x)
                if i < len(self.batch_norms):
                    x = self.batch_norms[i](x)
            else:
                x = layer(x)
        return x

    def _initialize_weights(self):
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)


def train_model(model, features, labels, epochs=200, lr=0.005):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.7)  # Adjusted gamma to 0.7

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}, LR: {scheduler.get_last_lr()[0]:.6f}")

    return model


def predict(model, number, n_bits=N_BITS):
    model.eval()
    with torch.no_grad():
        encoded = torch.tensor([encode_number(number, n_bits)], dtype=torch.float32)
        outputs = model(encoded)
        _, predicted = torch.max(outputs, 1)
        label = INDEX_TO_LABEL[predicted.item()]
        return label if label != "number" else str(number)


def evaluate(model, numbers):
    model.eval()
    predictions = []
    true_labels = []

    for n in numbers:
        predicted_label = predict(model, n)
        true_label = fizzbuzz(n)
        predictions.append(LABEL_MAP[predicted_label] if predicted_label in LABEL_MAP else LABEL_MAP['number'])
        true_labels.append(LABEL_MAP[true_label] if true_label in LABEL_MAP else LABEL_MAP['number'])

    overall_accuracy = accuracy_score(true_labels, predictions)
    conf_matrix = confusion_matrix(true_labels, predictions)
    per_class_accuracy = {
        INDEX_TO_LABEL[i]: conf_matrix[i, i] / sum(conf_matrix[i]) if sum(conf_matrix[i]) > 0 else 0
        for i in range(len(LABEL_MAP))
    }

    return {
        'overall_accuracy': overall_accuracy,
        'per_class_accuracy': per_class_accuracy,
        'confusion_matrix': pd.DataFrame(conf_matrix, index=LABEL_MAP.keys(), columns=LABEL_MAP.keys())
    }


def experiment_hyperparameters():
    hidden_sizes = [(256, 128, 64), (512, 256, 128), (128, 64, 32)]
    dropout_rates = [0.3, 0.5]
    learning_rates = [0.005, 0.001]
    best_accuracy = 0
    best_config = None

    for hidden_size, dropout_rate, lr in product(hidden_sizes, dropout_rates, learning_rates):
        logger.info(f"Testing configuration: hidden_sizes={hidden_size}, dropout_rate={dropout_rate}, lr={lr}")
        model = FizzBuzzNet(n_bits=N_BITS, hidden_sizes=hidden_size, dropout_rate=dropout_rate)
        features, labels = prepare_dataset(range(1, 1001))
        train_model(model, features, labels, epochs=50, lr=lr)
        evaluation = evaluate(model, range(1001, 1101))
        accuracy = evaluation['overall_accuracy']

        logger.info(f"Configuration accuracy: {accuracy:.2%}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_config = (hidden_size, dropout_rate, lr)

    logger.info(f"Best configuration: {best_config} with accuracy: {best_accuracy:.2%}")
    return best_config


if __name__ == "__main__":
    numbers_train = range(1, 100_001)
    numbers_eval = range(100_001, 110_001)

    features, labels = prepare_dataset(numbers_train)
    model = FizzBuzzNet(n_bits=N_BITS)

    logger.info("Training the model...")
    train_model(model, features, labels, epochs=200, lr=0.01)

    logger.info("Evaluating the model...")
    evaluation = evaluate(model, numbers_eval)

    logger.info("Evaluation Report:")
    logger.info(f"Overall Accuracy: {evaluation['overall_accuracy']:.2%}")
    logger.info("Per-Class Accuracy:")
    for label, acc in evaluation['per_class_accuracy'].items():
        logger.info(f"  {label}: {acc:.2%}")
    logger.info("Confusion Matrix:")
    logger.info(f"\n{evaluation['confusion_matrix']}")

    logger.info("Saving the model...")
    torch.save(model.state_dict(), "fizzbuzz_model.pth")

    logger.info("Running hyperparameter experiments...")
    best_config = experiment_hyperparameters()
    logger.info(f"Best configuration found: {best_config}")