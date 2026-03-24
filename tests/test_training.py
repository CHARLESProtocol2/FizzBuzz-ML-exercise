def test_model_trains_and_improves():
    from fizzbuzz_ml import FizzBuzzNet, prepare_dataset, train_model
    import torch

    numbers = list(range(1, 1001))
    features, labels = prepare_dataset(numbers)
    model = FizzBuzzNet(n_bits=20)  # Provide the required n_bits argument

    # Loss before training
    model.eval()
    with torch.no_grad():
        before = torch.nn.CrossEntropyLoss()(model(features), labels).item()

    # Train
    train_model(model, features, labels, epochs=50, lr=0.01)

    # Loss after training should be significantly lower
    model.eval()
    with torch.no_grad():
        after = torch.nn.CrossEntropyLoss()(model(features), labels).item()

    assert after < before * 0.5, f"Loss didn't decrease enough: {before} -> {after}"

def test_evaluate_model():
    from fizzbuzz_ml import FizzBuzzNet, prepare_dataset, train_model, evaluate

    numbers_train = range(1, 10_001)
    numbers_eval = range(10_001, 11_001)

    features, labels = prepare_dataset(numbers_train)
    model = FizzBuzzNet(n_bits=20)

    train_model(model, features, labels, epochs=200, lr=0.01)

    evaluation = evaluate(model, numbers_eval)

    assert evaluation['overall_accuracy'] > 0.9, (
        f"Overall accuracy too low: {evaluation['overall_accuracy']:.2%}")

def test_experiment_hyperparameters():
    from fizzbuzz_ml import experiment_hyperparameters

    best_config = experiment_hyperparameters()

    assert best_config is not None, "Hyperparameter experimentation did not return a configuration."
    assert len(best_config) == 3, "Best configuration should include hidden_sizes, dropout_rate, and learning_rate."
    assert all(isinstance(param, (tuple, float)) for param in best_config), "Configuration parameters should be valid types."