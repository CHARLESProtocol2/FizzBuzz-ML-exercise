import torch
import pytest


def test_encode_number_length():
    from fizzbuzz_ml import encode_number
    result = encode_number(42, n_bits=20)
    assert len(result) == 20
    assert all(b in (0, 1) for b in result)


def test_encode_number_zero():
    from fizzbuzz_ml import encode_number
    result = encode_number(0, n_bits=20)
    assert result == [0] * 20


def test_encode_number_one():
    from fizzbuzz_ml import encode_number
    result = encode_number(1, n_bits=20)
    assert result[-1] == 1
    assert sum(result) == 1


def test_encode_number_roundtrip():
    from fizzbuzz_ml import encode_number
    for n in [0, 1, 15, 255, 1023]:
        bits = encode_number(n, n_bits=20)
        reconstructed = int("".join(str(b) for b in bits), 2)
        assert reconstructed == n


def test_prepare_dataset_shapes():
    from fizzbuzz_ml import prepare_dataset
    features, labels = prepare_dataset([1, 2, 3, 5, 15])
    assert features.shape == (5, 20)
    assert labels.shape == (5,)
    assert features.dtype == torch.float32
    assert labels.dtype == torch.long


def test_prepare_dataset_labels():
    from fizzbuzz_ml import prepare_dataset, LABEL_MAP
    _, labels = prepare_dataset([3, 5, 15, 7])
    # 3→fizz, 5→buzz, 15→fizzbuzz, 7→number
    assert labels[0].item() == LABEL_MAP["fizz"]
    assert labels[1].item() == LABEL_MAP["buzz"]
    assert labels[2].item() == LABEL_MAP["fizzbuzz"]
    assert labels[3].item() == LABEL_MAP["number"]


def test_model_output_shape():
    from fizzbuzz_ml import FizzBuzzNet
    model = FizzBuzzNet(n_bits=20)
    x = torch.zeros(8, 20)
    output = model(x)
    assert output.shape == (8, 4)


def test_predict_returns_valid_string():
    from fizzbuzz_ml import FizzBuzzNet, predict
    model = FizzBuzzNet(n_bits=20)
    result = predict(model, 15)
    assert result in ("fizz", "buzz", "fizzbuzz", "15")