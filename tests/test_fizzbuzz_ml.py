import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import pytest
from fizzbuzz_ml import encode_number, prepare_dataset, LABEL_MAP, N_BITS


def test_encode_number_length():
    result = encode_number(42, n_bits=20)
    assert len(result) == 20
    assert all(b in (0, 1) for b in result)


def test_encode_number_zero():
    result = encode_number(0, n_bits=20)
    assert result == [0] * 20


def test_encode_number_one():
    result = encode_number(1, n_bits=20)
    assert result[-1] == 1
    assert sum(result) == 1


def test_encode_number_roundtrip():
    for n in [0, 1, 15, 255, 1023]:
        bits = encode_number(n, n_bits=20)
        reconstructed = int("".join(str(b) for b in bits), 2)
        assert reconstructed == n


def test_prepare_dataset_shapes():
    features, labels = prepare_dataset([1, 2, 3, 5, 15])
    assert features.shape == (5, 20)
    assert labels.shape == (5,)
    assert features.dtype == torch.float32
    assert labels.dtype == torch.long


def test_prepare_dataset_labels():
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


# Test for encode_number
def test_encode_number():
    # Test length of encoded number
    n_bits = 20
    encoded = encode_number(0, n_bits)
    assert len(encoded) == n_bits, "Encoded number length mismatch"

    # Test known values
    assert encode_number(0, n_bits) == [0] * n_bits, "Encoding of 0 is incorrect"
    assert encode_number(1, n_bits)[-2:] == [0, 1], "Encoding of 1 is incorrect"


# Test for prepare_dataset
def test_prepare_dataset():
    numbers = [1, 3, 5, 15]
    features, labels = prepare_dataset(numbers, N_BITS)

    # Test features shape
    assert features.shape == (len(numbers), N_BITS), "Features tensor shape mismatch"

    # Test labels
    expected_labels = [LABEL_MAP["number"], LABEL_MAP["fizz"], LABEL_MAP["buzz"], LABEL_MAP["fizzbuzz"]]
    assert labels.tolist() == expected_labels, "Labels tensor values mismatch"