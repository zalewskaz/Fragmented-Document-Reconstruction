import pytest
import torch

from reconstruction_algorithms.nn_models import WEIGHTS_VERSION, EdgeMatchNet, load_edge_model


def test_weights_are_loaded(tmp_path):
    model = EdgeMatchNet()
    torch.save({"version": WEIGHTS_VERSION, "state_dict": model.state_dict()}, tmp_path / "edge.pt")
    loaded = load_edge_model(tmp_path / "edge.pt")
    assert not loaded.training
    assert all(torch.equal(values, loaded.state_dict()[name]) for name, values in model.state_dict().items())


def test_weights_from_an_older_version_are_rejected(tmp_path):
    torch.save({"version": WEIGHTS_VERSION - 1, "state_dict": EdgeMatchNet().state_dict()}, tmp_path / "edge.pt")
    with pytest.raises(ValueError):
        load_edge_model(tmp_path / "edge.pt")
