"""Edge probabilities and decoded structures from a trained PCLA-VGAE checkpoint.

Modes
    reconstruction  z = mean of q(z | true graph, nodes, condition)
    generation      z = mean of p(z | nodes, condition)

The decoder of each mode is the one selected on validation by select_decoder.py
(<run>/decoder/results.json).
"""

import json
import os

import numpy as np
import torch

from decoding import decode_matrix
from model import load_checkpoint

MODE_SOURCE = {"reconstruction": "posterior", "generation": "prior"}
MODE_KEY = {"reconstruction": "posterior", "generation": "prior_mean"}


def load_model(path, device):
    return load_checkpoint(path, device)


def decoder_settings(checkpoint, mode, raw=False):
    """Validation-selected decoding for `mode`; raw=True gives the selection
    without periodic tying (variant 'raw')."""
    f = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "decoder", "results.json")
    if not os.path.exists(f):
        raise FileNotFoundError(f"{f} not found: run select_decoder.py first")
    with open(f, encoding="utf-8") as fh:
        r = json.load(fh)
    return dict(r["selected_raw" if raw else "selected"][MODE_KEY[mode]])


def true_adjacency(data):
    n = data.num_nodes
    A = np.zeros((n, n), np.uint8)
    ei = data.edge_index.cpu().numpy()
    A[ei[0], ei[1]] = 1
    A = A | A.T
    np.fill_diagonal(A, 0)
    return A


@torch.no_grad()
def edge_probabilities(model, data, device, mode, condition=None):
    """n x n edge probabilities and predicted degrees.
    condition: optional (young, shear, poisson) replacing the graph's own target."""
    b = data.to(device)
    young, shear, poisson = condition or (b.young, b.shear, b.poisson)
    out = model(
        b.cart_coords,
        b.edge_index,
        young,
        shear,
        poisson,
        b.lengths,
        b.angles,
        b.vector,
        sample_latent=False,
        z_source=MODE_SOURCE[mode],
    )
    return torch.sigmoid(out[0]).cpu().numpy(), out[1].cpu().numpy().reshape(-1)


def decode_with(prob, deg, frac, settings):
    return decode_matrix(
        prob,
        deg,
        frac,
        settings["variant"],
        settings["decoder"],
        settings.get("threshold", 0.5),
        settings.get("alpha", 1.0),
    )


def predict(model, data, device, settings, mode="generation"):
    """(predicted adjacency, true adjacency, probabilities)."""
    prob, deg = edge_probabilities(model, data, device, mode)
    frac = data.frac_coords.cpu().numpy().astype(float)
    return decode_with(prob, deg, frac, settings), true_adjacency(data), prob
