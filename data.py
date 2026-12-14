"""MetaModulus truss dataset (Hugging Face) and the train / valid / test split.

The split is a random permutation with `seed`, so every seed has its own
test set. Every method in this repository uses `build_dataloaders` with the
same arguments, which makes all comparisons use identical graphs.
"""

import numpy as np
import torch
from datasets import load_dataset
from sklearn.utils import shuffle
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

HF_DATASET = "cjpcool/metamaterial-MetaModulus"


def _tensor(x, dtype=torch.float):
    return torch.tensor(x, dtype=dtype)


def load_metamaterial_dataset():
    graphs = []
    for d in load_dataset(HF_DATASET, split="full"):
        graphs.append(
            Data(
                frac_coords=_tensor(d["frac_coords"]),
                cart_coords=_tensor(d["cart_coords"]),
                node_feat=_tensor(d["node_feat"]),
                node_type=_tensor(d["node_type"], torch.long),
                edge_attr=_tensor(d["edge_feat"]),
                edge_index=_tensor(d["edge_index"], torch.long),
                lengths=_tensor(d["lengths"]).unsqueeze(0),
                angles=_tensor(d["angles"]).unsqueeze(0),
                vector=_tensor(d["vector"]),
                y=_tensor(d["y"]),
                young=_tensor(d["young"]).unsqueeze(0),
                shear=_tensor(d["shear"]).unsqueeze(0),
                poisson=_tensor(d["poisson"]).unsqueeze(0),
                num_nodes=int(d["num_nodes"]),
                num_atoms=int(d["num_atoms"]),
            )
        )
    return graphs


def split_indices(data_size, train_size=8000, valid_size=2000, seed=42):
    if train_size + valid_size > data_size:
        raise ValueError(
            f"train_size + valid_size ({train_size + valid_size}) "
            f"exceeds the dataset size ({data_size})"
        )
    idx = shuffle(np.arange(data_size), random_state=seed)
    return (
        idx[:train_size],
        idx[train_size : train_size + valid_size],
        idx[train_size + valid_size :],
    )


def split_dataset(graphs, train_size=8000, valid_size=2000, seed=42):
    parts = split_indices(len(graphs), train_size, valid_size, seed)
    return tuple([graphs[i] for i in p] for p in parts)


def build_dataloaders(train_size=8000, valid_size=2000, batch_size=1, seed=42):
    train, valid, test = split_dataset(load_metamaterial_dataset(), train_size, valid_size, seed)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, generator=generator),
        DataLoader(valid, batch_size=batch_size, shuffle=False),
        DataLoader(test, batch_size=batch_size, shuffle=False),
    )
