"""Common file format for predicted structures, shared by every method.

One .npz per method and task:
    graph_index  [G]     position in the test split (data.build_dataloaders, same seed)
    n_nodes      [G]
    edge_ptr     [G + 1] edges of graph g are edges[edge_ptr[g]:edge_ptr[g + 1]]
    edges        [E, 2]  node pairs (i < j), int32
    meta         JSON string: method, task, split seed, settings
Graphs that a method could not produce are left out (graph_index tells which).
"""

import json

import numpy as np


def upper_pairs(adj):
    i, j = np.nonzero(np.triu(np.asarray(adj), k=1))
    return np.stack([i, j], 1).astype(np.int32)


def clean_pairs(pairs, n):
    """Unique (i < j) pairs with 0 <= i, j < n; self pairs dropped."""
    p = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    p = p[(p >= 0).all(1) & (p < n).all(1) & (p[:, 0] != p[:, 1])]
    p = np.sort(p, 1)
    return np.unique(p, axis=0).astype(np.int32) if len(p) else np.zeros((0, 2), np.int32)


def save_predictions(path, graph_index, n_nodes, pair_lists, **meta):
    pair_lists = [clean_pairs(p, n) for p, n in zip(pair_lists, n_nodes)]
    ptr = np.r_[0, np.cumsum([len(p) for p in pair_lists])].astype(np.int64)
    edges = np.concatenate(pair_lists) if pair_lists else np.zeros((0, 2), np.int32)
    np.savez_compressed(
        path,
        graph_index=np.asarray(graph_index, np.int64),
        n_nodes=np.asarray(n_nodes, np.int64),
        edge_ptr=ptr,
        edges=edges,
        meta=np.array(json.dumps(meta)),
    )


def load_predictions(path):
    """{graph_index: (n_nodes, pairs [E, 2])}, meta."""
    z = np.load(path)
    ptr, edges = z["edge_ptr"], z["edges"]
    graphs = {
        int(g): (int(n), edges[ptr[k] : ptr[k + 1]])
        for k, (g, n) in enumerate(zip(z["graph_index"], z["n_nodes"]))
    }
    return graphs, json.loads(str(z["meta"]))


def to_adjacency(n, pairs):
    A = np.zeros((n, n), np.uint8)
    if len(pairs):
        A[pairs[:, 0], pairs[:, 1]] = 1
    return A | A.T
