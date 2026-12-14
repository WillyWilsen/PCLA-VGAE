"""Graph-validity checks of MetamatBench (evaluation/generation_eval.py,
LatticeEvaluatorMaster), same logic, so the numbers are comparable with the
MetamatBench generation table. MetamatBench: MIT License, (c) 2026 Jianpeng Chen.

Added: periodic-aware versions, in which the periodic copies of a node are merged
first (as in the beam-FE model); a face node with one strut inside the cell is not
dangling if its copy on the opposite face carries struts too.
"""

import networkx as nx
import numpy as np

from fe_beam import periodic_struts

PERIODIC_ERROR_BAR = 0.1
SYMMETRY_ERROR_BAR = 0.1


def has_dangling_node(coords, edge_index):
    if edge_index is None or len(edge_index) == 0:
        return True
    edge_index = np.asarray(edge_index)
    if edge_index.shape[0] != 2:
        edge_index = edge_index.T
    degree = {k: 0 for k in range(len(coords))}
    for a, b in zip(*edge_index):
        degree[int(a)] += 1
        degree[int(b)] += 1
    return any(d <= 1 for d in degree.values())


def is_periodic_necessary_condition(coords, lattice_vector, error_bar=PERIODIC_ERROR_BAR):
    for d in range(3):
        found = False
        for i in range(len(coords)):
            dist = np.abs(coords[i] + lattice_vector[d] - coords)
            if np.any(np.isclose(dist.sum(-1), 0, atol=error_bar)):
                found = True
                break
        if not found:
            return False
    return True


def is_connected(edges):
    if edges is None:
        return False
    edges = np.asarray(edges)
    if edges.size == 0:
        return False
    if edges.shape[0] == 2:
        edges = edges.T
    G = nx.Graph()
    G.add_edges_from(edges.tolist())
    return nx.is_connected(G)


def central_symmetry(coords, error_bar=SYMMETRY_ERROR_BAR):
    center = np.array([(coords[:, k].max() + coords[:, k].min()) / 2 for k in range(3)])
    dist = coords - center
    new_dist = dist + np.expand_dims(dist, axis=1)
    d = np.square(new_dist).sum(axis=-1) ** 0.5
    is_sym = np.isclose(d, 0, atol=error_bar).sum(axis=-1) > 0
    n_sym = is_sym.sum() + 1e-6
    rate = is_sym.sum() / coords.shape[0]
    max_error = max((dist**2).sum(axis=-1) ** 0.5)
    s_err = ((new_dist**2).sum(axis=-1) ** 0.5).min(axis=-1)
    return rate * (1 / n_sym) * (is_sym * (max_error - s_err) / max_error).sum()


def periodic_graph(frac, edges, tol=1e-5):
    _, g_rep, struts = periodic_struts(frac, np.asarray(edges).reshape(-1, 2), tol)
    return len(g_rep), struts


def periodic_dangling(frac, edges):
    n_rep, struts = periodic_graph(frac, edges)
    deg = np.zeros(n_rep, int)
    for a, b, _, _ in struts:
        deg[a] += 1
        deg[b] += 1
    return bool((deg <= 1).any())


def periodic_connected(frac, edges):
    """All periodic node classes in one strut network (isolated classes count as
    disconnected)."""
    n_rep, struts = periodic_graph(frac, edges)
    if not struts:
        return False
    G = nx.Graph()
    G.add_nodes_from(range(n_rep))
    G.add_edges_from((a, b) for a, b, _, _ in struts)
    return nx.is_connected(G)


def validity_row(p_upper, n, frac, gid, y, consistency):
    """Conn, DR (MetamatBench), Conn_p, DR_p (periodic-aware), cons, F1, edge ratio."""
    iu = np.triu_indices(n, k=1)
    edges = np.stack([iu[0][p_upper > 0], iu[1][p_upper > 0]])
    tp = int((p_upper & y).sum())
    prec, rec = tp / max(int(p_upper.sum()), 1), tp / max(int(y.sum()), 1)
    return {
        "Conn": float(is_connected(edges)),
        "DR": float(not has_dangling_node(frac, edges)),
        "Conn_p": float(periodic_connected(frac, edges.T)),
        "DR_p": float(not periodic_dangling(frac, edges.T)),
        "cons": consistency(p_upper, gid),
        "F1": 2 * prec * rec / max(prec + rec, 1e-12),
        "edge_ratio": float(p_upper.sum()) / max(int(y.sum()), 1),
    }
