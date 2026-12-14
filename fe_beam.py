"""
Periodic homogenisation of 3D beam lattices (Euler–Bernoulli frame
elements, 6 DOF per node), following the protocol used for the MetaModulus
labels (Lumpe & Stankovic, PNAS 2021):

  * unit cell scaled so that the relative density is rho = 0.01 at a
    constant bar radius (equivalently: radius chosen from rho, because the
    normalised moduli are scale-invariant)
  * base material Es = 1, nu_s = 0.3  -> moduli are E/Es (dimensionless)
  * periodic boundary conditions, six macroscopic strain cases -> C^H
  * S^H = (C^H)^-1 gives E (3), G (3), nu (6)
  * use properties(frac, edges, lengths, angles): it applies the lattice
    orientation of the labels and returns them in MetaModulus order

Periodicity
-----------
Nodes on opposite cell faces (fractional coordinate 0 and 1) are the same
node. Struts are de-duplicated by (node a, node b, cell offset), so a strut
lying in a boundary face that is listed on both faces is counted once.

Displacement of a node at position x:  u(x) = eps . x + a(rep(x)),
with a periodic. Rotations are periodic. The periodic DOFs are condensed:
    C V = K_ee - K_ea K_aa^-1 K_ae
"""

import numpy as np
from scipy.linalg import solve

VOIGT_PAIRS = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
NU_PAIRS = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]  # nu_ij = -S_ji/S_ii
# MetaModulus "Poisson" order expressed as indices into NU_PAIRS
DATASET_NU_ORDER = [3, 1, 0, 5, 4, 2]


def lattice_matrix_std(lengths, angles):
    """
    Rows = lattice vectors, crystallographic convention (a along x,
    b in the xy plane). This orientation reproduces the MetaModulus labels
    (incl. monoclinic cells); use it for homogenisation.
    """
    a, b, c = np.asarray(lengths, float)
    al, be, ga = np.radians(np.asarray(angles, float))
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cz = np.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
    return np.array([[a, 0, 0], [b * np.cos(ga), b * np.sin(ga), 0], [cx, cy, cz]])


def lattice_matrix(lengths, angles):
    """Rows = lattice vectors, MetamatBench convention (c along z).
    Used for cart_coords in the dataset; NOT the frame of the labels for
    monoclinic cells."""
    a, b, c = np.asarray(lengths, float)
    al, be, ga = np.radians(np.asarray(angles, float))
    val = np.clip((np.cos(al) * np.cos(be) - np.cos(ga)) / (np.sin(al) * np.sin(be)), -1, 1)
    gs = np.arccos(val)
    return np.array(
        [
            [a * np.sin(be), 0, a * np.cos(be)],
            [-b * np.sin(al) * np.cos(gs), b * np.sin(al) * np.sin(gs), b * np.cos(al)],
            [0, 0, c],
        ]
    )


def periodic_struts(frac, edges, tol=1e-5, mode="dedupe"):
    """
    Returns rep index per node, rep fractional coords, and struts as
    (rep_a, rep_b, offset, weight); node b sits at g[rep_b] + offset.

    mode
      dedupe : identical periodic struts counted once (weight 1)
      all    : every listed strut, weight 1
      share  : every listed strut, weight 1/2^k, k = number of cell
               boundary planes the strut lies in (face 1/2, cell edge 1/4)
    """
    frac = np.asarray(frac, float)
    cell = np.floor(frac + tol)
    g = frac - cell
    g[np.abs(g) < tol] = 0.0
    keys = np.round(g / tol).astype(np.int64)
    _, rep, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    g_rep = g[rep]
    on0 = np.abs(frac) < tol
    on1 = np.abs(frac - 1) < tol
    seen, struts = set(), []
    for i, j in np.asarray(edges, int).reshape(-1, 2):
        a, b = int(inv[i]), int(inv[j])
        off = (cell[j] - cell[i]).astype(int)
        if a == b and not off.any():
            continue
        w = 1.0
        if mode == "dedupe":
            key = min((a, b, tuple(off)), (b, a, tuple(-off)))
            if key in seen:
                continue
            seen.add(key)
            a, b, off = key[0], key[1], np.array(key[2])
        elif mode == "share":
            k = int(((on0[i] & on0[j]) | (on1[i] & on1[j])).sum())
            w = 0.5**k
        struts.append((a, b, tuple(int(o) for o in off), w))
    return inv, g_rep, struts


def frame_local(L, E, G, A, Iy, Iz, J):
    k = np.zeros((12, 12))
    ea, gj = E * A / L, G * J / L
    k[0, 0] = k[6, 6] = ea
    k[0, 6] = k[6, 0] = -ea
    k[3, 3] = k[9, 9] = gj
    k[3, 9] = k[9, 3] = -gj
    for v, t, I, s in ((1, 5, Iz, 1.0), (2, 4, Iy, -1.0)):
        a, b2, c4, c2 = 12 * E * I / L**3, 6 * E * I / L**2, 4 * E * I / L, 2 * E * I / L
        v2, t2 = v + 6, t + 6
        k[v, v] = k[v2, v2] = a
        k[v, v2] = k[v2, v] = -a
        k[v, t] = k[t, v] = s * b2
        k[v, t2] = k[t2, v] = s * b2
        k[v2, t] = k[t, v2] = -s * b2
        k[v2, t2] = k[t2, v2] = -s * b2
        k[t, t] = k[t2, t2] = c4
        k[t, t2] = k[t2, t] = c2
    return k


def rotation(d):
    e1 = d / np.linalg.norm(d)
    ref = np.array([0.0, 0.0, 1.0]) if abs(e1[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e2 = np.cross(ref, e1)
    e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    R = np.vstack([e1, e2, e3])
    T = np.zeros((12, 12))
    for k in range(4):
        T[3 * k : 3 * k + 3, 3 * k : 3 * k + 3] = R
    return T


def strain_map(x):
    """3x6 matrix: translation produced by Voigt strain (engineering shear)."""
    X, Y, Z = x
    return np.array(
        [[X, 0, 0, 0, Z / 2, Y / 2], [0, Y, 0, Z / 2, 0, X / 2], [0, 0, Z, Y / 2, X / 2, 0]]
    )


def properties(frac, edges, lengths, angles, **kw):
    """Labels in MetaModulus order: young(3), shear(3), poisson(6)."""
    r = homogenize(frac, edges, lattice_matrix_std(lengths, angles), **kw)
    return r


# version of the solver; 2 = assembly with np.add.at (December 2026).
# Cached FE results without this version were computed with the old assembly.
FE_VERSION = 2


def homogenize(frac, edges, L, rho=0.01, Es=1.0, nus=0.3, radius=None, mode="dedupe", legacy=False):
    """
    frac  : (N, 3) fractional node coordinates
    edges : (E, 2) node index pairs
    L     : (3, 3) lattice vectors as rows
    Returns dict with C (6x6), S, E (3), G (3), nu (6), radius, n_struts.
    """
    L = np.asarray(L, float)
    inv, g, struts = periodic_struts(frac, edges, mode=mode)
    R = len(g)
    V = abs(np.linalg.det(L))
    ends = []
    for a, b, off, w in struts:
        xa = g[a] @ L
        xb = (g[b] + np.array(off)) @ L
        ends.append((a, b, xa, xb, w))
    lengths = np.array([np.linalg.norm(e[3] - e[2]) for e in ends])
    weights = np.array([e[4] for e in ends])
    if radius is None:
        radius = np.sqrt(rho * V / (np.pi * (weights * lengths).sum()))
    A = np.pi * radius**2
    I = np.pi * radius**4 / 4
    J = 2 * I
    Gs = Es / (2 * (1 + nus))

    n = 6 * R
    Kaa = np.zeros((n, n))
    Kae = np.zeros((n, 6))
    Kee = np.zeros((6, 6))
    for (a, b, xa, xb, w), Lb in zip(ends, lengths):
        T = rotation(xb - xa)
        k = w * (T.T @ frame_local(Lb, Es, Gs, A, I, I, J) @ T)
        B = np.zeros((12, 6))
        B[0:3] = strain_map(xa)
        B[6:9] = strain_map(xb)
        idx = np.r_[6 * a : 6 * a + 6, 6 * b : 6 * b + 6]
        # np.add.at: a strut between a node and its own periodic image has
        # repeated indices (a == b), which "+=" with fancy indexing would drop
        if legacy:  # assembly used before December 2026 (drops a == b contributions)
            Kaa[np.ix_(idx, idx)] += k
            Kae[idx] += k @ B
        else:
            np.add.at(Kaa, np.ix_(idx, idx), k)
            np.add.at(Kae, idx, k @ B)
        Kee += B.T @ k @ B
    reg = 1e-12 * max(np.abs(np.diag(Kaa)).max(), 1e-30)
    X = solve(Kaa + reg * np.eye(n), Kae, assume_a="sym")
    C = (Kee - Kae.T @ X) / V
    C = 0.5 * (C + C.T)
    try:
        S = np.linalg.inv(C)
    except np.linalg.LinAlgError:
        S = np.linalg.pinv(C)
    E = 1.0 / np.diag(S)[:3]
    G = 1.0 / np.diag(S)[3:]
    nu = np.array([-S[j, i] / S[i, i] for i, j in NU_PAIRS])
    # dataset order of the 6 Poisson ratios (found by calibration)
    poisson = nu[DATASET_NU_ORDER]
    return {
        "C": C,
        "S": S,
        "E": E,
        "G": G,
        "nu": nu,
        "young": E,
        "shear": G,
        "poisson": poisson,
        "radius": radius,
        "n_struts": len(struts),
        "n_nodes": R,
        "rel_density": A * (weights * lengths).sum() / V,
    }
