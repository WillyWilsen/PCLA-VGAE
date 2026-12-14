"""PCLA-VGAE: property- and lattice-conditioned variational graph autoencoder.

Task: given the node layout of a unit cell, its lattice and target
properties (E, G, nu), predict the struts (edges).

    condition   c = Enc(normalised properties, normalised lattice)
    context     h_ctx = GCN(node features, kNN graph of the coordinates)
    posterior   q(z | true graph, h_ctx, c)        (training, reconstruction)
    prior       p(z | h_ctx, c)                    (generation)
    decoder     edge logits from symmetric pair features of
                [z, h_ctx, c], pair distance and predicted node degree

Node features are the Cartesian coordinates and the boundary type of every
node (inner / face / edge / corner of the cell). A property surrogate is
trained as an auxiliary head; with prop_weight = 0 (final model) it has no
influence on the generator.

forward() returns
    (adj_logits, degree_pred, mu_q, logvar_q, z, adj_true, degree_true,
     mu_p, logvar_p)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_dense_adj

N_BOUNDARY = 4
MODEL_TYPES = ("PCLAVGAE", "ConditionalDVGAE_DegreeV41")


def ensure_2d(x):
    if x.dim() == 1:
        return x.unsqueeze(0)
    return x if x.dim() == 2 else x.reshape(1, -1)


def mlp(in_dim, hidden_dim, out_dim, final_relu=True):
    layers = [nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, out_dim)]
    if final_relu:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def knn_edge_index(pos, k):
    """Undirected kNN graph of the node coordinates."""
    n = pos.size(0)
    k = min(k, n - 1)
    if k <= 0:
        return torch.empty(2, 0, dtype=torch.long, device=pos.device)
    d = torch.cdist(pos, pos) + torch.eye(n, device=pos.device) * 1e9
    src = d.topk(k, dim=1, largest=False).indices.reshape(-1)
    dst = torch.arange(n, device=pos.device).repeat_interleave(k)
    ei = torch.cat([torch.stack([src, dst]), torch.stack([dst, src])], 1)
    return torch.unique(ei, dim=1)


def lattice_rows(vector):
    """Lattice vectors as rows (cart = frac @ L)."""
    return vector.reshape(3, 3)


def boundary_onehot(pos, vector, tol=1e-3):
    """Number of fractional coordinates equal to 0 or 1:
    0 inner, 1 face, 2 cell edge, 3 corner."""
    frac = pos @ torch.linalg.inv(lattice_rows(vector).to(pos.dtype))
    on = (frac.abs() < tol) | ((frac - 1.0).abs() < tol)
    return F.one_hot(on.sum(-1).clamp(max=3), N_BOUNDARY).to(pos.dtype)


def pair_geometry(pos, vector):
    """Unit-vector products (2nd and 4th order) and length / cell size of
    every node pair: features [n, n, 13] and lengths [n, n]."""
    cell = torch.det(lattice_rows(vector).to(pos.dtype)).abs().clamp_min(1e-12) ** (1 / 3)
    d = pos.unsqueeze(0) - pos.unsqueeze(1)
    length = d.norm(dim=-1)
    u = d / length.clamp_min(1e-9).unsqueeze(-1)
    x, y, z = u[..., 0], u[..., 1], u[..., 2]
    second = torch.stack([x * x, y * y, z * z, y * z, x * z, x * y], -1)
    fourth = torch.stack([x**4, y**4, z**4, (y * z) ** 2, (x * z) ** 2, (x * y) ** 2], -1)
    return torch.cat([second, fourth, (length / cell).unsqueeze(-1)], -1), length / cell


class ConditionNormalizer(nn.Module):
    """log10 for E and G, then z-score; lattice z-score, constant dims set
    to 0. Statistics are fitted on the training set and stored as buffers."""

    def __init__(self, property_dim, lattice_dim, n_log=6, clip=5.0):
        super().__init__()
        self.n_log, self.clip = n_log, clip
        self.register_buffer("prop_mean", torch.zeros(property_dim))
        self.register_buffer("prop_std", torch.ones(property_dim))
        self.register_buffer("lat_mean", torch.zeros(lattice_dim))
        self.register_buffer("lat_std", torch.ones(lattice_dim))
        self.register_buffer("lat_keep", torch.ones(lattice_dim))
        self.register_buffer("fitted", torch.zeros(1))

    def _prop_transform(self, p):
        p = p.clone()
        p[..., : self.n_log] = torch.log10(p[..., : self.n_log].clamp_min(1e-12))
        return p

    @torch.no_grad()
    def fit(self, dataset):
        props = [
            torch.cat([d.young.reshape(-1), d.shear.reshape(-1), d.poisson.reshape(-1)]).float()
            for d in dataset
        ]
        lats = [
            torch.cat([d.lengths.reshape(-1), d.angles.reshape(-1), d.vector.reshape(-1)]).float()
            for d in dataset
        ]
        P, L = self._prop_transform(torch.stack(props)), torch.stack(lats)
        p_std, l_std = P.std(0), L.std(0)
        self.prop_mean.copy_(P.mean(0))
        self.prop_std.copy_(torch.where(p_std > 1e-6, p_std, torch.ones_like(p_std)))
        self.lat_mean.copy_(L.mean(0))
        self.lat_keep.copy_((l_std > 1e-6).float())
        self.lat_std.copy_(torch.where(l_std > 1e-6, l_std, torch.ones_like(l_std)))
        self.fitted.fill_(1.0)
        return {
            "n_graphs": len(props),
            "lattice_dims_kept": int(self.lat_keep.sum()),
            "lattice_dims_total": int(self.lat_keep.numel()),
        }

    def forward(self, prop_raw, lat_raw):
        p = (self._prop_transform(prop_raw) - self.prop_mean) / self.prop_std
        lat = (lat_raw - self.lat_mean) / self.lat_std * self.lat_keep
        return p.clamp(-self.clip, self.clip), lat.clamp(-self.clip, self.clip)


class GCNEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

    def forward(self, x, edge_index):
        return F.relu(self.conv2(F.relu(self.conv1(x, edge_index)), edge_index))


CONDITIONS = ("both", "property", "lattice", "none")


class ConditionEncoder(nn.Module):
    """condition selects the inputs (ablation): both, property only, lattice only, or
    none (c = 0). A disabled branch contributes zeros; c keeps its size."""

    def __init__(self, property_dim, lattice_dim, hidden_dim, fusion_type, condition="both"):
        super().__init__()
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown condition: {condition}")
        self.fusion_type, self.condition = fusion_type, condition
        self.hidden_dim = hidden_dim
        self.use_prop = condition in ("both", "property")
        self.use_lat = condition in ("both", "lattice")
        if self.use_prop:
            self.property_encoder = mlp(property_dim, 32, hidden_dim)
        if self.use_lat:
            self.lattice_encoder = mlp(lattice_dim, 32, hidden_dim)
        self.out_dim = hidden_dim * 2
        if fusion_type == "linear":
            if self.use_prop:
                self.property_projection = nn.Linear(hidden_dim, self.out_dim)
            if self.use_lat:
                self.lattice_projection = nn.Linear(hidden_dim, self.out_dim)
        elif fusion_type == "nonlinear":
            self.fusion = nn.Sequential(
                nn.Linear(hidden_dim * 2, self.out_dim),
                nn.ReLU(),
                nn.LayerNorm(self.out_dim),
                nn.Linear(self.out_dim, self.out_dim),
                nn.ReLU(),
            )
        elif fusion_type != "concat":
            raise ValueError(f"Unknown fusion type: {fusion_type}")

    def forward(self, prop, lat):
        rows = prop.size(0)
        if self.fusion_type == "linear":
            out = prop.new_zeros(rows, self.out_dim)
            if self.use_prop:
                out = out + self.property_projection(self.property_encoder(prop))
            if self.use_lat:
                out = out + self.lattice_projection(self.lattice_encoder(lat))
            return out
        zeros = prop.new_zeros(rows, self.hidden_dim)
        hp = self.property_encoder(prop) if self.use_prop else zeros
        hl = self.lattice_encoder(lat) if self.use_lat else zeros
        if self.fusion_type == "nonlinear":
            return self.fusion(torch.cat([hp, hl], -1))
        return torch.cat([hp, hl], -1)


class EdgeDecoder(nn.Module):
    """u_i = MLP([z_i, ctx_i, c]); edge logit from the symmetric features
    u_i + u_j, u_i * u_j, |u_i - u_j|, distance, d_i + d_j, |d_i - d_j|.
    use_degree=False (ablation): no degree head and no degree features; the
    returned degree is the expected degree sum_j p_ij, so budget decoding still
    has a strut count."""

    def __init__(self, latent_dim, ctx_dim, cond_dim, hidden_dim, use_degree=True):
        super().__init__()
        node_in = latent_dim + ctx_dim + cond_dim
        self.use_degree = use_degree
        self.node_mlp = mlp(node_in, hidden_dim, hidden_dim, final_relu=False)
        if use_degree:
            self.degree_head = nn.Sequential(
                nn.Linear(node_in, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1), nn.Softplus()
            )
        self.edge_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim + (3 if use_degree else 1), hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z, ctx, cond, pos, vector=None):
        n = z.size(0)
        node_in = torch.cat([z, ctx, cond.expand(n, -1)], -1)
        u = self.node_mlp(node_in)
        ui, uj = u.unsqueeze(1), u.unsqueeze(0)
        parts = [ui + uj, ui * uj, (ui - uj).abs(), torch.cdist(pos, pos).unsqueeze(-1)]
        if self.use_degree:
            degree = self.degree_head(node_in)
            di, dj = degree.unsqueeze(1), degree.unsqueeze(0)
            parts += [di + dj, (di - dj).abs()]
        logits = self.edge_mlp(torch.cat(parts, -1)).squeeze(-1)
        eye = torch.eye(n, dtype=torch.bool, device=z.device)
        logits = logits.masked_fill(eye, -20.0)
        if not self.use_degree:
            degree = torch.sigmoid(logits).sum(1, keepdim=True)
        return logits, degree


class PairUpdateDecoder(nn.Module):
    """PCLA-VGAE edge decoder: single-pass message passing with explicit pair
    (edge) states, after the pair-update denoiser of the edge-diffusion
    baseline but with no noise and no time step.
    Nodes start from h_i = MLP([z_i, ctx_i, c]); pairs from e_ij = MLP(pair
    geometry). Each layer: messages m_ij = MLP([h_i, h_j, e_ij]) are averaged
    over the kNN graph and over a soft graph p_ij = sigmoid(w . e_ij) read from
    the current pair states; then h <- LN(h + MLP([h, agg_knn, agg_soft])) and
    e <- LN(e + MLP([e, h_i + h_j, h_i * h_j])). The logit reads
    [h_i + h_j, h_i * h_j, |h_i - h_j|, sym(e_ij), d_i + d_j, |d_i - d_j|].
    Same interface as EdgeDecoder: returns (logits, degree)."""

    def __init__(self, latent_dim, ctx_dim, cond_dim, hidden_dim, use_degree=True,
                 layers=3, knn_k=8):
        super().__init__()
        H = hidden_dim
        node_in = latent_dim + ctx_dim + cond_dim
        self.use_degree, self.knn_k = use_degree, knn_k
        self.node_in = mlp(node_in, H, H)
        self.pair_in = nn.Sequential(nn.Linear(13, H), nn.ReLU(), nn.Linear(H, H))
        if use_degree:
            self.degree_head = nn.Sequential(
                nn.Linear(node_in, H), nn.ReLU(), nn.Linear(H, 1), nn.Softplus()
            )

        def block():
            return nn.ModuleList(
                [nn.Sequential(nn.Linear(3 * H, H), nn.ReLU(), nn.Linear(H, H)) for _ in range(layers)]
            )

        self.msg, self.upd, self.pupd = block(), block(), block()
        self.gate = nn.ModuleList([nn.Linear(H, 1) for _ in range(layers)])
        self.hnorm = nn.ModuleList([nn.LayerNorm(H) for _ in range(layers)])
        self.enorm = nn.ModuleList([nn.LayerNorm(H) for _ in range(layers)])
        self.out = nn.Sequential(
            nn.Linear(4 * H + (2 if use_degree else 0), H), nn.ReLU(), nn.Linear(H, 1)
        )

    # activation checkpointing for large cells: the n x n x H pair tensors of
    # three decodes per training graph do not fit a 16 GB GPU for n ~ 480
    checkpoint_min_nodes = 160

    def _layer(self, k, h, e, knn, deg_k, eye):
        n = h.size(0)
        hi, hj = h.unsqueeze(1).expand(n, n, -1), h.unsqueeze(0).expand(n, n, -1)
        m = self.msg[k](torch.cat([hi, hj, e], -1))
        soft = torch.sigmoid(self.gate[k](e).squeeze(-1)).masked_fill(eye, 0.0)
        agg_k = (knn.unsqueeze(-1) * m).sum(1) / deg_k
        agg_s = (soft.unsqueeze(-1) * m).sum(1) / (soft.sum(1, keepdim=True) + 1.0)
        h = self.hnorm[k](h + self.upd[k](torch.cat([h, agg_k, agg_s], -1)))
        e = self.enorm[k](e + self.pupd[k](torch.cat([e, hi + hj, hi * hj], -1)))
        return h, e

    def forward(self, z, ctx, cond, pos, vector=None):
        if vector is None:
            raise ValueError("PairUpdateDecoder needs the lattice vector")
        n = z.size(0)
        eye = torch.eye(n, dtype=torch.bool, device=z.device)
        node_in = torch.cat([z, ctx, cond.expand(n, -1)], -1)
        h = self.node_in(node_in)
        geo, _ = pair_geometry(pos, vector)
        e = self.pair_in(geo)
        knn = torch.zeros(n, n, device=z.device, dtype=z.dtype)
        ei = knn_edge_index(pos, self.knn_k)
        if ei.numel():
            knn[ei[0], ei[1]] = 1.0
        deg_k = knn.sum(1, keepdim=True) + 1.0
        use_ckpt = self.training and torch.is_grad_enabled() and n >= self.checkpoint_min_nodes
        for layer in range(len(self.msg)):
            if use_ckpt:
                h, e = checkpoint(self._layer, layer, h, e, knn, deg_k, eye, use_reentrant=False)
            else:
                h, e = self._layer(layer, h, e, knn, deg_k, eye)
        e = 0.5 * (e + e.transpose(0, 1))
        hi, hj = h.unsqueeze(1).expand(n, n, -1), h.unsqueeze(0).expand(n, n, -1)
        parts = [hi + hj, hi * hj, (hi - hj).abs(), e]
        if self.use_degree:
            degree = self.degree_head(node_in)
            di, dj = degree.unsqueeze(1), degree.unsqueeze(0)
            parts += [di + dj, (di - dj).abs()]
        logits = self.out(torch.cat(parts, -1)).squeeze(-1)
        logits = logits.masked_fill(eye, -20.0)
        if not self.use_degree:
            degree = torch.sigmoid(logits).sum(1, keepdim=True)
        return logits, degree


class PropertySurrogate(nn.Module):
    """S(A, nodes, lattice) -> normalised properties, A a (soft) adjacency."""

    def __init__(self, node_dim, lattice_dim, hidden_dim=64, layers=3, property_dim=12):
        super().__init__()
        self.inp = mlp(node_dim, hidden_dim, hidden_dim)
        self.msg = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * hidden_dim + 13, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(layers)
            ]
        )
        self.upd = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(layers)
            ]
        )
        self.out = nn.Sequential(
            nn.Linear(2 * hidden_dim + 15 + lattice_dim, 2 * hidden_dim),
            nn.ReLU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, property_dim),
        )

    def forward(self, A, x, pos, vector, lat_norm):
        n = A.size(0)
        geo, length = pair_geometry(pos, vector)
        h, deg = self.inp(x), A.sum(1, keepdim=True)
        for msg, upd in zip(self.msg, self.upd):
            m = msg(
                torch.cat(
                    [h.unsqueeze(1).expand(n, n, -1), h.unsqueeze(0).expand(n, n, -1), geo], -1
                )
            )
            h = h + upd(torch.cat([h, (A.unsqueeze(-1) * m).sum(1) / (deg + 1.0)], -1))
        w = A * length
        tot = w.sum().clamp_min(1e-9)
        fabric = (w.unsqueeze(-1) * geo[..., :12]).sum((0, 1)) / tot
        dens = torch.stack(
            [torch.log(tot / 2 + 1e-6), torch.log(A.sum() / 2 + 1.0), torch.log(deg.mean() + 1.0)]
        )
        return self.out(
            torch.cat([h.mean(0), h.max(0).values, fabric, dens, lat_norm.reshape(-1)], -1)
        )


class PCLAVGAE(nn.Module):

    def __init__(
        self,
        input_dim,
        property_dim,
        lattice_dim,
        hidden_dim=64,
        latent_dim=32,
        fusion_type="linear",
        knn_k=8,
        node_features="xyz_boundary",
        surrogate_hidden=64,
        surrogate_layers=3,
        condition="both",
        prior="learned",
        degree_head=True,
        decoder="mlp",
        decoder_layers=3,
    ):
        """decoder: 'pairmp' (PairUpdateDecoder, the model) | 'mlp' (EdgeDecoder, ablation; old checkpoints).
        condition, prior ('learned' | 'standard' = N(0, I)) and degree_head are
        the ablation switches; the defaults are the full PCLA-VGAE."""
        super().__init__()
        if prior not in ("learned", "standard"):
            raise ValueError(f"Unknown prior: {prior}")
        if node_features not in ("xyz", "xyz_boundary"):
            raise ValueError(f"Unknown node_features: {node_features}")
        node_dim = input_dim + (N_BOUNDARY if node_features == "xyz_boundary" else 0)
        self.coord_dim, self.node_dim = input_dim, node_dim
        self.property_dim, self.lattice_dim = property_dim, lattice_dim
        self.hidden_dim, self.latent_dim = hidden_dim, latent_dim
        self.fusion_type, self.knn_k = fusion_type, knn_k
        self.node_features_mode = node_features
        self.condition_mode, self.prior_mode, self.use_degree = condition, prior, degree_head

        self.normalizer = ConditionNormalizer(property_dim, lattice_dim)
        self.condition_encoder = ConditionEncoder(
            property_dim, lattice_dim, hidden_dim, fusion_type, condition
        )
        cond_dim = self.condition_encoder.out_dim
        self.graph_encoder = GCNEncoder(node_dim, hidden_dim)
        self.context_encoder = GCNEncoder(node_dim, hidden_dim)
        self.q_mu = nn.Linear(2 * hidden_dim + cond_dim, latent_dim)
        self.q_logvar = nn.Linear(2 * hidden_dim + cond_dim, latent_dim)
        if prior == "learned":
            self.p_net = mlp(hidden_dim + cond_dim, hidden_dim, hidden_dim)
            self.p_mu = nn.Linear(hidden_dim, latent_dim)
            self.p_logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder_mode, self.decoder_layers = decoder, decoder_layers
        if decoder == "mlp":
            self.decoder = EdgeDecoder(latent_dim, hidden_dim, cond_dim, hidden_dim, degree_head)
        elif decoder == "pairmp":
            self.decoder = PairUpdateDecoder(
                latent_dim, hidden_dim, cond_dim, hidden_dim, degree_head, decoder_layers, knn_k
            )
        else:
            raise ValueError(f"Unknown decoder: {decoder}")
        self.surrogate = PropertySurrogate(
            node_dim, lattice_dim, surrogate_hidden, surrogate_layers, property_dim
        )

    def node_input(self, pos, vector):
        if self.node_features_mode == "xyz":
            return pos
        return torch.cat([pos, boundary_onehot(pos, vector)], -1)

    def normalised(self, young, shear, poisson, lengths, angles, vector):
        prop = torch.cat([ensure_2d(young), ensure_2d(shear), ensure_2d(poisson)], -1)
        lat = torch.cat([ensure_2d(lengths), ensure_2d(angles), ensure_2d(vector)], -1)
        return self.normalizer(prop, lat)

    def condition(self, young, shear, poisson, lengths, angles, vector):
        return self.condition_encoder(
            *self.normalised(young, shear, poisson, lengths, angles, vector)
        )

    def context(self, pos, vector):
        return self.context_encoder(self.node_input(pos, vector), knn_edge_index(pos, self.knn_k))

    def prior(self, ctx, cond):
        if self.prior_mode == "standard":
            zeros = ctx.new_zeros(ctx.size(0), self.latent_dim)
            return zeros, zeros
        h = self.p_net(torch.cat([ctx, cond.expand(ctx.size(0), -1)], -1))
        return self.p_mu(h), self.p_logvar(h).clamp(-8.0, 8.0)

    def posterior(self, pos, edge_index, ctx, cond, vector):
        h = self.graph_encoder(self.node_input(pos, vector), edge_index)
        h = torch.cat([h, ctx, cond.expand(h.size(0), -1)], -1)
        return self.q_mu(h), self.q_logvar(h).clamp(-8.0, 8.0)

    @staticmethod
    def sample(mu, logvar, stochastic):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if stochastic else mu

    def decode(self, z, ctx, cond, pos, vector=None):
        return self.decoder(z, ctx, cond, pos, vector)

    @staticmethod
    def targets(edge_index, n):
        adj = to_dense_adj(edge_index, max_num_nodes=n)[0]
        adj = torch.maximum(adj, adj.transpose(0, 1)) * (1.0 - torch.eye(n, device=adj.device))
        return adj, adj.sum(1, keepdim=True)

    @staticmethod
    def soft_adjacency(logits):
        A = torch.sigmoid(logits)
        return 0.5 * (A + A.transpose(0, 1)) * (1.0 - torch.eye(A.size(0), device=A.device))

    def predict_properties(self, A, pos, vector, lat_norm, frozen=False):
        x = self.node_input(pos, vector)
        if not frozen:
            return self.surrogate(A, x, pos, vector, lat_norm)
        params = {k: v.detach() for k, v in self.surrogate.named_parameters()}
        return functional_call(self.surrogate, params, (A, x, pos, vector, lat_norm))

    def forward(
        self,
        cart_coords,
        edge_index,
        young,
        shear,
        poisson,
        lengths,
        angles,
        vector,
        sample_latent=True,
        z_source="posterior",
    ):
        """z_source='posterior': reconstruction (uses edge_index);
        z_source='prior': generation (edge_index only gives the targets)."""
        pos, n = cart_coords, cart_coords.size(0)
        cond = self.condition(young, shear, poisson, lengths, angles, vector)
        ctx = self.context(pos, vector)
        mu_p, logvar_p = self.prior(ctx, cond)
        mu_q = logvar_q = None
        if edge_index is not None:
            mu_q, logvar_q = self.posterior(pos, edge_index, ctx, cond, vector)
        if z_source == "posterior":
            if mu_q is None:
                raise ValueError("z_source='posterior' needs edge_index")
            z = self.sample(mu_q, logvar_q, sample_latent)
        elif z_source == "prior":
            z = self.sample(mu_p, logvar_p, sample_latent)
        else:
            raise ValueError(f"Unknown z_source: {z_source}")
        adj_logits, degree_pred = self.decode(z, ctx, cond, pos, vector)
        adj_true = degree_true = None
        if edge_index is not None:
            adj_true, degree_true = self.targets(edge_index, n)
        return (adj_logits, degree_pred, mu_q, logvar_q, z, adj_true, degree_true, mu_p, logvar_p)


def adjacency_loss(adj_logits, adj_true, mask_diagonal=True):
    """BCE with pos_weight = #negatives / #positives."""
    if mask_diagonal:
        mask = ~torch.eye(adj_true.size(0), dtype=torch.bool, device=adj_true.device)
        adj_logits, adj_true = adj_logits[mask], adj_true[mask]
    num_pos = adj_true.sum()
    pos_weight = (adj_true.numel() - num_pos) / (num_pos + 1e-8)
    return F.binary_cross_entropy_with_logits(adj_logits, adj_true, pos_weight=pos_weight)


def degree_loss(degree_pred, degree_true):
    return F.smooth_l1_loss(degree_pred, degree_true)


def gaussian_kl(mu_q, logvar_q, mu_p, logvar_p):
    """KL(q || p) of diagonal Gaussians, mean over all elements."""
    return 0.5 * torch.mean(
        logvar_p - logvar_q + (logvar_q.exp() + (mu_q - mu_p).pow(2)) / logvar_p.exp() - 1.0
    )


def property_loss(pred, target, nu_weight=0.5):
    w = torch.ones_like(target)
    w[..., 6:] = nu_weight
    return (w * (pred.reshape(target.shape) - target) ** 2).mean()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(cfg):
    if cfg.get("model_type", "PCLAVGAE") not in MODEL_TYPES:
        raise ValueError(f"Not a PCLA-VGAE checkpoint: {cfg.get('model_type')}")
    return PCLAVGAE(
        cfg["input_dim"],
        cfg["property_dim"],
        cfg["lattice_dim"],
        cfg["hidden_dim"],
        cfg["latent_dim"],
        cfg["fusion_type"],
        cfg["knn_k"],
        cfg.get("node_features", "xyz_boundary"),
        cfg.get("surrogate_hidden", 64),
        cfg.get("surrogate_layers", 3),
        cfg.get("condition", "both"),
        cfg.get("prior", "learned"),
        cfg.get("degree_head", True),
        cfg.get("decoder", "mlp"),
        cfg.get("decoder_layers", 3),
    )


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device)
    model = build_model(ck["config"]).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, ck
