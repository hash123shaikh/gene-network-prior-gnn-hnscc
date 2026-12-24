"""Neural survival models. All share the same head so that only the gene graph differs.

GeneGNN: node input = expression * w + gene embedding (dim h); L message-passing layers over a fixed
gene graph (GCN: symmetric-normalised adjacency with self-loops; GAT: PyG GATConv); per-node scalar;
dropout; linear over genes -> log-risk. With an empty graph the GCN reduces to a per-gene MLP with the
identical parameter count, which is the no-graph control.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def cox_loss(risk, time, event):
    """Negative Breslow partial log-likelihood (mean over events)."""
    order = torch.argsort(time, descending=True)
    r, e = risk[order], event[order]
    lse = torch.logcumsumexp(r, 0)
    return -((r - lse) * e).sum() / e.sum().clamp(min=1)


def norm_adj(edge_index, n, device):
    """D^-1/2 (A+I) D^-1/2 as a sparse tensor."""
    loops = torch.arange(n, device=device)
    ei = torch.cat([edge_index.to(device), torch.stack([loops, loops])], 1)
    w = torch.ones(ei.size(1), device=device)
    deg = torch.zeros(n, device=device).scatter_add_(0, ei[0], w)
    dinv = deg.pow(-0.5)
    w = dinv[ei[0]] * w * dinv[ei[1]]
    return torch.sparse_coo_tensor(ei, w, (n, n)).coalesce()


def mean_adj(edge_index, n, device):
    """Row-normalised adjacency without self-loops (mean over neighbours; isolated genes get zero)."""
    ei = edge_index.to(device)
    w = torch.ones(ei.size(1), device=device)
    deg = torch.zeros(n, device=device).scatter_add_(0, ei[0], w).clamp(min=1)
    return torch.sparse_coo_tensor(ei, w / deg[ei[0]], (n, n)).coalesce()


class GeneGNN(nn.Module):
    def __init__(self, n_genes, edge_index, kind='gcn', hidden=8, layers=2, dropout=0.3, heads=2, device='cpu'):
        super().__init__()
        self.n, self.kind, self.h = n_genes, kind, hidden
        self.w_in = nn.Parameter(torch.randn(hidden) * 0.1)
        self.emb = nn.Parameter(torch.randn(n_genes, hidden) * 0.1)
        self.edge_index = edge_index.to(device)
        self.pool = kind == 'gcnpool'
        if kind in ('gcn', 'gcnpool'):
            self.A = norm_adj(edge_index, n_genes, device)
            self.lins = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        elif kind == 'sage':
            # normalisation ablation: separate self weight + mean over neighbours (own signal not diluted by degree)
            self.A = mean_adj(edge_index, n_genes, device)
            self.self_lins = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
            self.nb_lins = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(layers)])
        else:
            from torch_geometric.nn import GATConv
            self.convs = nn.ModuleList([GATConv(hidden, hidden // heads, heads=heads, add_self_loops=True)
                                        for _ in range(layers)])
        self.node_out = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(n_genes, 1)
        # pooled readout (ablation): mean and max over genes -> small MLP; gene identity only via embeddings
        self.pool_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def node_embed(self, x):
        B = x.size(0)
        h = x.unsqueeze(-1) * self.w_in + self.emb            # B x N x h
        if self.kind in ('gcn', 'gcnpool'):
            for lin in self.lins:
                z = lin(h)                                      # B x N x h
                z = torch.sparse.mm(self.A, z.permute(1, 0, 2).reshape(self.n, -1))
                h = F.elu(z.reshape(self.n, B, self.h).permute(1, 0, 2))
        elif self.kind == 'sage':
            for ls, ln in zip(self.self_lins, self.nb_lins):
                nb = torch.sparse.mm(self.A, ln(h).permute(1, 0, 2).reshape(self.n, -1))
                h = F.elu(ls(h) + nb.reshape(self.n, B, self.h).permute(1, 0, 2))
        else:
            off = (torch.arange(B, device=x.device) * self.n).repeat_interleave(self.edge_index.size(1))
            ei = self.edge_index.repeat(1, B) + off
            z = h.reshape(B * self.n, self.h)
            for conv in self.convs:
                z = F.elu(conv(z, ei))
            h = z.reshape(B, self.n, self.h)
        return h

    def forward(self, x):
        h = self.node_embed(x)
        if self.pool:
            return self.pool_head(torch.cat([h.mean(1), h.max(1).values], -1)).squeeze(-1)
        s = self.node_out(h).squeeze(-1)                       # B x N
        return self.head(self.drop(s)).squeeze(-1)


class MLPCox(nn.Module):
    """Plain dense MLP on genes (DeepSurv-style), a second no-graph comparator."""
    def __init__(self, n_in, hidden=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)
