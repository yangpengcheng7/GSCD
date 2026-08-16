import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.module import Module
from torch_geometric.nn import GCNConv


class MLP(nn.Module):
    def __init__(self, nfeat, nhid, nclass):
        super().__init__()
        self.fc1 = nn.Linear(nfeat, nhid)
        self.fc2 = nn.Linear(nhid, nclass)
        self.relu = nn.ReLU()
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, v):
        return self.softmax(self.fc2(self.relu(self.fc1(v))))


class GraphEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, hidden2):
        super().__init__()
        self.conv = GCNConv(in_channels, hidden_channels, cached=False)
        self.prelu = nn.PReLU(hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden2, cached=False)
        self.prelu2 = nn.PReLU(hidden2)

    def forward(self, x, edge_index, edge_weight):
        x = self.prelu(self.conv(x, edge_index, edge_weight))
        x = self.prelu2(self.conv2(x, edge_index, edge_weight))
        return x


class Discriminator(nn.Module):
    def __init__(self, n_h):
        super().__init__()
        self.f_k = nn.Bilinear(n_h, n_h, 1)
        for m in self.modules():
            if isinstance(m, nn.Bilinear):
                torch.nn.init.xavier_uniform_(m.weight.data)
                if m.bias is not None:
                    m.bias.data.fill_(0.0)

    def forward(self, c, h_pl, h_mi, s_bias1=None, s_bias2=None):
        c_x = c.expand_as(h_pl)
        sc_1 = self.f_k(h_pl, c_x)
        sc_2 = self.f_k(h_mi, c_x)
        if s_bias1 is not None:
            sc_1 += s_bias1
        if s_bias2 is not None:
            sc_2 += s_bias2
        return torch.cat((sc_1, sc_2), 1)


class AvgReadout(nn.Module):
    def forward(self, emb, mask=None):
        vsum = torch.mm(mask, emb)
        if mask.is_sparse:
            row_sum = torch.sparse.sum(mask, dim=1).to_dense().unsqueeze(1)
        else:
            row_sum = torch.sum(mask, 1, keepdim=True)
        return F.normalize(vsum / row_sum, p=2, dim=1)


class Encoder(Module):
    """GCN + DGI encoder, shared between ST and SC branches."""
    def __init__(self, in_features, hidden_channels, out_features, graph_neigh):
        super().__init__()
        self.graph_encoder = GraphEncoder(in_features, hidden_channels,
                                          out_features)
        self.disc = Discriminator(out_features)
        self.sigm = nn.Sigmoid()
        self.read = AvgReadout()
        self.graph_neigh = graph_neigh

    def forward(self, expr, expr_a, edge_list, edge_weight):
        z = self.graph_encoder(expr, edge_list, edge_weight)
        if expr_a is None:
            return z
        z_a = self.graph_encoder(expr_a, edge_list, edge_weight)
        g = self.sigm(self.read(z, self.graph_neigh))
        g_a = self.sigm(self.read(z_a, self.graph_neigh))
        ret = self.disc(g, z, z_a)
        ret_a = self.disc(g_a, z_a, z)
        return z, ret, ret_a
