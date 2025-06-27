import argparse
import dgl
import dgl.nn as dglnn
import torch
import torch.nn as nn
import torch.nn.functional as F
from dgl import AddSelfLoop
from dgl.nn import SGConv, GATConv, SAGEConv, APPNPConv, ChebConv
from dgl.data import CiteseerGraphDataset, CoraGraphDataset, PubmedGraphDataset, RedditDataset
from copy import deepcopy
from tqdm import tqdm
import numpy as np
from utils import setup_logger

logger = setup_logger()


class MyMLP(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        hidden=256,
        nlayers=2,
        dropout=0.5,
        dropout_input=0,
        with_bn=0,
        residual_ratio=0,
        with_inout_ln=0,
    ):
        super().__init__()
        self.residual_ratio = residual_ratio
        self.dropout = nn.Dropout(dropout)
        self.dropout_input = nn.Dropout(dropout_input)
        self.dropout_output = nn.Dropout(0.1)
        self.with_bn = with_bn
        self.with_inout_ln = with_inout_ln
        self.layers = nn.ModuleList([])

        if nlayers == 1:
            self.layers.append(MyLinear(in_dim, out_dim))
        else:
            self.layers.append(MyLinear(in_dim, hidden))
            for i in range(nlayers - 2):
                self.layers.append(MyLinear(hidden, hidden))
            self.layers.append(MyLinear(hidden, out_dim))

        if with_bn:
            self.bns = torch.nn.ModuleList()
            for _ in range(nlayers - 1):
                self.bns.append(nn.BatchNorm1d(hidden))

        if with_inout_ln:
            self.ln_in = nn.LayerNorm(in_dim)
            self.ln_out = nn.LayerNorm(out_dim)

    def forward(self, inp, y=None, return_emb=False):
        if inp.ndim > 2:
            inp = inp.mean(dim=1)  

        if self.with_inout_ln:
            inp = self.ln_in(inp)

        x = self.dropout_input(inp)

        for ix, layer in enumerate(self.layers):
            emb = x
            x = layer(x)
            if ix != len(self.layers) - 1:
                x = self.bns[ix](x) if self.with_bn else x
                x = F.relu(x)
                x = self.dropout(x)

        if self.residual_ratio > 0:
            x = x * (1 - self.residual_ratio) + inp * self.residual_ratio
            if self.with_inout_ln:
                x = self.ln_out(x)

        if return_emb:
            return x, emb
        else:
            return x


class MyLinear(nn.Linear):
    def reset_parameters(self):
        nn.init.xavier_normal_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, return_emb=False):
        emb = x
        if return_emb:
            return F.linear(x, self.weight, self.bias), emb
        else:
            return F.linear(x, self.weight, self.bias)


class MLP_DGL(MyMLP):
    def __init__(self, in_size, out_size, hid_size=256, nlayers=2, dropout=0.5):
        super().__init__(in_size, out_size, hid_size, nlayers, dropout=dropout)

    def forward(self, g, features):
        return super().forward(features)


def train_mlp(train_g, val_g, model, args):
    lr = args.lr_eval
    wd = args.wd_eval
    verbose = args.verbose

    features = train_g.ndata["prop_feat_eval"]
    labels = train_g.ndata["label"]
    train_mask = train_g.ndata["train_mask"]

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    if labels.ndim == 1:
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.KLDivLoss(reduction="batchmean")

    model.train()
    final_train_acc, best_val_acc, final_test_acc, best_e = 0, 0, 0, 0
    best_model = None

    for i in range(args.epochs_eval):
        optimizer.zero_grad()
        output = model(features)
        loss = criterion(output[train_mask], labels[train_mask])
        loss.backward()
        optimizer.step()

        acc_train, acc_val, acc_test = eval_mlp(val_g, model, args)

        if verbose:
            print(f"Epoch: {i}, Train acc: {acc_train:.4f}, Val acc: {acc_val:.4f}, Test acc: {acc_test:.4f}")

        if acc_val > best_val_acc:
            final_train_acc, final_test_acc = acc_train, acc_test
            best_val_acc = acc_val
            best_e = i
            best_model = deepcopy(model)

    logger.info(
        f"END train mlp, picked epoch: {best_e}, acc: {final_train_acc:.4f}/{best_val_acc:.4f}/{final_test_acc:.4f}"
    )
    model.load_state_dict(best_model.state_dict())
    return final_train_acc, best_val_acc, final_test_acc


def eval_mlp(g, model, args, return_mode="acc"):
    features = g.ndata["prop_feat_eval"]
    labels = g.ndata["label"]
    masks = g.ndata["train_mask"], g.ndata["val_mask"], g.ndata["test_mask"]

    model.eval()
    with torch.no_grad():
        if return_mode == "emb":
            logits, emb = model(features, return_emb=True)
        else:
            logits = model(features)

        accs = []
        for mask in masks:
            _, indices = torch.max(logits[mask], dim=1)
            correct = torch.sum(indices == labels[mask])
            acc = correct.item() * 1.0 / len(indices)
            accs.append(acc)

    if return_mode == "acc":
        return accs
    elif return_mode == "logit":
        return accs[0], accs[1], accs[2], logits
    elif return_mode == "emb":
        return accs[0], accs[1], accs[2], logits, emb


class GCN_DGL(nn.Module):
    def __init__(
        self,
        in_size,
        out_size,
        hid_size=256,
        nlayers=2,
        dropout=0.5,
        dropout_input=0.0,
        with_bn=False,
        norm="both",
    ):
        super().__init__()
        self.with_bn = with_bn
        self.layers = nn.ModuleList()

        if nlayers == 1:
            self.layers.append(dglnn.GraphConv(in_size, out_size, norm=norm))
        elif nlayers > 1:
            self.layers.append(dglnn.GraphConv(in_size, hid_size, norm=norm))
            for i in range(nlayers - 2):
                self.layers.append(dglnn.GraphConv(hid_size, hid_size, norm=norm))
            self.layers.append(dglnn.GraphConv(hid_size, out_size, norm=norm))

        if with_bn:
            self.bns = nn.ModuleList()
            for _ in range(nlayers - 1):
                self.bns.append(nn.BatchNorm1d(hid_size))

        self.dropout = nn.Dropout(dropout)
        self.dropout_input = nn.Dropout(dropout_input)

    def forward(self, g, features):
        h = features
        h = self.dropout_input(h)

        for i, layer in enumerate(self.layers):
            if i != 0:
                if self.with_bn:
                    h = self.bns[i - 1](h)
                h = F.relu(h)
                h = self.dropout(h)
            h = layer(g, h)

        return h


class MLP_DGL(nn.Module):
    def __init__(self, in_size, out_size, hid_size=256, nlayers=2, dropout=0.5, dropout_input=0.0):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(MyLinear(in_size, hid_size))

        for _ in range(nlayers - 2):
            self.layers.append(MyLinear(hid_size, hid_size))

        self.layers.append(MyLinear(hid_size, out_size))
        self.dropout = nn.Dropout(dropout)
        self.dropout_input = nn.Dropout(dropout_input)

    def forward(self, g, features):
        h = features
        h = self.dropout_input(h)

        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i != len(self.layers) - 1:
                h = F.relu(h)
                h = self.dropout(h)

        return h


class SGC_DGL(nn.Module):
    def __init__(
        self,
        in_size: int,
        out_size: int,
        hid_size: int = 256,
        nlayers: int = 2,
        nlayers_tsfm: int = 1,
        dropout: float = 0.5,
        dropout_input: float = 0.0,
    ):
        super().__init__()
        self.out_size = out_size
        self.nlayers_tsfm = nlayers_tsfm
        self.layers_tsfm = nn.ModuleList()

        if nlayers_tsfm <= 1:
            self.layer = dglnn.SGConv(in_size, out_size, k=nlayers)
        else:
            self.layer = dglnn.SGConv(in_size, hid_size, k=nlayers)
            for _ in range(nlayers_tsfm - 2):
                self.layers_tsfm.append(MyLinear(hid_size, hid_size))
            self.layers_tsfm.append(MyLinear(hid_size, out_size))

        self.dropout = nn.Dropout(dropout)
        self.dropout_input = nn.Dropout(dropout_input)

    def forward(self, g, features, edge_weight=None):
        h = features
        h = self.dropout_input(h)
        h = self.layer(g, h, edge_weight=edge_weight)

        if self.nlayers_tsfm > 1:
            for layer in self.layers_tsfm:
                h = F.relu(h)
                h = self.dropout(h)
                h = layer(h)

        return h


class GAT_DGL(nn.Module):
    def __init__(
        self,
        in_size: int,
        out_size: int,
        hid_size: int = 256,
        nlayers: int = 2,
        num_heads: int = 3,
        dropout: float = 0.5,
        dropout_input: float = 0.0,
    ):
        super().__init__()
        self.out_size = out_size
        self.layers = nn.ModuleList([])

        if nlayers == 1:
            self.layers.append(dglnn.GATConv(in_size, out_size, num_heads=1))
        else:
            self.layers.append(dglnn.GATConv(in_size, hid_size, num_heads=num_heads))
            for _ in range(nlayers - 2):
                self.layers.append(dglnn.GATConv(hid_size * num_heads, hid_size, num_heads=num_heads))
            self.layers.append(dglnn.GATConv(hid_size * num_heads, out_size, num_heads=1))

        self.dropout = nn.Dropout(dropout)
        self.dropout_input = nn.Dropout(dropout_input)

    def forward(self, g, features, edge_weight=None):
        h = features
        h = self.dropout_input(h)

        for i, layer in enumerate(self.layers):
            h = layer(g, h, edge_weight=edge_weight).flatten(1)
            if i != len(self.layers) - 1:
                h = F.relu(h)
                h = self.dropout(h)

        return h


class ChebNet_DGL(nn.Module):
    def __init__(
        self,
        in_size: int,
        out_size: int,
        hid_size: int = 256,
        nlayers: int = 2,
        k: int = 2,
        dropout: float = 0.5,
        dropout_input: float = 0.5,
    ):
        super().__init__()
        self.out_size = out_size
        self.layers = nn.ModuleList([])

        if nlayers == 1:
            self.layers.append(dglnn.ChebConv(in_size, out_size, k))
        else:
            self.layers.append(dglnn.ChebConv(in_size, hid_size, k))
            for _ in range(nlayers - 2):
                self.layers.append(dglnn.ChebConv(hid_size, hid_size, k))
            self.layers.append(dglnn.ChebConv(hid_size, out_size, k))

        self.dropout = nn.Dropout(dropout)
        self.dropout_input = nn.Dropout(dropout_input)

    def forward(self, g, features, edge_weight=None):
        h = features
        h = self.dropout_input(h)

        for i, layer in enumerate(self.layers):
            h = layer(g, h)
            if i != len(self.layers) - 1:
                h = self.dropout(h)

        return h


class SAGE_DGL(nn.Module):
    def __init__(self, in_size, out_size, hid_size, nlayers=2, dropout=0.5, dropout_input=0.0):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(SAGEConv(in_size, hid_size, "mean"))

        for _ in range(nlayers - 2):
            self.layers.append(SAGEConv(hid_size, hid_size, "mean"))

        self.layers.append(SAGEConv(hid_size, out_size, "mean"))
        self.dropout = nn.Dropout(dropout)
        self.dropout_input = nn.Dropout(dropout_input)

    def forward(self, g, features):
        h = features
        h = self.dropout_input(h)

        for i, layer in enumerate(self.layers):
            h = layer(g, h)
            if i != len(self.layers) - 1:
                h = F.relu(h)
                h = self.dropout(h)

        return h


class APPNP_DGL(nn.Module):
    def __init__(
        self,
        in_size: int,
        out_size: int,
        hid_size: int = 256,
        nlayers: int = 2,
        k: int = 10,
        alpha: float = 0.1,
        dropout: float = 0.5,
        dropout_input: float = 0.5,
    ):
        super().__init__()
        self.out_size = out_size
        self.layers = nn.ModuleList([])

        if nlayers == 1:
            self.layers.append(MyLinear(in_size, out_size))
        else:
            self.layers.append(MyLinear(in_size, hid_size))
            for _ in range(nlayers - 2):
                self.layers.append(MyLinear(hid_size, hid_size))
            self.layers.append(MyLinear(hid_size, out_size))

        self.dropout = nn.Dropout(dropout)
        self.dropout_input = nn.Dropout(dropout_input)
        self.prop1 = dglnn.APPNPConv(k=k, alpha=alpha)

    def forward(self, g, features, edge_weight=None):
        h = features
        h = self.dropout_input(h)

        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i != len(self.layers) - 1:
                h = F.relu(h)
                h = self.dropout(h)

        h = self.prop1(g, h, edge_weight)
        return h


def train_gcn(train_g, val_g, model, args):
    train_g = dgl.remove_self_loop(train_g)
    train_g = dgl.add_self_loop(train_g)

    lr = args.lr_eval  
    wd = args.wd_eval  
    verbose = args.verbose

    features = train_g.ndata["feat"]
    labels = train_g.ndata["label"]
    train_mask = train_g.ndata["train_mask"]

    fast_eval = False
    if not args.transductive:
        train_g = dgl.node_subgraph(train_g, train_mask, relabel_nodes=False)
        train_g = dgl.remove_self_loop(train_g)
        train_g = dgl.add_self_loop(train_g)
        fast_eval = True

        sub_val_g = dgl.node_subgraph(val_g, val_g.ndata["val_mask"])  
        sub_val_g = dgl.remove_self_loop(sub_val_g)
        sub_val_g = dgl.add_self_loop(sub_val_g)
        sub_val_g.ndata["val_mask"] = torch.ones(sub_val_g.number_of_nodes(), dtype=torch.bool, device=features.device)

    loss_fcn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    final_train_acc, best_val_acc, final_test_acc, best_e = 0, 0, 0, 0

    for epoch in range(args.epochs_eval):
        model.train()
        logits = model(train_g, features)
        loss = loss_fcn(logits[train_mask], labels[train_mask])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if not fast_eval:
            accs = eval_gcn(val_g, model, args)
            train_acc, val_acc, test_acc = accs
        else:
            accs = eval_gcn(sub_val_g, model, args, fast_eval=fast_eval)
            val_acc = accs[0]

        if val_acc > best_val_acc:
            best_e = epoch
            best_val_acc = val_acc
            if not fast_eval:
                final_train_acc = train_acc
                final_test_acc = test_acc
            best_model = deepcopy(model)

    if fast_eval:  
        final_train_acc, best_val_acc, final_test_acc = eval_gcn(val_g, best_model, args)

    model.load_state_dict(best_model.state_dict())
    return final_train_acc, best_val_acc, final_test_acc


def eval_gcn(g, model, args, return_mode="acc", fast_eval=False):
    g = dgl.remove_self_loop(g)
    g = dgl.add_self_loop(g)

    features = g.ndata["feat"]
    labels = g.ndata["label"]
    n_cls = g.ndata["label"].max().item() + 1
    n_node = g.number_of_nodes()

    if fast_eval:
        masks = [g.ndata["val_mask"]]
    else:
        masks = [g.ndata["train_mask"], g.ndata["val_mask"], g.ndata["test_mask"]]

    model.eval()
    with torch.no_grad():
        accs = []
        if args.transductive:
            logits = model(g, features)
        else:
            logits = torch.zeros((n_node, n_cls), device=features.device)

        for mask in masks:
            if not args.transductive:
                if not fast_eval:
                    sub_g = dgl.node_subgraph(g, mask)
                else:
                    sub_g = g  
                sub_logits = model(sub_g, features[mask])
                logits[mask] = sub_logits

            _, indices = torch.max(logits[mask], dim=1)
            correct = torch.sum(indices == labels[mask])
            acc = correct.item() * 1.0 / len(indices)
            accs.append(acc)

    if return_mode == "acc":
        return accs
    elif return_mode == "logit":
        return accs[0], accs[1], accs[2], logits
