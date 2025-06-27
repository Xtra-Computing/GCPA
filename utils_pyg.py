import os.path as osp
import dgl.data
import numpy as np
import scipy.sparse as sp
import sys
import matplotlib.pyplot as plt
import powerlaw
from scipy.stats import pareto
import pandas as pd
import os
from collections import Counter, defaultdict
from sklearn.model_selection import train_test_split
from collections import namedtuple
from recordclass import recordclass
import torch
import torch_geometric.transforms as T
from ogb.nodeproppred import PygNodePropPredDataset, Evaluator
from deeprobust.graph.data import Dataset as DprDataset
from deeprobust.graph.utils import get_train_val_test
from torch_geometric.utils import train_test_split_edges
from sklearn.model_selection import train_test_split
from sklearn import metrics
import numpy as np
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from deeprobust.graph.utils import *
from torch_geometric.data import NeighborSampler
from torch_geometric.utils import add_remaining_self_loops, to_undirected, degree, from_dgl
from torch_geometric.datasets import Planetoid, DGraphFin, AmazonProducts, OGB_MAG, Amazon, EllipticBitcoinDataset, IMDB, Reddit, Flickr
from torch_geometric.data import InMemoryDataset, Data, Dataset
from torch_geometric.transforms import RandomLinkSplit
import dgl
from dgl.data import FraudYelpDataset, FraudAmazonDataset
from dgl.data.utils import load_graphs, save_graphs
from utils import setup_logger
logger = setup_logger()
def trfm_fullmask(data):
    full_mask = torch.zeros(len(data.y), dtype=torch.bool).to(data.y.device)
    full_mask[: int(len(data.y))] = 1
    data.train_mask = full_mask
    data.val_mask = full_mask
    data.test_mask = full_mask
    return data
def trfm_dgraphfin(data):
    data.num_nodes = data.x.shape[0]
def get_dataset(args):
    name = args.dataset
    normalize_features = args.norm_feat
    standardize_features = args.std_feat
    transform = None
    if_dpr = True
    path = osp.join(osp.dirname(osp.realpath(__file__)), "data", name)
    if name in ["cora", "citeseer", "pubmed"]:
        dataset = Planetoid(path, name)
    elif name in ['computers', 'photo']:
        dataset = Amazon(path, name)
    elif name in ['ogbn-mag']:
        dataset = OGB_MAG(path)
    elif name in ['bitcoin']:
        dataset = EllipticBitcoinDataset(path)
    elif name in ['tfinance', 'tsocial', 'amazon-fraud', 'yelp-fraud']:
        dataset = BwgnnDataset(path, name)
    elif name in ['imdb']:
        dataset = IMDB(path)
    elif name in ['reddit']:
        dataset = Reddit(path)
    elif name in ['flickr']:
        dataset = Flickr(path)
    elif name in ['ogbn-arxiv', 'ogbn-products']:
        dataset = PygNodePropPredDataset(name=name)
    else:
        raise NotImplementedError
    dataset.name = name
    if transform is not None and normalize_features:
        dataset.transform = T.Compose([T.NormalizeFeatures(), transform])
    elif normalize_features:
        dataset.transform = T.NormalizeFeatures()
    elif transform is not None:
        dataset.transform = transform
    dpr_data = Pyg2Dpr(dataset)
    logger.info(f"end convert to dpr")
    if standardize_features:
        feat, idx_train = dpr_data.features, dpr_data.idx_train
        feat_train = feat[idx_train]
        scaler = StandardScaler()
        scaler.fit(feat_train)
        feat = scaler.transform(feat)
        dpr_data.features = feat
        logger.info(f"end standardization")
    if if_dpr:
        return dpr_data
    else:
        return dataset
class BwgnnDataset(InMemoryDataset):
    def __init__(self, root, name='tfinance', homo=True, transform=None, pre_transform=None):
        self.name = name
        self.homo = homo
        super().__init__(root, transform, pre_transform)
        self.load(self.processed_paths[0])
    @property
    def raw_file_names(self):
        return ['tfinance']
    @property
    def processed_file_names(self):
        return [f'data.pt']
    def process(self):
        datadir = self.root
        if self.name == 'tfinance':
            graph, label_dict = load_graphs(f'{datadir}/raw/tfinance')
            graph = graph[0]
            graph.ndata['label'] = graph.ndata['label'].argmax(1)
        elif self.name == 'tsocial':
            graph, label_dict = load_graphs(f'{datadir}/raw/tsocial')
            graph = graph[0]
        elif self.name == 'yelp-fraud':
            dataset = FraudYelpDataset()
            graph = dataset[0]
            if self.homo:
                graph = dgl.to_homogeneous(dataset[0], ndata=['feature', 'label', 'train_mask', 'val_mask', 'test_mask'])
                graph = dgl.add_self_loop(graph)
        elif self.name == 'amazon-fraud':
            dataset = FraudAmazonDataset()
            graph = dataset[0]
            if self.homo:
                graph = dgl.to_homogeneous(dataset[0], ndata=['feature', 'label', 'train_mask', 'val_mask', 'test_mask'])
                graph = dgl.add_self_loop(graph)
        else:
            raise ValueError('No such dataset')
        graph.ndata['y'] = graph.ndata['label'].long().squeeze(-1)
        graph.ndata['x'] = graph.ndata['feature'].float()
        del graph.ndata['label']
        del graph.ndata['feature']
        data = from_dgl(graph)
        for mask in ['train_mask', 'val_mask', 'test_mask']:
            if mask in graph.ndata:
                setattr(data, mask, torch.tensor(graph.ndata[mask], dtype=torch.bool))
        data_list = [data]
        self.save(data_list, self.processed_paths[0])
class Pyg2Dpr(DprDataset):
    def __init__(self, pyg_data, **kwargs):
        try:
            splits = pyg_data.get_idx_split()
        except:
            pass
        dataset_name = pyg_data.name if hasattr(pyg_data, "name") else "unknown"
        pyg_data = pyg_data[0]
        n = pyg_data.num_nodes
        if dataset_name in ["ogbn-arxiv", 'bitcoin']:  
            pyg_data.edge_index = to_undirected(pyg_data.edge_index, pyg_data.num_nodes)
        elif dataset_name in ['imdb']:
            pyg_data = pyg_data.to_homogeneous()
        self.adj = sp.csr_matrix(
            (
                np.ones(pyg_data.edge_index.shape[1]),
                (pyg_data.edge_index[0], pyg_data.edge_index[1]),
            ),
            shape=(n, n),
        )
        self.features = pyg_data.x.numpy()
        self.labels = pyg_data.y.numpy()
        if len(self.labels.shape) == 2 and self.labels.shape[1] == 1:
            self.labels = self.labels.reshape(-1)  
        if hasattr(pyg_data, "train_mask"):
            if not hasattr(pyg_data, "val_mask"):
                print('Re-spliting')
                self.idx_train, self.idx_val = train_test_split(
                    np.arange(n)[pyg_data.train_mask], test_size=0.1, stratify=self.labels[pyg_data.train_mask]
                )
            else:
                self.idx_train = mask_to_index(pyg_data.train_mask, n)
                self.idx_val = mask_to_index(pyg_data.val_mask, n)
            self.idx_test = mask_to_index(pyg_data.test_mask, n)
            self.name = "Pyg2Dpr"
        else:
            try:
                self.idx_train = splits["train"]
                self.idx_val = splits["valid"]
                self.idx_test = splits["test"]
                self.name = "Pyg2Dpr"
            except:
                print('Re-spliting')
                self.idx_train, self.idx_val, self.idx_test = get_train_val_test(
                    nnodes=n, val_size=0.1, test_size=0.8, stratify=self.labels
                )
def mask_to_index(index, size):
    all_idx = np.arange(size)
    return all_idx[index]
def index_to_mask(index, size):
    mask = torch.zeros((size,), dtype=torch.bool)
    mask[index] = 1
    return mask
class Transd2Ind:
    def __init__(self, dpr_data, keep_ratio=1):
        idx_train, idx_val, idx_test = (
            dpr_data.idx_train,
            dpr_data.idx_val,
            dpr_data.idx_test,
        )
        adj, features, labels = dpr_data.adj, dpr_data.features, dpr_data.labels
        self.nclass = labels.max() + 1
        self.adj_full, self.feat_full, self.labels_full = adj, features, labels
        self.idx_train = np.array(idx_train)
        self.idx_val = np.array(idx_val)
        self.idx_test = np.array(idx_test)
        if keep_ratio < 1:  
            print('Re-spliting')
            idx_train, _ = train_test_split(
                idx_train,
                random_state=None,
                train_size=keep_ratio,
                test_size=1 - keep_ratio,
                stratify=labels[idx_train],
            )
        self.adj_train = adj[np.ix_(idx_train, idx_train)]
        self.adj_val = adj[np.ix_(idx_val, idx_val)]
        self.adj_test = adj[np.ix_(idx_test, idx_test)]
        self.labels_train = labels[idx_train]
        self.labels_val = labels[idx_val]
        self.labels_test = labels[idx_test]
        self.feat_train = features[idx_train]
        self.feat_val = features[idx_val]
        self.feat_test = features[idx_test]
        self.class_dict = None
        self.samplers = None
        self.class_dict2 = None
    def retrieve_class(self, c, num=256):
        if self.class_dict is None:
            self.class_dict = {}
            for i in range(self.nclass):
                self.class_dict["class_%s" % i] = self.labels_train == i
        idx = np.arange(len(self.labels_train))
        idx = idx[self.class_dict["class_%s" % c]]
        ret_idx = np.random.permutation(idx)[:num]
        if len(ret_idx) < num:
            ret_idx = np.tile(ret_idx, (num // len(ret_idx) + 1))
            ret_idx = ret_idx[:num]
        assert len(ret_idx) == num
        return ret_idx
    def retrieve_class_sampler(self, c, adj, transductive, num=256, args=None):
        if self.class_dict2 is None:
            self.class_dict2 = {}
            for i in range(self.nclass):
                if transductive:
                    idx = self.idx_train[self.labels_train == i]
                else:
                    idx = np.arange(len(self.labels_train))[self.labels_train == i]
                self.class_dict2[i] = idx
        if args.nlayers == 1:
            sizes = [15]
        if args.nlayers == 2:
            sizes = [10, 5]
        if args.nlayers == 3:
            sizes = [15, 10, 5]
        if args.nlayers == 4:
            sizes = [15, 10, 5, 5]
        if args.nlayers == 5:
            sizes = [15, 10, 5, 5, 5]
        if self.samplers is None:
            self.samplers = []
            for i in range(self.nclass):
                node_idx = torch.LongTensor(self.class_dict2[i])
                self.samplers.append(
                    NeighborSampler(
                        adj,
                        node_idx=node_idx,
                        sizes=sizes,
                        batch_size=num,
                        num_workers=12,
                        return_e_id=False,
                        num_nodes=adj.size(0),
                        shuffle=True,
                    )
                )
        batch = np.random.permutation(self.class_dict2[c])[:num]
        out = self.samplers[c].sample(batch)
        return out
    def retrieve_class_multi_sampler(self, c, adj, transductive, num=256, args=None):
        if self.class_dict2 is None:
            self.class_dict2 = {}
            for i in range(self.nclass):
                if transductive:
                    idx = self.idx_train[self.labels_train == i]
                else:
                    idx = np.arange(len(self.labels_train))[self.labels_train == i]
                self.class_dict2[i] = idx
        if self.samplers is None:
            self.samplers = []
            for l in range(2):
                layer_samplers = []
                sizes = [15] if l == 0 else [10, 5]
                for i in range(self.nclass):
                    node_idx = torch.LongTensor(self.class_dict2[i])
                    layer_samplers.append(
                        NeighborSampler(
                            adj,
                            node_idx=node_idx,
                            sizes=sizes,
                            batch_size=num,
                            num_workers=12,
                            return_e_id=False,
                            num_nodes=adj.size(0),
                            shuffle=True,
                        )
                    )
                self.samplers.append(layer_samplers)
        batch = np.random.permutation(self.class_dict2[c])[:num]
        out = self.samplers[args.nlayers - 1][c].sample(batch)
        return out
def match_loss(gw_syn, gw_real, args, device):
    dis = torch.tensor(0.0).to(device)
    if args.dis_metric == "ours":
        for ig in range(len(gw_real)):
            if gw_real[ig] is None or gw_syn[ig] is None:  
                continue
            gwr = gw_real[ig]
            gws = gw_syn[ig]
            dis += distance_wb(gwr, gws)
    elif args.dis_metric == "mse":
        gw_real_vec = []
        gw_syn_vec = []
        for ig in range(len(gw_real)):
            gw_real_vec.append(gw_real[ig].reshape((-1)))
            gw_syn_vec.append(gw_syn[ig].reshape((-1)))
        gw_real_vec = torch.cat(gw_real_vec, dim=0)
        gw_syn_vec = torch.cat(gw_syn_vec, dim=0)
        dis = torch.sum((gw_syn_vec - gw_real_vec) ** 2)
    elif args.dis_metric == "cos":
        gw_real_vec = []
        gw_syn_vec = []
        for ig in range(len(gw_real)):
            gw_real_vec.append(gw_real[ig].reshape((-1)))
            gw_syn_vec.append(gw_syn[ig].reshape((-1)))
        gw_real_vec = torch.cat(gw_real_vec, dim=0)
        gw_syn_vec = torch.cat(gw_syn_vec, dim=0)
        dis = 1 - torch.sum(gw_real_vec * gw_syn_vec, dim=-1) / (
            torch.norm(gw_real_vec, dim=-1) * torch.norm(gw_syn_vec, dim=-1) + 0.000001
        )
    else:
        exit("DC error: unknown distance function")
    return dis
def distance_wb(gwr, gws):
    shape = gwr.shape
    if len(gwr.shape) == 2:
        gwr = gwr.T
        gws = gws.T
    if len(shape) == 4:  
        gwr = gwr.reshape(shape[0], shape[1] * shape[2] * shape[3])
        gws = gws.reshape(shape[0], shape[1] * shape[2] * shape[3])
    elif len(shape) == 3:  
        gwr = gwr.reshape(shape[0], shape[1] * shape[2])
        gws = gws.reshape(shape[0], shape[1] * shape[2])
    elif len(shape) == 2:  
        tmp = "do nothing"
    elif len(shape) == 1:  
        gwr = gwr.reshape(1, shape[0])
        gws = gws.reshape(1, shape[0])
        return 0
    dis_weight = torch.sum(
        1
        - torch.sum(gwr * gws, dim=-1)
        / (torch.norm(gwr, dim=-1) * torch.norm(gws, dim=-1) + 0.000001)
    )
    dis = dis_weight
    return dis
def calc_f1(y_true, y_pred, is_sigmoid):
    if not is_sigmoid:
        y_pred = np.argmax(y_pred, axis=1)
    else:
        y_pred[y_pred > 0.5] = 1
        y_pred[y_pred <= 0.5] = 0
    return metrics.f1_score(y_true, y_pred, average="micro"), metrics.f1_score(
        y_true, y_pred, average="macro"
    )
def evaluate(output, labels, args):
    data_graphsaint = ["yelp", "ppi", "ppi-large", "flickr", "reddit", "amazon"]
    if args.dataset in data_graphsaint:
        labels = labels.cpu().numpy()
        output = output.cpu().numpy()
        if len(labels.shape) > 1:
            micro, macro = calc_f1(labels, output, is_sigmoid=True)
        else:
            micro, macro = calc_f1(labels, output, is_sigmoid=False)
        print(
            "Test set results:",
            "F1-micro= {:.4f}".format(micro),
            "F1-macro= {:.4f}".format(macro),
        )
    else:
        loss_test = F.nll_loss(output, labels)
        acc_test = accuracy(output, labels)
        print(
            "Test set results:",
            "loss= {:.4f}".format(loss_test.item()),
            "accuracy= {:.4f}".format(acc_test.item()),
        )
    return
from torchvision import datasets, transforms
def get_mnist(data_path):
    channel = 1
    im_size = (28, 28)
    num_classes = 10
    mean = [0.1307]
    std = [0.3081]
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
    )
    dst_train = datasets.MNIST(
        data_path, train=True, download=True, transform=transform
    )  
    dst_test = datasets.MNIST(
        data_path, train=False, download=True, transform=transform
    )
    class_names = [str(c) for c in range(num_classes)]
    labels = []
    feat = []
    for x, y in dst_train:
        feat.append(x.view(1, -1))
        labels.append(y)
    feat = torch.cat(feat, axis=0).numpy()
    from utils_graphsaint import GraphData
    adj = sp.eye(len(feat))
    idx = np.arange(len(feat))
    dpr_data = GraphData(adj - adj, feat, labels, idx, idx, idx)
    from deeprobust.graph.data import Dpr2Pyg
    return Dpr2Pyg(dpr_data)
def regularization(adj, x, eig_real=None):
    loss = 0
    loss += feature_smoothing(adj, x)
    return loss
def maxdegree(adj):
    n = adj.shape[0]
    return F.relu(max(adj.sum(1)) / n - 0.5)
def sparsity2(adj):
    n = adj.shape[0]
    loss_degree = -torch.log(adj.sum(1)).sum() / n
    loss_fro = torch.norm(adj) / n
    return 0 * loss_degree + loss_fro
def sparsity(adj):
    n = adj.shape[0]
    thresh = n * n * 0.01
    return F.relu(adj.sum() - thresh)
def feature_smoothing(adj, X):
    adj = (adj.t() + adj) / 2
    rowsum = adj.sum(1)
    r_inv = rowsum.flatten()
    D = torch.diag(r_inv)
    L = D - adj
    r_inv = r_inv + 1e-8
    r_inv = r_inv.pow(-1 / 2).flatten()
    r_inv[torch.isinf(r_inv)] = 0.0
    r_mat_inv = torch.diag(r_inv)
    L = r_mat_inv @ L @ r_mat_inv
    XLXT = torch.matmul(torch.matmul(X.t(), L), X)
    loss_smooth_feat = torch.trace(XLXT)
    return loss_smooth_feat
def row_normalize_tensor(mx):
    rowsum = mx.sum(1)
    r_inv = rowsum.pow(-1).flatten()
    r_mat_inv = torch.diag(r_inv)
    mx = r_mat_inv @ mx
    return mx
RATIO_TRN = 0.6
RATIO_VAL = 0.2
RATIO_TST = 0.2
N_BINS = 5
class EarlyStopper:
    def __init__(self, patience=1, min_delta=0, mode="min"):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_obj = np.inf
        self.max_obj = -np.inf
        self.mode = mode
    def early_stop(self, obj):
        if self.mode == "min":
            if obj < self.min_obj:
                self.min_obj = obj
                self.counter = 0
            elif obj >= (self.min_obj + self.min_delta):
                self.counter += 1
                if self.counter >= self.patience:
                    return True
            return False
        elif self.mode == "max":
            if obj > self.max_obj:
                self.max_obj = obj
                self.counter = 0
            elif obj <= (self.max_obj - self.min_delta):
                self.counter += 1
                if self.counter >= self.patience:
                    return True
            return False
def block_print():
    sys.stdout = open(os.devnull, "w")
def enable_print():
    sys.stdout = sys.__stdout__
def balance_sample(data, mask_name):
    cls_count = torch.unique(data.y[data[mask_name]], return_counts=True)[1]
    min_count = cls_count.min()
    new_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    for cls_name in torch.unique(data.y):
        cls_mask = data.y == cls_name
        cls_idx = torch.where(cls_mask)[0]
        perm = torch.randperm(cls_idx.shape[0])
        cls_idx = cls_idx[perm[:min_count]]
        new_mask[cls_idx] = 1
    data[mask_name] = new_mask
def random_split(data):
    perm = torch.randperm(data.num_nodes)
    VLD_START = int(data.num_nodes * RATIO_TRN)
    TST_START = int(data.num_nodes * (RATIO_TRN + RATIO_VAL))
    data.train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    data.train_mask[perm[:VLD_START]] = 1
    data.val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    data.val_mask[perm[VLD_START:TST_START]] = 1
    data.test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    data.test_mask[perm[TST_START:]] = 1
def process_data(data, mode="class-degree-imbalance", seed=0):
    random_state = torch.get_rng_state()
    torch.manual_seed(seed)
    random_split(data)
    if mode == "degree-imbalance":
        balance_sample(data, "train_mask")
    torch.set_rng_state(random_state)
def degree_bin(data, n_bins=N_BINS, mode="exp"):
    if hasattr(data, "edge_index") and data.edge_index is not None:
        deg = degree(data.edge_index[0], num_nodes=data.num_nodes)
    else:
        deg = degree(data.edge_stores[0].edge_index[0], num_nodes=data.num_nodes)
    if mode == "exp":
        bin_edges = np.array([1, 20, 40, 60, 80, 100])  
        bin_idx = np.digitize(deg + 1, bin_edges) - 1  
        bin_idx = np.clip(bin_idx, 0, n_bins - 1)
    elif mode == "quantile":
        bin_idx = pd.qcut(
            deg.tolist(), n_bins, labels=False, duplicates="drop"
        )  
    elif mode == "all":
        bin_idx = np.arange(deg.max().item() - deg.min().item() + 1)
    else:
        raise NotImplementedError
    return bin_idx
def print_stat(data):
    print(
        data.train_mask.sum(),
        data.val_mask.sum(),
        data.test_mask.sum(),
    )
    print(
        "train class count:", torch.unique(data.y[data.train_mask], return_counts=True)
    )
    print("val class count:", torch.unique(data.y[data.val_mask], return_counts=True))
    print("test class count:", torch.unique(data.y[data.test_mask], return_counts=True))
    bin_idx = degree_bin(data, N_BINS)
    print("total degree bin count:", np.bincount(bin_idx))
    for mask_name in ["train_mask", "val_mask", "test_mask"]:
        print(f"{mask_name} degree bin count:", np.bincount(bin_idx[data[mask_name]]))
def pareto_sample(adjacency, param, total_degree=None, orig_nnodes=None):
    sampled_N = adjacency.shape[0]
    b, loc, scale = param
    if adjacency.shape[0] != adjacency.shape[1]:  
        ze = adjacency
        original_degrees = ze @ ze.sum(dim=0)
        original_degrees = original_degrees.cpu().numpy().flatten()
        original_degrees = np.asarray(original_degrees)
    else:  
        adjacency.data = np.maximum(adjacency.data, 0)  
        min_score = np.nanmin(adjacency.data)
        assert not np.isnan(min_score)
        adjacency.data = np.nan_to_num(adjacency.data, nan=min_score)  
        original_degrees = adjacency.sum(axis=0)
        original_degrees = np.asarray(original_degrees).flatten()
    nodeseq = np.argsort(-original_degrees)  
    expected_degrees = np.ceil(pareto.rvs(b, loc, scale, size=sampled_N)).astype(int)
    expected_degrees = np.minimum(expected_degrees, sampled_N-1)
    expected_degrees_sorted = np.sort(expected_degrees)[::-1]
    expected_degrees[nodeseq] = expected_degrees_sorted
    rows, cols, vals = [], [], []
    added_edges = defaultdict(set)
    for seqi, i in enumerate(nodeseq):
        exp_edges = expected_degrees[i]
        exp_edges -= len(added_edges[i])
        if exp_edges <= 0:
            assert len(added_edges[i]) > 0
            continue
        if adjacency.shape[0] != adjacency.shape[1]:
            probs = ze[i] @ ze.T
            probs = probs.cpu().numpy().flatten()
        else:
            probs = adjacency[i].copy()
            probs = probs.toarray().flatten()
        for j in nodeseq[:seqi+1]:  
            probs[j] = 0
        for j in nodeseq[seqi+1:]:
            if len(added_edges[j]) >= expected_degrees[j]:  
                probs[j] = 0
        if np.count_nonzero(probs) == 0:
            continue
        probs = probs / sum(probs)
        if np.count_nonzero(probs) < exp_edges:
            exp_edges = np.count_nonzero(probs)
        js = np.random.choice(sampled_N, exp_edges, replace=False, p=probs)
        for j in js:
            rows.extend([i, j])
            cols.extend([j, i])
            vals.extend([1, 1])
            added_edges[i].add(j)
            added_edges[j].add(i)
    sampled_adjacency = sp.coo_matrix((vals, (rows, cols)), shape=np.array([sampled_N,sampled_N]))
    return sampled_adjacency
def get_powerlaw_param(adj):
    degrees = np.array(adj.sum(axis=0)).flatten()
    fit = powerlaw.Fit(degrees, xmin=max(np.min(degrees), 1)).power_law
    alpha = fit.alpha
    xmin = fit.xmin
    param = (fit.alpha, fit.xmin)
    return param
def get_pareto_param(adj):
    degrees = np.array(adj.sum(axis=0)).flatten()
    b, loc, scale = pareto.fit(degrees)
    param = (b, loc, scale)
    return param
if __name__ == "__main__":
    pass