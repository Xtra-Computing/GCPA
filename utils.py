import os.path as osp
import numpy as np
import scipy.sparse as sp
import sys
import matplotlib.pyplot as plt
import powerlaw
import math
from scipy.stats import pareto
import pandas as pd
import os
from collections import Counter, defaultdict
import torch
import torch_geometric.transforms as T
from ogb.nodeproppred import PygNodePropPredDataset, Evaluator
from deeprobust.graph.data import Dataset
from deeprobust.graph.utils import get_train_val_test
from torch_geometric.utils import train_test_split_edges
from sklearn.model_selection import train_test_split
from sklearn import metrics
import numpy as np
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from deeprobust.graph.utils import *
from torch_geometric.data import NeighborSampler
from torch_geometric.utils import add_remaining_self_loops, to_undirected, degree
from torch_geometric.datasets import Planetoid, DGraphFin, AmazonProducts, OGB_MAG
from torch_geometric.data import InMemoryDataset, Data
from torch_geometric.transforms import RandomLinkSplit
from dgl import function as fn
import dgl
import logging


def setup_logger():
    logger = logging.getLogger(__name__)
    if not logger.hasHandlers():
        logger.setLevel(logging.DEBUG)
        handler = logging.StreamHandler()
        handler.setLevel(logging.DEBUG)
        formatter = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def trfm_fullmask(data):
    full_mask = torch.zeros(len(data.y), dtype=torch.bool).to(data.y.device)
    full_mask[: int(len(data.y))] = 1
    data.train_mask = full_mask
    data.val_mask = full_mask
    data.test_mask = full_mask
    return data


def trfm_dgraphfin(data):
    data.num_nodes = data.x.shape[0]


def add_gaussian_noise(X, mean=0.0, std=1.0):
    noise = torch.randn_like(X) * std + mean
    return X + noise


def get_dataset(name, normalize_features=False, transform=None, if_dpr=True):
    path = osp.join(osp.dirname(osp.realpath(__file__)), "data", name)
    
    if name in ["cora", "citeseer", "pubmed"]:
        dataset = Planetoid(path, name, split="random", num_train_per_class=3825)
    elif name in ["amazon-products"]:
        dataset = AmazonProducts(path)
    elif name in ["ogbn-mag"]:
        dataset = OGB_MAG(path)
    else:
        raise NotImplementedError
    
    if transform is not None and normalize_features:
        dataset.transform = T.Compose([T.NormalizeFeatures(), transform])
    elif normalize_features:
        dataset.transform = T.NormalizeFeatures()
    elif transform is not None:
        dataset.transform = transform
    
    dpr_data = Pyg2Dpr(dataset)
    
    if name in ["ogbn-arxiv"]:
        feat, idx_train = dpr_data.features, dpr_data.idx_train
        feat_train = feat[idx_train]
        scaler = StandardScaler()
        scaler.fit(feat_train)
        feat = scaler.transform(feat)
        dpr_data.features = feat
    
    if if_dpr:
        return dpr_data
    else:
        return dataset


class Pyg2Dpr(Dataset):
    def __init__(self, pyg_data, **kwargs):
        try:
            splits = pyg_data.get_idx_split()
        except:
            pass
        
        dataset_name = pyg_data.name if hasattr(pyg_data, "name") else "unknown"
        pyg_data = pyg_data[0]
        n = pyg_data.num_nodes
        
        if dataset_name == "ogbn-arxiv":  
            pyg_data.edge_index = to_undirected(pyg_data.edge_index, pyg_data.num_nodes)
        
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


def compute_gcn_weight(g, norm="both"):
    in_degs = g.in_degrees().float()
    out_degs = g.out_degrees().float()
    
    if isinstance(norm, (tuple, list)):
        src_norm = torch.pow(out_degs, norm[1])
        dst_norm = torch.pow(in_degs, norm[2])
    elif norm == "both":
        src_norm = torch.pow(out_degs, -0.5)
        dst_norm = torch.pow(in_degs, -0.5)
    elif norm == "right":
        src_norm = torch.ones_like(out_degs)
        dst_norm = torch.pow(in_degs, -1.0)
    elif norm == "left":
        src_norm = torch.pow(out_degs, -1.0)
        dst_norm = torch.ones_like(in_degs)
    else:
        raise NotImplementedError("norm {} not implemented".format(norm))
    
    with g.local_scope():
        g.ndata["src_norm"] = src_norm
        g.ndata["dst_norm"] = dst_norm
        g.apply_edges(fn.u_mul_v("src_norm", "dst_norm", "gcn_weight"))
        gcn_weight = g.edata["gcn_weight"]
    
    return gcn_weight


def sign_pre_compute(g, x, k, norm="both", alpha=0):
    with torch.no_grad():
        cpu_x = x.to("cpu")
        h_list = []
        
        if k > 0:
            g = g.to("cpu")
            h = cpu_x
            
            with g.local_scope():
                gcn_weight = compute_gcn_weight(g, norm=norm).to(x.dtype)
                g.edata["gcn_weight"] = gcn_weight
                
                for k_ in range(k):
                    g.ndata["h"] = h
                    g.update_all(fn.u_mul_e("h", "gcn_weight", "m"), fn.sum("m", "h"))
                    h = g.ndata.pop("h")
                    h = (1 - alpha) * h + alpha * cpu_x
                    h_list.append(h)
            
            del g
        elif k == 0:
            h_list.append(cpu_x)
    
    return h_list


def ppr(self, A, alpha, k):
    A0 = sp.eye(A.shape[0])
    curr_A = A0
    
    for _ in range(k):
        curr_A = A @ curr_A
        curr_A = (1 - alpha) * curr_A
        curr_A = curr_A + alpha * A0
    
    return curr_A


def print_cossim(feats_syn, labels_syn, n_cls):
    cosine_sim = F.cosine_similarity(feats_syn.unsqueeze(1), feats_syn.unsqueeze(0), dim=-1)
    oh_y = F.one_hot(labels_syn, n_cls).float()
    mask = oh_y @ oh_y.t()
    masked_cosine_sim = cosine_sim * mask
    mean_masked_cosine_sim = masked_cosine_sim.sum() / mask.sum()
    revmasked_cosine_sim = cosine_sim * (1 - mask)
    mean_revmasked_cosine_sim = revmasked_cosine_sim.sum() / (1 - mask).sum()
    l2_norm = feats_syn.norm(dim=-1)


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
        
        assert (adj != adj.T).nnz == 0  
        
        pt_edge_index = torch.LongTensor(np.array(adj.nonzero()))
        pt_feat = torch.FloatTensor(features)
        pt_labels = torch.LongTensor(labels)
        pyg_data = Data(x=pt_feat, edge_index=pt_edge_index, y=pt_labels)
        
        transform = RandomLinkSplit(
            num_val=0.1,
            num_test=0.1,
            is_undirected=True,
            add_negative_train_samples=False,
        )
        train_data, val_data, test_data = transform(pyg_data)
        self.lp_train = train_data
        self.lp_val = val_data
        self.lp_test = test_data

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
        1 - torch.sum(gwr * gws, dim=-1) / (torch.norm(gwr, dim=-1) * torch.norm(gws, dim=-1) + 0.000001)
    )
    dis = dis_weight
    return dis


def calc_f1(y_true, y_pred, is_sigmoid):
    if not is_sigmoid:
        y_pred = np.argmax(y_pred, axis=1)
    else:
        y_pred[y_pred > 0.5] = 1
        y_pred[y_pred <= 0.5] = 0
    
    return metrics.f1_score(y_true, y_pred, average="micro"), metrics.f1_score(y_true, y_pred, average="macro")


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
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    dst_train = datasets.MNIST(data_path, train=True, download=True, transform=transform)  
    dst_test = datasets.MNIST(data_path, train=False, download=True, transform=transform)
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


def sym_normalize_tensor(adj):
    from scipy.sparse import csr_matrix, diags
    adj = adj - sp.diags(adj.diagonal())
    adj = adj + sp.eye(adj.shape[0])
    degrees = np.array(adj.sum(axis=1)).flatten()
    D_inv_sqrt = np.power(degrees, -0.5)
    D_inv_sqrt[np.isinf(D_inv_sqrt)] = 0  
    D_inv_sqrt_mat = diags(D_inv_sqrt)
    norm_adj = D_inv_sqrt_mat.dot(adj).dot(D_inv_sqrt_mat)
    return norm_adj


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
