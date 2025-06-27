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
from sklearn.preprocessing import StandardScaler
import torch
import dgl
from dgl.data import FraudYelpDataset, FraudAmazonDataset
from dgl.data.utils import load_graphs, save_graphs
from dgl import RowFeatNormalizer
from ogb.nodeproppred import DglNodePropPredDataset


def idx_to_mask(idx, size):
    mask = torch.zeros(size, dtype=torch.bool)
    mask[idx] = 1
    return mask


def mask_to_idx(mask):
    return torch.where(mask)[0]


def get_dataset(args):
    name = args.dataset
    normalize_features = args.norm_feat
    standardize_features = args.std_feat
    transform = None
    if_dpr = True
    path = osp.join(osp.dirname(osp.realpath(__file__)), "data", name)
    
    if name in ["cora"]:
        dataset = dgl.data.CoraGraphDataset()
        g = dataset[0]
    elif name in ["citeseer"]:
        dataset = dgl.data.CiteseerGraphDataset()
        g = dataset[0]
    elif name in ["pubmed"]:
        dataset = dgl.data.PubmedGraphDataset()
        g = dataset[0]
    elif name in ["ogbn-arxiv", "ogbn-products"]:
        dataset = DglNodePropPredDataset(name=name)
        split_idx = dataset.get_idx_split()
        g, label = dataset[0]
        n = g.number_of_nodes()
        g.ndata["label"] = label.flatten()
        g.ndata["train_mask"] = idx_to_mask(split_idx["train"], n)
        g.ndata["val_mask"] = idx_to_mask(split_idx["valid"], n)
        g.ndata["test_mask"] = idx_to_mask(split_idx["test"], n)
    elif name in ["flickr"]:
        dataset = dgl.data.FlickrDataset()
        g = dataset[0]
        g.ndata["train_mask"] = g.ndata["train_mask"].bool()
        g.ndata["val_mask"] = g.ndata["val_mask"].bool()
        g.ndata["test_mask"] = g.ndata["test_mask"].bool()
    elif name in ["reddit"]:
        dataset = dgl.data.RedditDataset()
        g = dataset[0]
    else:
        raise NotImplementedError
    
    if normalize_features and name not in ["cora", "citeseer", "pubmed"]:
        transform = RowFeatNormalizer(subtract_min=True, node_feat_names=["feat"])
        g = transform(g)
    
    if standardize_features:
        features = g.ndata["feat"]
        mask_train = g.ndata["train_mask"]
        features_train = features[mask_train]
        scaler = StandardScaler()
        scaler.fit(features_train)
        std_features = scaler.transform(features)
        g.ndata["feat"] = torch.tensor(std_features, dtype=g.ndata["feat"].dtype)
    
    return dataset


def load_matrix(src, dtype=None):
    """Load dense or sparse matrix from file.
    
    Args:
        src (str): path to load the matrix.
        dtype (numpy.dtype, optional): if given, convert matrix dtype. otherwise use default type.
    
    Returns:
        mat (numpy.ndarray or scipy.sparse.spmatrix): loaded matrix
    
    Notes:
        If underlying matrix is {"csc", "csr", "bsr"}, indices will be sorted.
    """
    if not isinstance(src, str):
        raise ValueError("src for load_matrix must be a str")
    
    mat = np.load(src)
    
    if isinstance(mat, np.ndarray):
        pass
    elif isinstance(mat, np.lib.npyio.NpzFile):
        matrix_format = mat["format"].item()
        if not isinstance(matrix_format, str):
            matrix_format = matrix_format.decode("ascii")
        
        try:
            cls = getattr(smat, "{}_matrix".format(matrix_format))
        except AttributeError:
            raise ValueError("Unknown matrix format {}".format(matrix_format))
        
        if matrix_format in ("csc", "csr", "bsr"):
            mat = cls((mat["data"], mat["indices"], mat["indptr"]), shape=mat["shape"])
            mat.sort_indices()
        elif matrix_format == "dia":
            mat = cls((mat["data"], mat["offsets"]), shape=mat["shape"])
        elif matrix_format == "coo":
            mat = cls((mat["data"], (mat["row"], mat["col"])), shape=mat["shape"])
        else:
            raise NotImplementedError("Load is not implemented for sparse matrix of format {}.".format(matrix_format))
    else:
        raise TypeError("load_feature_matrix encountered unknown input format {}".format(type(mat)))
    
    if dtype is None:
        return mat
    else:
        return mat.astype(dtype)


if __name__ == "__main__":
    pass
