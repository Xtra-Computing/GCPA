import numpy as np
from collections import Counter
import os
import itertools
import functools
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from deeprobust.graph.utils import to_scipy
from copy import deepcopy
import numpy as np
from transformers import get_linear_schedule_with_warmup, get_constant_schedule_with_warmup
import dgl
from utils import sign_pre_compute, add_gaussian_noise
from models.gcn_dgl import GCN_DGL, eval_gcn, train_gcn
from models.gcn_dgl import MyMLP, eval_mlp, train_mlp
from models.adapter import Transformer, TransformerAdapter, MLPAdapter
from models.adapter import MyLoss


class Prototype:
    def __init__(self, dataset, args, device="cuda", **kwargs):
        if type(dataset[0]) == tuple:
            g, label = dataset[0]
        else:
            g = dataset[0]
            
        self.args = args
        self.device = device
        self.n_class = dataset.num_classes
        self.n_orig = n_orig = g.num_nodes()
        self.n_feat = g.ndata["feat"].shape[1]
        name = args.dataset
        
        if args.feat_noise:
            gmean, gstd = 0, args.feat_noise
            g.ndata["feat"] = add_gaussian_noise(g.ndata["feat"], gmean, gstd)
            
        n_train = g.ndata["train_mask"].sum().item()
        
        if args.reduction_rate > 0:
            self.n_syn = n_syn = int(n_train * args.reduction_rate)
            self.reduction_rate = args.reduction_rate
        else:
            self.n_syn = n_syn = args.n_syn
            self.reduction_rate = self.n_syn / n_train
            
        if name not in ["ogbn-products", "reddit"]:  
            g = dgl.remove_self_loop(g)
            g = dgl.add_reverse_edges(g)
            g = dgl.to_simple(g)
            
        if not args.transductive:
            srcs, dsts = g.edges()
            train_mask = g.ndata["train_mask"].bool()
            val_mask = g.ndata["val_mask"].bool()
            test_mask = g.ndata["test_mask"].bool()
            cross_edges = torch.zeros(g.num_edges(), dtype=torch.bool)
            
            for mask1, mask2 in itertools.permutations([train_mask, val_mask, test_mask], 2):
                cross_edges |= mask1[srcs] & mask2[dsts]
                
            g = g.edge_subgraph(~cross_edges, relabel_nodes=False)  
            srcs, dsts = g.edges()
            cross_edges = torch.zeros(g.num_edges(), dtype=torch.bool)
            
            for mask1, mask2 in itertools.permutations([train_mask, val_mask, test_mask], 2):
                cross_edges |= mask1[srcs] & mask2[dsts]
                
            assert cross_edges.sum().item() == 0
            
        g = dgl.add_self_loop(g)
        self.prop_feat(g, args.nlayers_prop)
        g.ndata["prop_feat"] = g.ndata[f"prop_feat_{args.nlayers_prop}"]
        
        filepath = f"buffer/{args.dataset}-{args.nlayers_prop_eval}hop-bothnorm-{args.alpha_prop}alpha-feat.pt"
        if args.backbone_eval == "sgc":
            g.ndata["prop_feat_eval"] = sign_pre_compute(g, g.ndata["feat"], args.nlayers_prop_eval)[-1]
            torch.save(g.ndata["prop_feat_eval"], filepath)
            
        filepath = f"buffer/{args.dataset}-{args.nlayers_prop}hop-rightnorm-{args.alpha_prop}alpha-label.pt"
        oh_labels = torch.zeros(n_orig, self.n_class)
        oh_labels[torch.arange(n_orig), g.ndata["label"]] = 1
        oh_labels[g.ndata["val_mask"]] = 0
        oh_labels[g.ndata["test_mask"]] = 0
        g.ndata["prop_label_oh"] = oh_labels
        
        g.ndata["prop_label_oh"] = sign_pre_compute(
            g, g.ndata["prop_label_oh"], args.nlayers_prop, "right", args.alpha_prop
        )[-1]
        torch.save(g.ndata["prop_label_oh"], filepath)
        
        self.orig_g = g = g.to(device)
        model_path = f"buffer/{args.dataset}-teacher-{args.backbone_eval}.pt"
        mean, std, self.expert_model = self.test_with_val(args.backbone_eval, train_on_original=True)
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        torch.save(self.expert_model, model_path)
        
        if args.backbone_eval == "gcn":
            acc_train, acc_val, acc_test, orig_logits = eval_gcn(g, self.expert_model, args, return_mode="logit")
        elif args.backbone_eval == "sgc":
            acc_train, acc_val, acc_test, orig_logits = eval_mlp(g, self.expert_model, args, return_mode="logit")
            
        self.expert_logits = orig_logits
        self.expert_pred = expert_pred = orig_logits.argmax(dim=1)
        
        g.ndata["pseudo_label"] = g.ndata["label"].clone()
        g.ndata["pseudo_label"][g.ndata["val_mask"]] = self.n_class + 1  
        g.ndata["pseudo_label"][g.ndata["test_mask"]] = self.n_class + 1  
        g.ndata["pseudo_label"][g.ndata["val_mask"]] = expert_pred[g.ndata["val_mask"]]
        g.ndata["pseudo_label"][g.ndata["test_mask"]] = expert_pred[g.ndata["test_mask"]]
        
        self.label_pred_mat = [[[] for _ in range(self.n_class)] for _ in range(self.n_class)]
        
        if args.use_test:
            g.ndata["pseudo_train_mask"] = self.idx_to_mask(torch.arange(n_orig))
        else:
            g.ndata["pseudo_train_mask"] = g.ndata["train_mask"]
            
        stat_idx = self.mask_to_idx(g.ndata["pseudo_train_mask"])
        
        for i in stat_idx:
            t, p = g.ndata["pseudo_label"][i].item(), expert_pred[i].item()
            self.label_pred_mat[t][p].append(i.item())
            
        self.orig_class_indices = {}
        for c in range(self.n_class):
            self.orig_class_indices[c] = functools.reduce(lambda x, y: x + y, self.label_pred_mat[c])
            
        self.opts = {}
        self.adj_syn = to_scipy(torch.eye(self.n_syn))
        self.feat_syn = torch.FloatTensor(self.n_syn, self.n_feat).to(device)
        self.labels_syn = torch.LongTensor(self.generate_labels_syn()).to(device)
        self.sampling_matrix = torch.rand(size=(n_syn, n_orig), dtype=torch.float, requires_grad=True, device=device)

    def prop_feat(self, g, nlayers_prop=None):
        args = self.args
        if nlayers_prop is None:
            nlayers_prop = args.nlayers_prop
            
        filepath = f"buffer/{args.dataset}-{nlayers_prop}hop-{args.norm_prop}norm-{args.alpha_prop}alpha-feat.pt"
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        g.ndata[f"prop_feat_{nlayers_prop}"] = sign_pre_compute(  
            g, g.ndata["feat"], args.nlayers_prop, norm=args.norm_prop, alpha=args.alpha_prop
        )[-1]
        torch.save(g.ndata[f"prop_feat_{nlayers_prop}"], filepath)

    def generate_labels_syn(self):
        g = self.orig_g
        labels = g.ndata["label"][g.ndata["train_mask"]]
        counter = Counter(labels.cpu().numpy())
        num_class_dict = {}
        sorted_counter = sorted(counter.items(), key=lambda x: x[1])  
        sum_ = 0
        labels_syn = []
        self.syn_class_indices = {}
        
        for ix, (c, num) in enumerate(sorted_counter):
            if ix == len(sorted_counter) - 1:  
                num_class_dict[c] = self.n_syn - sum_
                self.syn_class_indices[c] = [
                    len(labels_syn),
                    len(labels_syn) + num_class_dict[c],
                ]
                labels_syn += [c] * num_class_dict[c]
            else:
                if num < 1:
                    num_class_dict[c] = 0  
                else:
                    num_class_dict[c] = max(
                        int(num * self.reduction_rate), 1
                    )  
                sum_ += num_class_dict[c]
                self.syn_class_indices[c] = [
                    len(labels_syn),
                    len(labels_syn) + num_class_dict[c],
                ]
                labels_syn += [c] * num_class_dict[c]
                
        self.num_class_dict = num_class_dict
        assert self.n_syn == len(labels_syn), f"{self.n_syn} != {len(labels_syn)}"
        return labels_syn

    def idx_to_mask(self, idx):  
        device = self.device
        n = self.n_orig
        mask = torch.zeros(n, dtype=torch.bool, device=device)
        mask[idx] = True
        return mask

    def mask_to_idx(self, mask):
        return mask.nonzero().squeeze()

    def train(self, verbose=True):
        args = self.args
        device = self.device
        n_orig = self.n_orig
        n_syn = self.n_syn
        n_feat = self.n_feat
        n_cls = self.n_class
        syn_class_indices = self.syn_class_indices
        orig_class_indices = self.orig_class_indices
        g = self.orig_g
        label_pred_mat = self.label_pred_mat
        
        adjust_d = self.select_orig()
        self.feat_syn = adjust_d["prop_feat"]
        self.adj_syn = adjust_d["adj"]
        self.labels_syn = adjust_d["label"]
        
        if "prop_feat_extra" in adjust_d:
            self.feat_syn = torch.cat([adjust_d["prop_feat"], adjust_d["prop_feat_extra"]], dim=0)
            self.labels_syn = torch.cat([adjust_d["label"], adjust_d["label_extra"]], dim=0)
            n_syn_extra = adjust_d["prop_feat_extra"].shape[0]
            self.adj_syn = to_scipy(torch.eye(n_syn + n_syn_extra))
            
        mean, std, _ = self.test_with_val(args.backbone_eval)
        self.save(suffix="-init")
        
        if args.adjuster:
            adjuster_epochs = args.epochs_adjust
            BS = args.bs_adjust
            n_pos = args.n_pos_adjust  
            n_neg = args.n_neg_adjust
            lr_adjuster = args.lr_adjust
            hidden_adjuster = args.hidden_adjust
            es_cnt = 0
            es_tol = args.es_adjust
            num_warmup_steps = 50
            
            if args.adjuster_model == "mlp":
                model_adjuster = MLPAdapter(
                    n_feat,
                    n_feat,
                    hidden_adjuster,
                    nlayers=args.nlayers_adjust,
                    dropout=args.dropout_adjust,
                    dropout_input=args.dropout_input_adjust,
                    with_bn=args.bn_adjust,
                    residual_ratio=args.residual_ratio_adjust,
                    with_inout_ln=args.inout_ln_adjust,
                    args=args,
                ).to(device)
                
            optimizer = optim.AdamW(model_adjuster.parameters(), lr=lr_adjuster)
            scheduler = get_constant_schedule_with_warmup(optimizer, num_warmup_steps=num_warmup_steps)
            
            best_feat_syn = self.feat_syn.clone()
            best_epoch = 0
            best_val_acc = mean[1]
            final_mean, final_std = mean, std
            
            for epoch in range(1, adjuster_epochs + 1):
                model_adjuster.train()
                idx = self.mask_to_idx(g.ndata["pseudo_train_mask"])  
                idx = idx[torch.randperm(idx.shape[0])]
                bs = min(BS, len(idx))
                anchor_feat = g.ndata["prop_feat"][idx[:bs]]  
                anchor_labels = g.ndata["pseudo_label"][idx[:bs]]
                pos_idx = -torch.ones_like(anchor_labels)
                
                for c in self.num_class_dict.keys():
                    mask = anchor_labels == c
                    num_c = mask.sum()
                    pos_idx[mask] = torch.randint(syn_class_indices[c][0], syn_class_indices[c][1], [num_c]).to(device)
                    
                neg_idx = torch.randint(0, n_syn, [bs, n_neg]).to(device)
                adjusted_feats = model_adjuster(adjust_d)
                pos_h = adjusted_feats[pos_idx]
                neg_h = adjusted_feats[neg_idx]
                pos_logits = (anchor_feat * pos_h).sum(dim=1)
                neg_logits = (anchor_feat.unsqueeze(1) * neg_h).sum(dim=2).view(-1)
                
                loss_func = nn.BCEWithLogitsLoss(reduction="none")  
                pos_losses = loss_func(pos_logits, torch.ones_like(pos_logits))
                neg_losses = loss_func(neg_logits, torch.zeros_like(neg_logits))
                
                if not args.diversity_adjust:
                    neg_labels = self.labels_syn[neg_idx]
                    mask = (neg_labels != anchor_labels.unsqueeze(1)).view(-1)
                    neg_losses = neg_losses[mask]  
                    
                loss = pos_losses.mean() + neg_losses.mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                
                if epoch % args.eval_interval == 0:
                    print(f"adjust epoch {epoch}")
                    model_adjuster.eval()
                    
                    with torch.no_grad():
                        self.feat_syn = model_adjuster(adjust_d)
                        self.feat_syn = self.feat_syn.detach()
                        if "prop_feat_extra" in adjust_d:
                            self.feat_syn = torch.cat([self.feat_syn, adjust_d["prop_feat_extra"]], dim=0)
                            
                    mean, std, _ = self.test_with_val(args.backbone_eval)
                    val_acc = mean[1]
                    
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        final_mean, final_std = mean, std
                        self.save(suffix="-adjusted")
                        best_feat_syn = self.feat_syn.clone()
                        best_epoch = epoch
                        es_cnt = 0
                    else:
                        es_cnt += 1
                        if es_cnt > es_tol:
                            break
                            
            self.feat_syn = best_feat_syn
            mean, std = final_mean, final_std
            print(f"val acc: {best_val_acc:.4f}")
            
        return mean, std

    def test_with_val(
        self,
        backbone,
        train_on_original=False,
        return_mode="acc",
    ):
        args = self.args
        runs = self.args.eval_runs
        if train_on_original:
            runs = 1
            
        device = self.device
        val_g = self.orig_g
        
        if train_on_original:
            train_g = self.orig_g
        else:
            features, labels, adj = self.feat_syn.detach(), self.labels_syn, self.adj_syn
            train_g = dgl.from_scipy(adj).to(device)
            train_g.ndata["feat"] = train_g.ndata["prop_feat_eval"] = features  
            train_g.ndata["label"] = labels
            train_g.ndata["train_mask"] = torch.ones(features.size(0), dtype=torch.bool, device=device)
            
        results = []
        
        for i in range(runs):
            if backbone == "gcn":
                model = GCN_DGL(
                    self.n_feat,
                    self.n_class,
                    args.hidden_eval,
                    nlayers=args.nlayers_prop_eval,
                    dropout=args.dropout_eval,
                    dropout_input=args.dropout_input_eval,
                    with_bn=args.bn_eval,
                ).to(device)
                acc_train, acc_val, acc_test = train_gcn(train_g, val_g, model, args)
            elif backbone == "sgc":
                model = MyMLP(
                    self.n_feat,
                    self.n_class,
                    args.hidden_eval,
                    args.nlayers_tsfm_eval,
                    dropout=args.dropout_eval,
                    dropout_input=args.dropout_input_eval,
                    with_bn=args.bn_eval,
                ).to(device)
                acc_train, acc_val, acc_test = train_mlp(train_g, val_g, model, args)
                
            results.append((acc_train, acc_val, acc_test))
            
        results = np.array(results)
        results *= 100
        accs = results.mean(0)
        stds = results.std(0)
        
        with np.printoptions(precision=1, floatmode="fixed"):
            print(f"eval acc: {accs}")
            
        if return_mode == "acc":
            return accs.tolist(), stds.tolist(), model

    def save(self, suffix=""):
        args = self.args
        
        if args.save:
            torch.save(
                self.feat_syn,
                f"buffer/save-{args.dataset}-{args.reduction_rate}-feat_syn{suffix}.pt",
            )
            torch.save(
                self.labels_syn,
                f"buffer/save-{args.dataset}-{args.reduction_rate}-labels_syn{suffix}.pt",
            )

    def select_orig(self):
        args = self.args
        mode = args.select_mode
        g = self.orig_g
        label_pred_mat = self.label_pred_mat
        device = self.device
        syn_class_indices = self.syn_class_indices
        n_feat = self.n_feat
        K = args.meank
        
        features = g.ndata["prop_feat"]
        labels = g.ndata["pseudo_label"]
        train_mask = g.ndata["pseudo_train_mask"]  
        n_orig = g.ndata["pseudo_train_mask"].sum().item()
        n_syn = self.n_syn
        
        sampled_idxes = [[] for _ in range(self.n_syn)]  
        
        for c in range(self.n_class):
            if mode == "random":
                idx = self.mask_to_idx(train_mask & (labels == c))
                try:
                    idx = idx[torch.randperm(idx.shape[0])]
                except:
                    continue
            elif mode == "correct":
                idx = torch.LongTensor(label_pred_mat[c][c]).to(device)
                idx = idx[torch.randperm(idx.shape[0])]
            elif mode == "high-degree":
                idx = self.mask_to_idx(train_mask & (labels == c))
                deg = g.in_degrees(idx)
                idx = idx[torch.argsort(deg, descending=True)]
                
            cls_mean = features[idx].mean(dim=0)
            l = len(idx)
            
            if l == 0:
                idx = self.mask_to_idx(train_mask & (labels == c))  
                try:
                    l = len(idx)
                except:
                    l = 0
                if l == 0:
                    continue
                    
            n_syn_c = syn_class_indices[c][1] - syn_class_indices[c][0]
            
            if K > 0:
                for i in range(n_syn_c):
                    idx_k = [idx[j % l].item() for j in range(i * K, (i + 1) * K)]  
                    syn_i = syn_class_indices[c][0] + i
                    sampled_idxes[syn_i].extend(idx_k)
            else:
                from sklearn.cluster import KMeans
                kmeans = KMeans(n_clusters=n_syn_c, n_init=1).fit(features[idx].cpu().numpy())
                for i in range(n_syn_c):
                    idx_k = kmeans.labels_ == i
                    syn_i = syn_class_indices[c][0] + i
                    sampled_idxes[syn_i].extend(idx_k)
                    
        d = {
            "label": self.labels_syn,
            "adj": to_scipy(torch.eye(n_syn)),
        }
        
        i = args.nlayers_prop
        d[f"prop_feat_{i}"] = torch.randn(n_syn, n_feat, device=device)
        
        for syn_i in range(len(sampled_idxes)):
            if len(sampled_idxes[syn_i]) == 0:
                continue
            d[f"prop_feat_{i}"][syn_i] = g.ndata[f"prop_feat_{i}"][sampled_idxes[syn_i]].mean(dim=0)
            
        d[f"orig_prop_feat_{i}"] = g.ndata[f"prop_feat_{i}"]
        d["prop_feat"] = d[f"prop_feat_{args.nlayers_prop}"]
        d["orig_prop_feat"] = d[f"orig_prop_feat_{args.nlayers_prop}"]
        
        if args.rand_init:
            d["prop_feat"] = torch.randn_like(d["prop_feat"])
            d[f"prop_feat_{args.nlayers_prop}"] = torch.randn_like(d[f"prop_feat_{args.nlayers_prop}"])
            
        return d

    def get_discrete_sampling_matrix(self, mat, inference):
        if not hasattr(self, "cnt"):
            self.cnt = 0
            
        if not inference:
            n_syn = self.n_syn
            n_orig = self.n_orig
            epsilon = torch.rand((n_syn, n_orig)).to(self.device)
            tmp = torch.log(epsilon) - torch.log(1 - epsilon)
            self.tmp = tmp
            mat = tmp + mat
            t0 = 1
            tt = 0.01
            end_iter = 1000
            t = t0 * (tt / t0) ** (self.cnt / end_iter)
            
            if self.cnt == end_iter:
                print("===reached the end of anealing...")
                
            self.cnt += 1
            t = max(t, tt)
            mat = torch.sigmoid(mat / t)
        else:
            mat = torch.sigmoid(mat)
            mat[mat > 0.5] = 1
            mat[mat <= 0.5] = 0
            
        return mat
