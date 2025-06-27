from deeprobust.graph.data import Dataset
import os
import numpy as np
import random
import time
import argparse
import torch
import torch.nn.functional as F
import wandb
import yaml
from utils import setup_logger
from utils_graphsaint import DataGraphSAINT
from utils_dgl import get_dataset
import utils_pyg
from agent_prototype import Prototype
from datetime import datetime
import sys

logger = setup_logger()


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--dataset", type=str, default="ogbn-arxiv")
    parser.add_argument("--reduction_rate", type=float, default=0.005)  
    parser.add_argument("--transductive", type=int, default=1)
    parser.add_argument("--n_syn", type=int, default=0)
    parser.add_argument("--n_runs", type=int, default=1)
    parser.add_argument("--save", type=int, default=0)
    parser.add_argument("--wandb", type=int, default=0)
    parser.add_argument("--eval_interval", type=int, default=10)
    parser.add_argument("--eval_runs", type=int, default=3)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--force_train_expert", type=int, default=1)
    parser.add_argument("--norm_feat", type=int, default=1)
    parser.add_argument("--std_feat", type=int, default=0)
    parser.add_argument("--nlayers_prop", type=int, default=2)  
    parser.add_argument("--norm_prop", type=str, default="both")
    parser.add_argument("--alpha_prop", type=float, default=0)
    parser.add_argument("--meank", type=int, default=10)
    parser.add_argument("--select_mode", type=str, default="correct")
    parser.add_argument("--rand_init", type=int, default=0)
    parser.add_argument("--use_test", type=int, default=0)
    parser.add_argument("--pseudo_source", type=str, default="pred")  
    parser.add_argument("--structure", type=int, default=0)
    parser.add_argument("--backbone_eval", type=str, default="gcn")  
    parser.add_argument("--nlayers_prop_eval", type=int, default=2)
    parser.add_argument("--nlayers_tsfm_eval", type=int, default=1)  
    parser.add_argument("--hidden_eval", type=int, default=256)  
    parser.add_argument("--epochs_eval", type=int, default=600)
    parser.add_argument("--lr_eval", type=float, default=1e-2)
    parser.add_argument("--wd_eval", type=float, default=5e-4)
    parser.add_argument("--dropout_eval", type=float, default=0.5)
    parser.add_argument("--dropout_input_eval", type=float, default=0.0)
    parser.add_argument("--bn_eval", type=int, default=0)
    
    parser.add_argument("--adjuster", type=int, default=1)
    parser.add_argument("--adjuster_model", type=str, default="mlp")  
    parser.add_argument("--bs_adjust", type=int, default=100000)
    parser.add_argument("--epochs_adjust", type=int, default=5000)
    parser.add_argument("--nlayers_adjust", type=int, default=2)
    parser.add_argument("--n_neg_adjust", type=int, default=10)
    parser.add_argument("--n_pos_adjust", type=int, default=1)
    parser.add_argument("--wd_adjust", type=float, default=0)
    parser.add_argument("--n_head_adjust", type=int, default=2)
    parser.add_argument("--dropout_adjust", type=float, default=0.5)
    parser.add_argument("--dropout_input_adjust", type=float, default=0.0)
    parser.add_argument("--lr_adjust", type=float, default=1e-3)
    parser.add_argument("--bn_adjust", type=int, default=0)
    parser.add_argument("--es_adjust", type=int, default=10)
    parser.add_argument("--diversity_adjust", type=int, default=1)
    parser.add_argument("--inout_ln_adjust", type=int, default=0)
    parser.add_argument("--hidden_adjust", type=int, default=128)
    parser.add_argument("--residual_ratio_adjust", type=float, default=0.0)
    parser.add_argument("--feat_noise", type=float, default=0)
    
    return parser


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)  
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False


def main(args):
    exp_name = f"{args.dataset}-r{args.reduction_rate}-{args.backbone_eval}"
    proj_name = f"GCPA-{exp_name}"
    train_accs, val_accs, test_accs = [], [], []
    train_stds, val_stds, test_stds = [], [], []
    
    with wandb.init(project=proj_name, config=args, mode="online" if args.wandb else "disabled"):
        for seed in range(1, args.n_runs + 1):
            args = wandb.config
            torch.cuda.set_device(args.gpu_id)
            set_seed(seed)
            
            data = get_dataset(args)
            agent = Prototype(data, args, device="cuda")
            mean_acc, std_acc = agent.train()
            
            train_acc, val_acc, test_acc = mean_acc[0], mean_acc[1], mean_acc[2]
            train_std, val_std, test_std = std_acc[0], std_acc[1], std_acc[2]
            
            train_accs.append(train_acc)
            val_accs.append(val_acc)
            test_accs.append(test_acc)
            train_stds.append(train_std)
            val_stds.append(val_std)
            test_stds.append(test_std)
            
            print(f"seed {seed}: [{train_acc:.2f},{val_acc:.2f},{test_acc:.2f}]")
            
        if args.n_runs > 1:
            train_accs, val_accs, test_accs = np.array(train_accs), np.array(val_accs), np.array(test_accs)
            train_acc, train_std = train_accs.mean(), train_accs.std()
            val_acc, val_std = val_accs.mean(), val_accs.std()
            test_acc, test_std = test_accs.mean(), test_accs.std()
        else:
            train_acc, train_std = train_accs[0], train_stds[0]
            val_acc, val_std = val_accs[0], val_stds[0]
            test_acc, test_std = test_accs[0], test_stds[0]


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()
    config = {}
    
    if args.config:
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
            
    explicit_args = set()
    argv = sys.argv[1:]
    i = 0
    
    while i < len(argv):
        arg = argv[i]
        if arg.startswith("--"):
            key = arg.lstrip("-").split("=")[0]
            explicit_args.add(key)
            if "=" not in arg and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                i += 1
        i += 1
        
    for key, value in vars(args).items():
        if key in explicit_args:
            config[key] = value
            
    for key, value in config.items():
        setattr(args, key, value)
        
    args.wd_eval = float(args.wd_eval)
    main(args)
