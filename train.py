import sys, random
import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from src.network import Network, EnergyScoreNet, BaseEncoder
from src.ssl import pred_dict, pretrain_algo 
from train_utils import yaml_loader, model_optimizer, progress, format_time, \
                        loss_function, load_dataset, get_tsne_knn_logreg
from test import train_linear_probe
import torch.multiprocessing as mp 
from torch.nn.parallel import DistributedDataParallel as DDP 
from torch.distributed import init_process_group, destroy_process_group
import os, copy
import argparse
import json, time
import itertools 
import gc, traceback

def get_args():
    parser = argparse.ArgumentParser(description="Training script")

    # basic experiment settings
    parser.add_argument("--config", type=str, default = "configs/nodel.c10.yaml", required=True, help="config file")
    parser.add_argument("--dataset", type=str, default = "cifar10", required=True, help="dataset name")
    parser.add_argument("--save_path", type=str, default="model.pth", required=True, help="path to save model")
    parser.add_argument("--gpu", type=int, default = 0, help="gpu_id")
    parser.add_argument("--model", type=str, default="resnet50", help="resnet18/resnet50")
    parser.add_argument("--verbose", action="store_true", help="verbose or not")
    parser.add_argument("--epochs", type=int, default = None, help="epochs for SSL pretraining")
    parser.add_argument("--epochs_lin", type=int, default = None, help="epochs for linear probing")
    parser.add_argument("--opt", type=str, default=None, help="SGD/ADAM/AdamW")
    parser.add_argument("--lr", type=float, nargs="+", default=None, help="lr(s) for SSL")
    parser.add_argument("--wd", type=float, nargs="+", default=None, help="weight decay(s) for SSL")
    parser.add_argument("--bs", type=int, nargs="+", default=None, help="batch size(s) per gpu")
    # parser.add_argument("--linear_lr", type=float, default = None, help="lr for linear probing")
    ## NODEL / CARL
    parser.add_argument("--ode_steps", type=int, default = None, help="steps to return from ODE solver")
    # DARe
    parser.add_argument("--vae_out", type=int, default = None, help="out dimension for vae for DAiLEMa")
    # ScAlRe / LEMa
    parser.add_argument("--net_type", type=str, default = None, help="net type: score / energy")
    parser.add_argument("--langevin_steps", type=int, default = None, help="steps for Langevin dynamics for ScAlRe")
    parser.add_argument("--warmup_epochs", type=int, default = None, help="warmup epochs before starting ScAlRe")
    # evaluation 
    # parser.add_argument("--mlp_type", type=str, default=None, help="hidden/linear")
    parser.add_argument("--test", action="store_true", help="test or not")
    parser.add_argument("--knn", action="store_true", help="evaluate knn or not")
    parser.add_argument("--lreg", action="store_true", help="evaluate logistic regression or not")
    parser.add_argument("--linprobe", action="store_true", help="evaluate linear probing or not ")
    parser.add_argument("--tsne", action="store_true", help="get test tsne or not")
    parser.add_argument("--nw", type=int, default = 4, help="num workers for dataloading")
    parser.add_argument("--pf", type=int, default = 4, help="prefetch factor for dataloading")
    parser.add_argument("--distributed", action="store_true", help="distributed training")
    parser.add_argument("--data_path", type=str, default=None, help="path to dataset")

    args = parser.parse_args()
    return args

def ddp_setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = "4084"
    init_process_group(backend = 'nccl', rank = rank, world_size = world_size)

def train_network(**kwargs):
    train_algo = kwargs['train_algo']
    kwargs.pop("train_algo")
    model = pretrain_algo[train_algo](**kwargs)
    return model 

def main_single(config, args):
    train_algo = config['train_algo']

    model = Network(**config['model_params'])
    print(model)
    print(f"NOC: {config['dataset'][args.dataset]['num_classes']}")

    optimizer = model_optimizer(model, config['opt'], **config['opt_params'])
    opt_lr_schedular = optim.lr_scheduler.CosineAnnealingLR(optimizer, **config['schedular_params'])

    loss = loss_function(loss_type = config['loss'], **config.get('loss_params', {}))
    print(f"loss: {loss}")
            
    train_dl, train_dl_mlp, test_dl, train_ds, test_ds = load_dataset(
        dataset_name = args.dataset,
        distributed = False,
        **config["dataset"][args.dataset]["params"])
    
    print(f"# of Training Images: {len(train_ds)}")
    print(f"# of Testing Images: {len(test_ds)}")


    return_logs = config['return_logs']
    eval_every = config['eval_every']
    n_epochs = config['n_epochs']
    n_epochs_mlp = config['n_epochs_mlp']
    device = config['gpu_id']

    tsne_name = "_".join(config["model_save_path"].split('/')[-1].split('.')[:-1]) + ".png"
    
    ## defining parameter configs for each training algorithm

    param_config = {"train_algo": train_algo, "model": model, "train_loader": train_dl,
        "lossfunction": loss, "optimizer": optimizer, "opt_lr_schedular": opt_lr_schedular, "progress": progress,
        "n_epochs": n_epochs, "device_id": device, "eval_id": device, "return_logs": return_logs}
    
    if train_algo in ["byol-sc", "byol"]:
        target_net = Network(**config['model_params'])
        target_net.load_state_dict(model.state_dict())
        target_net.pred = None # no predictor for target network 
        ema_tau = config['ema_tau']

        param_config.pop("model")
        param_config["online_model"] = model 
        param_config["target_model"] = target_net 
        param_config["ema_beta"] = ema_tau

    if train_algo in ["scalre", "bt-sc", "simsiam-sc", "byol-sc", "vicreg-sc"]:
        energy_model = EnergyScoreNet(model.ci, **config["energy_model_params"])
        energy_optimizer = model_optimizer(energy_model, config["energy_opt"], **config["energy_model_opt_params"])
        
        param_config["energy_model"] = energy_model
        param_config["energy_optimizer"] = energy_optimizer

    if not os.path.exists(config["model_save_path"]):
        pt1 = time.perf_counter()
        final_model = train_network(**param_config)
        pt2 = time.perf_counter()
        print(f"pretraining time: {format_time(pt2 - pt1)}")

        torch.save(final_model.base_encoder.state_dict(), config["model_save_path"])
        print("Model weights saved")

    print(model.base_encoder.load_state_dict(torch.load(config["model_save_path"], map_location="cpu")))
    lpt1 = time.perf_counter()
    lp_output = train_linear_probe(
            pretrain_model=model.base_encoder,
            train_loader=train_dl_mlp,
            test_loader=test_dl,
            num_classes=config["dataset"][args.dataset]["num_classes"],
            device=device,
            epochs=n_epochs_mlp,
            eval_every=eval_every,
            return_logs=return_logs,
            learning_rates = [0.1, 1.0, 2.0, 3.0, 5.0]
        )

    test_config = {"model": model.base_encoder, "train_loader": train_dl_mlp, "test_loader": test_dl, 
                    "device": device, "return_logs": return_logs, "umap": False, "cmet": True, "k": [5,10,20,50,100,200],
                    "tsne": args.dataset=="cifar10", "knn": True, "log_reg": False, "tsne_name": tsne_name}
    
    output = get_tsne_knn_logreg(**test_config)
    for key, value in output.items():
        print(f"{key}: {value:.3f}")
    lpt2 = time.perf_counter()

    # print(f"pretraining time: {format_time(pt2 - pt1)}")
    print(f"linear probing time: {format_time(lpt2 - lpt1)}")
    # print(f"knn_acc: {output['knn_acc']:.3f}, log_reg_acc: {output['lreg_acc']:.3f}")

    final_output = {
        "lp_best": float(lp_output["best_acc_lp"]),
        "lp_best_hparams": lp_output["best_hparams_lp"],
        "knn_acc": {k: float(v) for k, v in output.items()},
        "pretrain_params": config["params_pretrain"],
    }

    return final_output 

def build_configs(args):
    configs = {}
    config = yaml_loader(args.config)

    config["config"] = args.config
    config['gpu_id'] = args.gpu
    config['model_params']['model_name'] = args.model
    config["return_logs"] = args.verbose
    config["dataset"][args.dataset]["params"]["num_workers"] = args.nw
    config["dataset"][args.dataset]["params"]["prefetch_factor"] = args.pf

    if args.data_path:
        config["dataset"][args.dataset]["params"]["data_dir"] = args.data_path
    if args.dataset == "img100":
        config["model_params"]["large"] = True
    if args.opt:
        config["opt"] = args.opt
        if args.opt in ["ADAM", "AdamW"]:
            config["opt_params"].pop("momentum", -1)
            config["opt_params"].pop("nesterov", -1)
    if args.epochs:
        config["n_epochs"] = args.epochs
        config["schedular_params"]["T_max"] = args.epochs
    if args.epochs_lin:
        config["n_epochs_mlp"] = args.epochs_lin
    if args.ode_steps:
        config["model_params"]["ode_steps"] = args.ode_steps
    if args.vae_out:
        config["model_params"]["vae_out"] = args.vae_out
    if args.net_type:
        config["energy_model_params"]["net_type"] = args.net_type
    if args.langevin_steps:
        config["energy_model_params"]["steps"] = args.langevin_steps

    # (bs, lr, wd)
    bs = [config["dataset"][args.dataset]["params"]["batch_size"]]
    lr = [config["opt_params"]["lr"]]
    wd = [config["opt_params"]["weight_decay"]]
    if args.bs: 
        bs = args.bs
    if args.lr: 
        lr = args.lr
    if args.wd: 
        wd = args.wd

    bslrwd = list(itertools.product(bs, lr, wd))
    grid = [{"bs": b, "lr": l, "wd": w} for (b, l, w) in bslrwd]
    ws = torch.cuda.device_count() if args.distributed else 1

    for g in grid:
        g_config = copy.deepcopy(config)
        g_config["opt_params"]["lr"] = g["lr"] * g["bs"] * ws / 256.0 
        g_config["opt_params"]["weight_decay"] = g["wd"]
        g_config["dataset"][args.dataset]["params"]["batch_size"] = g["bs"]
        save_path = '.'.join(args.save_path.split('.')[:-1]) + f".bs{g['bs']}_lr{g['lr']:.4f}_wd{g['wd']:.8f}.pth"
        g_config["model_save_path"] = os.path.join(config.get("model_save_path", "saved_models"), save_path)
        g_config["params_pretrain"] = g
        configs[f"bs{g['bs']}_lr{g['lr']:.4f}_wd{g['wd']:.8f}"] = g_config

    return configs 

if __name__ == "__main__":
    # editing config based on arguments 

    t1 = time.perf_counter()

    args = get_args()
    configs = build_configs(args)

    os.makedirs("grid_search_json", exist_ok=True)

    json_file = '.'.join(args.save_path.split('.')[:-1]) + ".json"
    json_path = os.path.join("grid_search_json", json_file)
    print(f"JSON path: {json_path}")
    print(f"sweeping for {len(configs)} configs")
    
    # setting seeds 
    all_config_outputs = {}
    
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            all_config_outputs = json.load(f)

    for name, config in configs.items():
        print(f"===============>>>> Running config: {name}")

        random.seed(config["SEED"])
        np.random.seed(config["SEED"])
        torch.manual_seed(config["SEED"])
        torch.cuda.manual_seed(config["SEED"])

        print("environment: ")
        print(f"YAML: {args.config}")
        for key, value in config.items():
            print(f"==> {key}: {value}")

        print("-"*50)

        try:
            if name in all_config_outputs: 
                print(f"Config {name} already exists in JSON. Skipping...")
                continue
            output_for_cur_config = main_single(config, args)
            all_config_outputs[name] = output_for_cur_config
            with open(json_path, 'w') as f:
                json.dump(all_config_outputs, f, indent=4)
        except Exception:
            traceback.print_exc()
        gc.collect(); torch.cuda.empty_cache()

    for all_outputs in all_config_outputs.values():
        print(f"====>>> {all_outputs['pretrain_params']}")
        print(all_outputs)

    print("best of the best")
    best_params = max(all_config_outputs.items(), key=lambda x: x[1]["lp_best"])
    print(best_params[0])
    print(best_params[1])

    t2 = time.perf_counter()

    print(f"Total time taken: {format_time(t2 - t1)}")