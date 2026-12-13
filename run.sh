#!/bin/bash 

######################## 800 epochs updated experiments (r18) ####################### 
###############################################################################

# barlow twins experiments 

# nohup python train.py --config configs/bt.yaml --dataset cifar10 --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100 --save_path bt.c10.r18.pth > logs/bt.c10.r18.log &

# nohup python train.py --config configs/bt.yaml --dataset cifar100 --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100  --save_path bt.c100.r18.pth > logs/bt.c100.r18.log &

# nohup python train.py --config configs/bt.sc.yaml --dataset cifar10 --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100 --net_type energy --save_path bt.en.c10.r18.pth > logs/bt.en.c10.r18.log &

# nohup python train.py --config configs/bt.sc.yaml --dataset cifar10 --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100 --net_type score --save_path bt.sc.c10.r18.pth > logs/bt.sc.c10.r18.log &

# nohup python train.py --config configs/bt.sc.yaml --dataset cifar100 --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100 --net_type energy --save_path bt.en.c100.r18.pth > logs/bt.en.c100.r18.log &

# nohup python train.py --config configs/bt.sc.yaml --dataset cifar100 --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100 --net_type score --save_path bt.sc.c100.r18.pth > logs/bt.sc.c100.r18.log &

# nohup python train.py --config configs/bt.yaml --dataset timg --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100 --lr 0.2 --save_path bt.timg.r18.pth > logs/bt.timg.r18.log &

# nohup python train.py --config configs/bt.sc.yaml --dataset timg --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100 --lr 0.2 --net_type energy --save_path bt.en.timg.r18.pth > logs/bt.en.timg.r18.log &

# nohup python train.py --config configs/bt.sc.yaml --dataset timg --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100 --lr 0.2 --net_type score --save_path bt.sc.timg.r18.pth > logs/bt.sc.timg.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python train.py --config configs/bt.yaml --dataset img100 --gpu 0 --model resnet18 --epochs 400 --epochs_lin 100 --lr 0.2 --bs 256 --nw 4 --pf 2 --save_path bt.i100.r18.pth > logs/bt.i100.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python train.py --config configs/bt.sc.yaml --dataset img100 --gpu 0 --model resnet18 --epochs 400 --epochs_lin 100 --lr 0.2 --bs 256 --nw 4 --pf 2 --net_type energy --save_path bt.en.i100.r18.pth > logs/bt.en.i100.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python train.py --config configs/bt.sc.yaml --dataset img100 --gpu 0 --model resnet18 --epochs 400 --epochs_lin 100 --lr 0.2 --bs 256 --nw 4 --pf 2 --net_type score --save_path bt.sc.i100.r18.pth > logs/bt.sc.i100.r18.log &

# vicreg experiments 

# nohup python train.py --config configs/vicreg.yaml --dataset cifar10 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --opt LARS --save_path vicreg.c10.r18.pth > logs/vicreg.c10.r18.log &

# nohup python train.py --config configs/vicreg.yaml --dataset cifar100 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --opt LARS --save_path vicreg.c100.r18.pth > logs/vicreg.c100.r18.log &

# nohup python train.py --config configs/vicreg.sc.yaml --dataset cifar10 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --opt LARS --net_type energy --save_path vicreg.en.c10.r18.pth > logs/vicreg.en.c10.r18.log &

# nohup python train.py --config configs/vicreg.sc.yaml --dataset cifar10 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --opt LARS --net_type score --save_path vicreg.sc.c10.r18.pth > logs/vicreg.sc.c10.r18.log &

# nohup python train.py --config configs/vicreg.sc.yaml --dataset cifar100 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --opt LARS --net_type energy --save_path vicreg.en.c100.r18.pth > logs/vicreg.en.c100.r18.log &

# nohup python train.py --config configs/vicreg.sc.yaml --dataset cifar100 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --opt LARS --net_type score --save_path vicreg.sc.c100.r18.pth > logs/vicreg.sc.c100.r18.log &

# nohup python train.py --config configs/vicreg.yaml --dataset timg --lr 0.2 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --opt LARS --save_path vicreg.timg.r18.pth > logs/vicreg.timg.r18.log &

# nohup python train.py --config configs/vicreg.sc.yaml --dataset timg --lr 0.2 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --opt LARS --net_type energy --save_path vicreg.en.timg.r18.pth > logs/vicreg.en.timg.r18.log &

# nohup python train.py --config configs/vicreg.sc.yaml --dataset timg --lr 0.2 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --opt LARS --net_type score --save_path vicreg.sc.timg.r18.pth > logs/vicreg.sc.timg.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python train.py --config configs/vicreg.yaml --dataset img100 --lr 0.2 --gpu 0 --model resnet18 --epochs 400 --epochs_lin 100 --opt LARS --bs 256 --nw 4 --pf 2 --save_path vicreg.i100.r18.pth > logs/vicreg.i100.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python train.py --config configs/vicreg.sc.yaml --dataset img100 --lr 0.2 --gpu 0 --model resnet18 --epochs 400 --epochs_lin 100 --opt LARS --bs 256 --nw 4 --pf 2 --net_type energy --save_path vicreg.en.i100.r18.pth > logs/vicreg.en.i100.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python train.py --config configs/vicreg.sc.yaml --dataset img100 --lr 0.2 --gpu 0 --model resnet18 --epochs 400 --epochs_lin 100 --opt LARS --bs 256 --nw 4 --pf 2 --net_type score --save_path vicreg.sc.i100.r18.pth > logs/vicreg.sc.i100.r18.log &


# simsiam experiments  

# nohup python train.py --config configs/simsiam.yaml --dataset cifar10 --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100 --save_path simsiam.c10.r18.pth > logs/simsiam.c10.r18.log &

# nohup python train.py --config configs/simsiam.yaml --dataset cifar100 --gpu 0 --model resnet18 --lr 0.08 --epochs 800 --epochs_lin 100  --save_path simsiam.c100.r18.pth > logs/simsiam.c100.r18.log &

# nohup python train.py --config configs/simsiam.sc.yaml --dataset cifar10 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --net_type energy --save_path simsiam.en.c10.r18.pth > logs/simsiam.en.c10.r18.log &

# nohup python train.py --config configs/simsiam.sc.yaml --dataset cifar10 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --net_type score --save_path simsiam.sc.c10.r18.pth > logs/simsiam.sc.c10.r18.log &

# nohup python train.py --config configs/simsiam.sc.yaml --dataset cifar100 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --lr 0.08 --net_type energy --save_path simsiam.en.c100.r18.pth > logs/simsiam.en.c100.r18.log &

# nohup python train.py --config configs/simsiam.sc.yaml --dataset cifar100 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --lr 0.08 --net_type score --save_path simsiam.sc.c100.r18.pth > logs/simsiam.sc.c100.r18.log &

# nohup python train.py --config configs/simsiam.yaml --dataset timg --gpu 2 --model resnet18 --lr 0.05 --epochs 800 --epochs_lin 100  --save_path simsiam.timg.r18.pth > logs/simsiam.timg.r18.log &

# nohup python train.py --config configs/simsiam.sc.yaml --dataset timg --gpu 2 --model resnet18 --lr 0.05 --epochs 800 --epochs_lin 100 --net_type energy --save_path simsiam.en.timg.r18.pth > logs/simsiam.en.timg.r18.log &

# nohup python train.py --config configs/simsiam.sc.yaml --dataset timg --gpu 2 --model resnet18 --lr 0.05 --epochs 800 --epochs_lin 100 --net_type score --save_path simsiam.sc.timg.r18.pth > logs/simsiam.sc.timg.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python train.py --config configs/simsiam.yaml --dataset img100 --gpu 2 --model resnet18 --lr 0.05 --epochs 400 --epochs_lin 100 --bs 256 --nw 4 --pf 2 --save_path simsiam.i100.r18.pth > logs/simsiam.i100.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python train.py --config configs/simsiam.sc.yaml --dataset img100 --gpu 2 --model resnet18 --lr 0.05 --epochs 400 --epochs_lin 100  --bs 256 --nw 4 --pf 2 --net_type energy --save_path simsiam.en.i100.r18.pth > logs/simsiam.en.i100.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python train.py --config configs/simsiam.sc.yaml --dataset img100 --gpu 2 --model resnet18 --lr 0.05 --epochs 400 --epochs_lin 100  --bs 256 --nw 4 --pf 2 --net_type score --save_path simsiam.sc.i100.r18.pth > logs/simsiam.sc.i100.r18.log &


# simclr experiments 

# nohup python train.py --config configs/simclr.yaml --dataset cifar10 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --save_path simclr.c10.r18.pth > logs/simclr.c10.r18.log &

# nohup python train.py --config configs/simclr.yaml --dataset cifar100 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --save_path simclr.c100.r18.pth > logs/simclr.c100.r18.log &

# nohup python train.py --config configs/scalre.yaml --dataset cifar10 --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100 --net_type energy --save_path scalre.en.c10.r18.pth > logs/scalre.en.c10.r18.log &

# nohup python train.py --config configs/scalre.yaml --dataset cifar10 --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100 --net_type score --save_path scalre.sc.c10.r18.pth > logs/scalre.sc.c10.r18.log &

# nohup python train.py --config configs/scalre.yaml --dataset cifar100 --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100 --net_type energy --save_path scalre.en.c100.r18.pth > logs/scalre.en.c100.r18.log &

# nohup python train.py --config configs/scalre.yaml --dataset cifar100 --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100 --net_type score --save_path scalre.sc.c100.r18.pth > logs/scalre.sc.c100.r18.log &

# nohup python train.py --config configs/simclr.yaml --dataset timg --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100 --save_path simclr.timg.r18.pth > logs/simclr.timg.r18.log &

# nohup python train.py --config configs/scalre.yaml --dataset timg --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100 --net_type energy --save_path scalre.en.timg.r18.pth > logs/scalre.en.timg.r18.log &

# nohup python train.py --config configs/scalre.yaml --dataset timg --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100 --net_type score --save_path scalre.sc.timg.r18.pth > logs/scalre.sc.timg.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python train.py --config configs/simclr.yaml --dataset img100 --gpu 0 --model resnet18 --epochs 400 --epochs_lin 100 --bs 512 --lr 0.25 --nw 4 --pf 2 --save_path simclr.i100.r18.pth > logs/simclr.i100.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python train.py --config configs/scalre.yaml --dataset img100 --gpu 0 --model resnet18 --epochs 400 --epochs_lin 100 --bs 512 --lr 0.25 --nw 4 --pf 2 --net_type energy --save_path scalre.en.i100.r18.pth > logs/scalre.en.i100.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python train.py --config configs/scalre.yaml --dataset img100 --gpu 0 --model resnet18 --epochs 400 --epochs_lin 100 --bs 512 --lr 0.25 --nw 4 --pf 2 --net_type score --save_path scalre.sc.i100.r18.pth > logs/scalre.sc.i100.r18.log &

# byol experiments 

# nohup python train.py --config configs/byol.yaml --dataset cifar10 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --save_path byol.c10.r18.pth > logs/byol.c10.r18.log &

# nohup python train.py --config configs/byol.yaml --dataset cifar100 --gpu 1 --model resnet18 --wd 1e-4 --epochs 800 --epochs_lin 100 --save_path byol.c100.r18.pth > logs/byol.c100.r18.log &

# nohup python train.py --config configs/byol.sc.yaml --dataset cifar10 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --wd 1e-6 --opt LARS --net_type energy --save_path byol.en.c10.r18.pth > logs/byol.en.c10.r18.log &

# nohup python train.py --config configs/byol.sc.yaml --dataset cifar10 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --wd 1e-6 --opt LARS --net_type score --save_path byol.sc.c10.r18.pth > logs/byol.sc.c10.r18.log &

# nohup python train.py --config configs/byol.sc.yaml --dataset cifar100 --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100 --wd 1e-4 --net_type energy --save_path byol.en.c100.r18.pth > logs/byol.en.c100.r18.log &

# nohup python train.py --config configs/byol.sc.yaml --dataset cifar100 --gpu 0 --model resnet18 --epochs 800 --epochs_lin 100 --wd 1e-4 --net_type score --save_path byol.sc.c100.r18.pth > logs/byol.sc.c100.r18.log &

# nohup python train.py --config configs/byol.yaml --dataset timg --lr 0.2 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --save_path byol.timg.r18.pth > logs/byol.timg.r18.log &

# nohup python train.py --config configs/byol.sc.yaml --dataset timg --lr 0.2 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --wd 1e-6 --opt LARS --net_type energy --save_path byol.en.timg.r18.pth > logs/byol.en.timg.r18.log &

# nohup python train.py --config configs/byol.sc.yaml --dataset timg --lr 0.2 --gpu 1 --model resnet18 --epochs 800 --epochs_lin 100 --wd 1e-6 --opt LARS --net_type score --save_path byol.sc.timg.r18.pth > logs/byol.sc.timg.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python train.py --config configs/byol.yaml --dataset img100 --lr 0.2 --gpu 0 --model resnet18 --epochs 400 --epochs_lin 100 --save_path byol.i100.r18.pth --bs 512 --nw 4 --pf 2 --data_path ../maessl/datasets/imagenet100/ > logs/byol.i100.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python train.py --config configs/byol.sc.yaml --dataset img100 --lr 0.2 --gpu 1 --model resnet18 --epochs 400 --epochs_lin 100 --wd 1e-6 --opt LARS --net_type energy --save_path byol.en.i100.r18.pth --bs 512 --nw 4 --pf 2 --data_path ../maessl/datasets/imagenet100/ > logs/byol.en.i100.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python train.py --config configs/byol.sc.yaml --dataset img100 --lr 0.2 --gpu 2 --model resnet18 --epochs 400 --epochs_lin 100 --wd 1e-6 --opt LARS --net_type score --save_path byol.sc.i100.r18.pth --bs 512 --nw 4 --pf 2 --data_path ../maessl/datasets/imagenet100/ > logs/byol.sc.i100.r18.log &


######################## 800 epochs updated experiments (r50) ####################### 
###############################################################################

# barlow twins experiments 

# nohup python train.py --config configs/bt.yaml --dataset cifar10 --gpu 0 --model resnet50 --epochs 800 --epochs_lin 100 --save_path bt.c10.r50.pth > logs/bt.c10.r50.log &

# nohup python train.py --config configs/bt.yaml --dataset cifar100 --gpu 1 --model resnet50 --epochs 800 --epochs_lin 100  --save_path bt.c100.r50.pth > logs/bt.c100.r50.log &

# nohup python train.py --config configs/bt.sc.yaml --dataset cifar10 --gpu 1 --model resnet50 --epochs 800 --epochs_lin 100 --net_type energy --save_path bt.en.c10.r50.pth > logs/bt.en.c10.r50.log &

# nohup python train.py --config configs/bt.sc.yaml --dataset cifar10 --gpu 2 --model resnet50 --epochs 800 --epochs_lin 100 --net_type score --save_path bt.sc.c10.r50.pth > logs/bt.sc.c10.r50.log &

# nohup python train.py --config configs/bt.sc.yaml --dataset cifar100 --gpu 6 --model resnet50 --epochs 800 --epochs_lin 100 --net_type energy --save_path bt.en.c100.r50.pth > logs/bt.en.c100.r50.log &

# nohup python train.py --config configs/bt.sc.yaml --dataset cifar100 --gpu 0 --model resnet50 --epochs 800 --epochs_lin 100 --net_type score --save_path bt.sc.c100.r50.pth > logs/bt.sc.c100.r50.log &


# vicreg experiments 

# nohup python train.py --config configs/vicreg.yaml --dataset cifar10 --gpu 2 --model resnet50 --epochs 800 --epochs_lin 100 --opt LARS --save_path vicreg.c10.r50.pth > logs/vicreg.c10.r50.log &

# nohup python train.py --config configs/vicreg.yaml --dataset cifar100 --gpu 3 --model resnet50 --epochs 800 --epochs_lin 100 --opt LARS --save_path vicreg.c100.r50.pth > logs/vicreg.c100.r50.log &

# nohup python train.py --config configs/vicreg.sc.yaml --dataset cifar10 --gpu 1 --model resnet50 --epochs 800 --epochs_lin 100 --opt LARS --net_type energy --save_path vicreg.en.c10.r50.pth > logs/vicreg.en.c10.r50.log &

# nohup python train.py --config configs/vicreg.sc.yaml --dataset cifar10 --gpu 1 --model resnet50 --epochs 800 --epochs_lin 100 --opt LARS --net_type score --save_path vicreg.sc.c10.r50.pth > logs/vicreg.sc.c10.r50.log &

# nohup python train.py --config configs/vicreg.sc.yaml --dataset cifar100 --gpu 1 --model resnet50 --epochs 800 --epochs_lin 100 --opt LARS --net_type energy --save_path vicreg.en.c100.r50.pth > logs/vicreg.en.c100.r50.log &

# nohup python train.py --config configs/vicreg.sc.yaml --dataset cifar100 --gpu 1 --model resnet50 --epochs 800 --epochs_lin 100 --opt LARS --net_type score --save_path vicreg.sc.c100.r50.pth > logs/vicreg.sc.c100.r50.log &

# simsiam experiments  

# nohup python train.py --config configs/simsiam.yaml --dataset cifar10 --gpu 4 --model resnet50 --epochs 800 --epochs_lin 100 --save_path simsiam.c10.r50.pth > logs/simsiam.c10.r50.log &

# nohup python train.py --config configs/simsiam.yaml --dataset cifar100 --gpu 5 --model resnet50 --lr 0.08 --epochs 800 --epochs_lin 100  --save_path simsiam.c100.r50.pth > logs/simsiam.c100.r50.log &

# nohup python train.py --config configs/simsiam.sc.yaml --dataset cifar10 --gpu 1 --model resnet50 --epochs 800 --epochs_lin 100 --net_type energy --save_path simsiam.en.c10.r50.pth > logs/simsiam.en.c10.r50.log &

# nohup python train.py --config configs/simsiam.sc.yaml --dataset cifar10 --gpu 1 --model resnet50 --epochs 800 --epochs_lin 100 --net_type score --save_path simsiam.sc.c10.r50.pth > logs/simsiam.sc.c10.r50.log &

# nohup python train.py --config configs/simsiam.sc.yaml --dataset cifar100 --gpu 1 --model resnet50 --epochs 800 --epochs_lin 100 --lr 0.08 --net_type energy --save_path simsiam.en.c100.r50.pth > logs/simsiam.en.c100.r50.log &

# nohup python train.py --config configs/simsiam.sc.yaml --dataset cifar100 --gpu 1 --model resnet50 --epochs 800 --epochs_lin 100 --lr 0.08 --net_type score --save_path simsiam.sc.c100.r50.pth > logs/simsiam.sc.c100.r50.log &


# simclr experiments 

# nohup python train.py --config configs/simclr.yaml --dataset cifar10 --gpu 6 --model resnet50 --epochs 800 --epochs_lin 100 --save_path simclr.c10.r50.pth > logs/simclr.c10.r50.log &

# nohup python train.py --config configs/simclr.yaml --dataset cifar100 --gpu 7 --model resnet50 --epochs 800 --epochs_lin 100 --save_path simclr.c100.r50.pth > logs/simclr.c100.r50.log &

# nohup python train.py --config configs/scalre.yaml --dataset cifar10 --gpu 0 --model resnet50 --epochs 800 --epochs_lin 100 --net_type energy --save_path scalre.en.c10.r50.pth > logs/scalre.en.c10.r50.log &

# nohup python train.py --config configs/scalre.yaml --dataset cifar10 --gpu 0 --model resnet50 --epochs 800 --epochs_lin 100 --net_type score --save_path scalre.sc.c10.r50.pth > logs/scalre.sc.c10.r50.log &

# nohup python train.py --config configs/scalre.yaml --dataset cifar100 --gpu 0 --model resnet50 --epochs 800 --epochs_lin 100 --net_type energy --save_path scalre.en.c100.r50.pth > logs/scalre.en.c100.r50.log &

# nohup python train.py --config configs/scalre.yaml --dataset cifar100 --gpu 0 --model resnet50 --epochs 800 --epochs_lin 100 --net_type score --save_path scalre.sc.c100.r50.pth > logs/scalre.sc.c100.r50.log &


# byol experiments 

# nohup python train.py --config configs/byol.yaml --dataset cifar10 --gpu 1 --model resnet50 --epochs 800 --epochs_lin 100 --save_path byol.c10.r50.pth > logs/byol.c10.r50.log &

# nohup python train.py --config configs/byol.yaml --dataset cifar100 --gpu 1 --model resnet50 --wd 1e-4 --epochs 800 --epochs_lin 100 --save_path byol.c100.r50.pth > logs/byol.c100.r50.log &


############################################### Test commands ######################################################
####################################################################################################################

# DIR="saved_models"

# # Enable nullglob so the loop simply skips if no .pth files are found
# shopt -s nullglob

# for filepath in "$DIR"/*.pth; do
  
#   # Extract just the filename (e.g., "byol.c10.r18.pth")
#   filename=$(basename "$filepath")
  
#   # Use awk to split by '.' and print the 3rd last field (NF is Number of Fields)
#   ds_code=$(echo "$filename" | awk -F'.' '{print $(NF-2)}')
  
#   # Map the extracted code to the full dataset name
#   case "$ds_code" in
#     c10)  
#       dataset="cifar10" 
#       ;;
#     c100) 
#       dataset="cifar100" 
#       ;;
#     *)    
#       dataset="unknown_dataset ($ds_code)" 
#       ;;
#   esac
  
#   echo "Found model: $filepath"
#   echo "Dataset: $dataset"
#   python test.py --dataset "$dataset" --model resnet18 --saved_path "$filepath" --cmet --gpu 0

# done

# # Turn off nullglob
# shopt -u nullglob

# # 

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/bt.en.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe > transfer_logs/bt.en.timg.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/bt.sc.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe > transfer_logs/bt.sc.timg.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/bt.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe > transfer_logs/bt.timg.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/byol.en.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe > transfer_logs/byol.en.timg.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/byol.sc.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe > transfer_logs/byol.sc.timg.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/byol.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe > transfer_logs/byol.timg.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/simsiam.en.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe > transfer_logs/simsiam.en.timg.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/simsiam.sc.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe > transfer_logs/simsiam.sc.timg.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/simsiam.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe > transfer_logs/simsiam.timg.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/scalre.en.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe > transfer_logs/scalre.en.timg.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/scalre.sc.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe > transfer_logs/scalre.sc.timg.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/simclr.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe > transfer_logs/simclr.timg.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/vicreg.en.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe > transfer_logs/vicreg.en.timg.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/vicreg.sc.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe > transfer_logs/vicreg.sc.timg.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/vicreg.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe > transfer_logs/vicreg.timg.c10.r18.log &

# nohup python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/bt.en.timg.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/bt.en.timg.c100.r18.log &

# nohup python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/bt.sc.timg.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/bt.sc.timg.c100.r18.log &

# nohup python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/bt.timg.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/bt.timg.c100.r18.log &

# nohup python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/byol.en.timg.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/byol.en.timg.c100.r18.log &

# nohup python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/byol.sc.timg.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/byol.sc.timg.c100.r18.log &

# nohup python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/byol.timg.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/byol.timg.c100.r18.log &

# nohup python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/simsiam.en.timg.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/simsiam.en.timg.c100.r18.log &

# nohup python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/simsiam.sc.timg.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/simsiam.sc.timg.c100.r18.log &

# nohup python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/simsiam.timg.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/simsiam.timg.c100.r18.log &

# nohup python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/scalre.en.timg.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/scalre.en.timg.c100.r18.log &

# nohup python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/scalre.sc.timg.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/scalre.sc.timg.c100.r18.log &

# nohup python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/simclr.timg.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/simclr.timg.c100.r18.log &

# nohup python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/vicreg.en.timg.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/vicreg.en.timg.c100.r18.log &

# nohup python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/vicreg.sc.timg.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/vicreg.sc.timg.c100.r18.log &

# nohup python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/vicreg.timg.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/vicreg.timg.c100.r18.log &


# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/bt.en.c100.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/bt.en.c100.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/bt.sc.c100.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/bt.sc.c100.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/bt.c100.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/bt.c100.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/byol.en.c100.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/byol.en.c100.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/byol.sc.c100.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/byol.sc.c100.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/byol.c100.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/byol.c100.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/simsiam.en.c100.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/simsiam.en.c100.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/simsiam.sc.c100.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/simsiam.sc.c100.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/simsiam.c100.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/simsiam.c100.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/scalre.en.c100.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/scalre.en.c100.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/scalre.sc.c100.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/scalre.sc.c100.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/simclr.c100.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/simclr.c100.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/vicreg.en.c100.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/vicreg.en.c100.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/vicreg.sc.c100.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/vicreg.sc.c100.c10.r18.log &

# nohup python test.py --dataset cifar10 --model resnet18 --saved_path saved_models/vicreg.c100.r18.pth --gpu 1 --knn --lreg --cmet --linprobe > transfer_logs/vicreg.c100.c10.r18.log &


########################## Heavy hyperparameter tuning for linear probing #######################

# OPENBLAS_NUM_THREADS=1 nohup python test.py --dataset timg --model resnet18 --saved_path saved_models/bt.en.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe --nw 4 --lrs 1.0 2.0 5.0 10.0 >> logs/bt.en.timg.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python test.py --dataset timg --model resnet18 --saved_path saved_models/vicreg.en.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe --nw 4 --lrs 1.0 2.0 5.0 10.0 >> logs/vicreg.en.timg.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python test.py --dataset timg --model resnet18 --saved_path saved_models/simsiam.en.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe --nw 4 --lrs 1.0 2.0 5.0 10.0 >> logs/simsiam.en.timg.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python test.py --dataset timg --model resnet18 --saved_path saved_models/byol.en.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe --nw 4 --lrs 1.0 2.0 5.0 10.0 >> logs/byol.en.timg.r18.log &

# OPENBLAS_NUM_THREADS=1 nohup python test.py --dataset timg --model resnet18 --saved_path saved_models/scalre.en.timg.r18.pth --gpu 0 --knn --lreg --cmet --linprobe --nw 4 --lrs 1.0 2.0 5.0 10.0 >> logs/scalre.en.timg.r18.log &

# python dim_collapse.py --dataset img100 --gpu 0 --model resnet18 --nw 4 --pf 2 --save_plot dc.img100.bt.pdf --saved_path saved_models/bt.i100.r18.pth saved_models/bt.en.i100.r18.pth saved_models/bt.sc.i100.r18.pth --data_path ../maessl/datasets/imagenet100/

# python dim_collapse.py --dataset img100 --gpu 0 --model resnet18 --nw 4 --pf 2 --save_plot dc.img100.byol.pdf --saved_path saved_models/byol.i100.r18.pth saved_models/byol.en.i100.r18.pth saved_models/byol.sc.i100.r18.pth --data_path ../maessl/datasets/imagenet100/

# python dim_collapse.py --dataset img100 --gpu 0 --model resnet18 --nw 4 --pf 2 --save_plot dc.img100.simsiam.pdf --saved_path saved_models/simsiam.i100.r18.pth saved_models/simsiam.en.i100.r18.pth saved_models/simsiam.sc.i100.r18.pth --data_path ../maessl/datasets/imagenet100/

# python dim_collapse.py --dataset img100 --gpu 0 --model resnet18 --nw 4 --pf 2 --save_plot dc.img100.vicreg.pdf --saved_path saved_models/vicreg.i100.r18.pth saved_models/vicreg.en.i100.r18.pth saved_models/vicreg.sc.i100.r18.pth --data_path ../maessl/datasets/imagenet100/

##############

# python dim_collapse.py --dataset timg --gpu 0 --model resnet18 --nw 4 --pf 2 --save_plot dc.timg.simclr.pdf --saved_path saved_models/simclr.timg.r18.pth saved_models/scalre.en.timg.r18.pth saved_models/scalre.sc.timg.r18.pth

# python dim_collapse.py --dataset timg --gpu 0 --model resnet18 --nw 4 --pf 2 --save_plot dc.timg.bt.pdf --saved_path saved_models/bt.timg.r18.pth saved_models/bt.en.timg.r18.pth saved_models/bt.sc.timg.r18.pth

# python dim_collapse.py --dataset timg --gpu 0 --model resnet18 --nw 4 --pf 2 --save_plot dc.timg.byol.pdf --saved_path saved_models/byol.timg.r18.pth saved_models/byol.en.timg.r18.pth saved_models/byol.sc.timg.r18.pth

# python dim_collapse.py --dataset timg --gpu 0 --model resnet18 --nw 4 --pf 2 --save_plot dc.timg.simsiam.pdf --saved_path saved_models/simsiam.timg.r18.pth saved_models/simsiam.en.timg.r18.pth saved_models/simsiam.sc.timg.r18.pth

# python dim_collapse.py --dataset timg --gpu 0 --model resnet18 --nw 4 --pf 2 --save_plot dc.timg.vicreg.pdf --saved_path saved_models/vicreg.timg.r18.pth saved_models/vicreg.en.timg.r18.pth saved_models/vicreg.sc.timg.r18.pth

# KNN evaluations 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset img100 --model resnet18 --saved_path saved_models/byol.en.i100.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 --data_path ../maessl/datasets/imagenet100/ >> logs/byol.en.i100.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset img100 --model resnet18 --saved_path saved_models/byol.sc.i100.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 --data_path ../maessl/datasets/imagenet100/ >> logs/byol.sc.i100.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset img100 --model resnet18 --saved_path saved_models/scalre.en.i100.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 --data_path ../maessl/datasets/imagenet100/ >> logs/scalre.en.i100.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset img100 --model resnet18 --saved_path saved_models/scalre.sc.i100.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 --data_path ../maessl/datasets/imagenet100/ >> logs/scalre.sc.i100.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset img100 --model resnet18 --saved_path saved_models/simsiam.en.i100.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 --data_path ../maessl/datasets/imagenet100/ >> logs/simsiam.en.i100.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset img100 --model resnet18 --saved_path saved_models/simsiam.sc.i100.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 --data_path ../maessl/datasets/imagenet100/ >> logs/simsiam.sc.i100.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset img100 --model resnet18 --saved_path saved_models/bt.en.i100.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 --data_path ../maessl/datasets/imagenet100/ >> logs/bt.en.i100.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset img100 --model resnet18 --saved_path saved_models/bt.sc.i100.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 --data_path ../maessl/datasets/imagenet100/ >> logs/bt.sc.i100.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset img100 --model resnet18 --saved_path saved_models/vicreg.en.i100.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 --data_path ../maessl/datasets/imagenet100/ >> logs/vicreg.en.i100.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset img100 --model resnet18 --saved_path saved_models/vicreg.sc.i100.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 --data_path ../maessl/datasets/imagenet100/ >> logs/vicreg.sc.i100.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset timg --model resnet18 --saved_path saved_models/byol.en.timg.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 >> logs/byol.en.timg.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset timg --model resnet18 --saved_path saved_models/byol.sc.timg.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 >> logs/byol.sc.timg.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset timg --model resnet18 --saved_path saved_models/scalre.en.timg.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 >> logs/scalre.en.timg.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset timg --model resnet18 --saved_path saved_models/scalre.sc.timg.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 >> logs/scalre.sc.timg.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset timg --model resnet18 --saved_path saved_models/simsiam.en.timg.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 >> logs/simsiam.en.timg.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset timg --model resnet18 --saved_path saved_models/simsiam.sc.timg.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 >> logs/simsiam.sc.timg.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset timg --model resnet18 --saved_path saved_models/bt.en.timg.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 >> logs/bt.en.timg.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset timg --model resnet18 --saved_path saved_models/bt.sc.timg.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 >> logs/bt.sc.timg.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset timg --model resnet18 --saved_path saved_models/vicreg.en.timg.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 >> logs/vicreg.en.timg.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset timg --model resnet18 --saved_path saved_models/vicreg.sc.timg.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 >> logs/vicreg.sc.timg.r18.log 


# OPENBLAS_NUM_THREADS=1 python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/scalre.en.c100.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 >> logs/scalre.en.c100.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/scalre.sc.c100.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 >> logs/scalre.sc.c100.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/simsiam.en.c100.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 >> logs/simsiam.en.c100.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/simsiam.sc.c100.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 >> logs/simsiam.sc.c100.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/bt.en.c100.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 >> logs/bt.en.c100.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/bt.sc.c100.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 >> logs/bt.sc.c100.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/vicreg.en.c100.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 >> logs/vicreg.en.c100.r18.log 

# OPENBLAS_NUM_THREADS=1 python test.py --dataset cifar100 --model resnet18 --saved_path saved_models/vicreg.sc.c100.r18.pth --gpu 1 --nw 4 --pf 1 --knn --k 5 10 20 50 100 200 >> logs/vicreg.sc.c100.r18.log 

nohup python train.py --config configs/byol.yaml --dataset cifar100 \
    --save_path byol.c100.r18.e200.gs.wd0.999.pth --model resnet18 --epochs 200 \
    --bs 64 128 256 --lr 0.1 0.4 0.6 0.8 --wd 1e-4 1e-5 \
    --gpu 0 --nw 6 > logs/byol.c100.r18.e200.gs.wd0.999.log 2>&1 &

# nohup python train.py --config configs/simsiam.yaml --dataset cifar100 \
#     --save_path simsiam.c100.r18.e200.gs.pth --model resnet18 --epochs 200 \
#     --bs 64 128 256 --lr 0.1 0.4 0.6 0.8 --wd 1e-4 1e-5 \
#     --gpu 1 --nw 6 >> logs/simsiam.c100.r18.e200.gs.log 2>&1 &