HYDRA_FULL_ERROR=1 nohup python3 scripts/jet_benchmark_fedavg.py \
    --methods fedavg \
    --splits single_class \
    --local-epochs 2 4 \
    --seeds 42 \
    --fedavg-lrs 0.0003 0.0005 0.0007 0.001 0.0015 \
    --fedavg-betas 0.6 0.7 0.8 \
    --fedavg-wds 0.005 0.01 \
    --setting proxy \
    --model omniarch \
    --run-folder fedavg_search \
    --gpu 2 --slots 1 \
    > jet_fedavg_tune_1.txt 2>&1 &
