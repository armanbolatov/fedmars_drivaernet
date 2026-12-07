HYDRA_FULL_ERROR=1 nohup python3 scripts/jet_benchmark.py \
    --methods fedolion \
    --splits single_class \
    --local-epochs 2 \
    --seeds 42 \
    --fedolion-muon-lrs 0.0005 0.001 0.002 \
    --fedolion-scalar-lrs 0.000001 0.000003 0.00001 \
    --fedolion-betas 0.9 0.95 0.99 \
    --fedolion-muon-wds 0.05 0.1 \
    --setting proxy \
    --model omniarch \
    --run-folder fedolion_search \
    --gpu 1 --slots 1 \
    > jet_fedolion_tune_1.txt 2>&1 &
