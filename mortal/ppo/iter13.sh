#!/bin/bash
# Settings of the released v5 iter13: 13 iterations from big-batch iter6 widened
# with 4 zero-initialised input rows. SP_INIT defaults to the released model.
cd "$(dirname "$0")/.."
export SP_ITERS=${SP_ITERS:-16}
export SP_SELF_GAMES=12000
export SP_V2_GAMES=12000
export SP_TEMP=3.0
export SP_LR=1e-5
export SP_EPOCHS=2
export SP_BS=2048
export SP_ENT=0.005
export SP_SEED_START=9600000
export SP_KEY=0xA5A5
export SP_DEV_SEEDS=1000
export SP_DEV_START=210000
export SP_DEV_KEY=0xD00D
export SP_GEN_WORKERS_SELF=4
export SP_GEN_WORKERS_V2=8
export SP_EVAL_WORKERS=4
export SP_VALUE_EPOCHS=3
export SP_VALUE_LR=1e-3
export SP_GAE_LAMBDA=0.95
export SP_VF_COEF=0.1
export SP_CHUNK=1024
exec python -m ppo.train
