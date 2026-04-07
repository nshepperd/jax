#!/bin/bash
source .venv/bin/activate
# export LD_LIBRARY_PATH="/usr/local/cuda/compat"
# export XLA_PYTHON_CLIENT_ALLOCATOR="cuda_async"
# export XLA_PYTHON_CLIENT_MEM_FRACTION="0.15"
# export TF_CPP_VMODULE="buffer_comparator=1,gemm_fusion_autotuner=1"
# export TF_CPP_MIN_LOG_LEVEL=0
# export XLA_FLAGS="--xla_dump_to=/tmp/xla_dump --xla_dump_emitters=triton-fusion"
# rm -rf /tmp/xla_dump
# compute-sanitizer --tool initcheck python ./xla_test_padded.py

PYTHONUNBUFFERED=1 python xla_test.py 2>&1 | tee autotune_test_output.txt