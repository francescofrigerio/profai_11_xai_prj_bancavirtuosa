#!/bin/bash

set -e

# Dir di lavoro
cd tests || exit

# python -m pytest -v -s -k "test_load_checkpoint_field" 2>&1 | tee run_test_1.log

# PYTHONPATH="." python -m pytest -k "test_load_checkpoint_weights_only" | tee run_test_2.log
# PYTHONPATH="../src:.." python -m pytest -k "test_load_checkpoint_weights_only" | tee run_test_2.log

# python -m pytest -k "test_model_evaluation" | tee run_test_3.log

# python -m pytest -k "test_val_single_image_alignment_lr_and_cnn" | tee run_test_4.log
PYTHONPATH="../src:.." python -m pytest -k "test_val_single_image_alignment_lr_and_cnn" | tee run_test_4.log
