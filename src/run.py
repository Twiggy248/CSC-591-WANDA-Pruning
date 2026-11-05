import argparse
import torch
import numpy as np
import random
import os
from data import get_loaders
from models import load_model, load_tokenizer, MODEL_DIR

# Device for Torch to use (either cpu or CUDA)
device = None

# Default N:M is 2:4
n_default = 2
m_default = 4

SPARSITY_TESTS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.925, 0.95, 0.975]
CONFIG_STATES = ['all', 'baseline', 'magnitude', 'wanda']

# Set seed for reproducibility
def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)
    random.seed(seed)

if __name__ == "__main__":

    # Parse the arguments
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", default=0, type=int, help="Testing Configuration (Default: 0) | 0: all methods tested with default presets, 1: Baseline Evaluation only, 2: Magnitude pruning (no default N:M values), 3: WANDA Pruning (variant default is False)")
    parser.add_argument("--seed", default=591, type=int, help="Seed for reproducibility")
    parser.add_argument("--num_samples", default=128, type=int, help="The number of dataset samples to process for calibration and testing")
    parser.add_argument("--n_struct", default=0, type=int, help="Value N for N:M Pruning")
    parser.add_argument("--m_struct", default=0, type=int, help="Value M for N:M Pruning")

    args = parser.parse_args()

    # Get the current device info
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Get the current Configuration
    #   -> 0: Default, All pruning methods tested (Baseline, Magnitude, N:M Magnitude, WANDA, WANDA Variant) with preset N:M
    #   -> 1: Baseline Evaluation only
    #   -> 2: Magnitude or N:M Magnitude only (based on provided N/M values)
    #   -> 3: WANDA with Variant boolean determining which style of WANDA
    configState = CONFIG_STATES[args.config]
    print(f"Testing Configuration: {configState}")

    # Set the seed
    set_seed(args.seed)

    # Parse the arguments
    nsamples = args.num_samples

    if not os.path.isdir(MODEL_DIR):
            os.mkdir(MODEL_DIR)

    # Load the model
    model = load_model(device=device)

    # Load the tokenizer
    tokenizer = load_tokenizer()

    # Get the calibration data and test data loaded
    seqlen = model.config.max_position_embeddings
    calibration_data, test_data = get_loaders("sst2", nsamples=nsamples, seqlen=seqlen, tokenizer=tokenizer)
    

    # TODO: Given config => Perform tests
    # Example, Default flow {
    #   1. Evaluate the baseline method
    #   2. Save evaluation data and confusion matrix
    #   3. For each pruning method x {
    #       4. For each sparsity level n {
    #           Prune baseline method using method x by n
    #           Evaluate model performance
    #           Save evaluation data and confusion matrix
    #       }
    #       Compare sparsity level results and save the associated graph
    #   }
    #   Compare pruning methods by sparsity level and performance and save the associated graph (with a Horizontal line for the baseline results)
    # }
