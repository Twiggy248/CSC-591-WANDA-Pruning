import argparse
import torch
import numpy as np
import random
import os
import copy
import csv
from pathlib import Path
from data import get_loaders
from models import load_model, load_tokenizer, MODEL_DIR
from evaluate import evaluate_model_sst2
from prune import prune_magnitude, prune_wanda

# Device for Torch to use (either cpu or CUDA)
device = None

# Default N:M is 2:4
n_default = 2
m_default = 4

SPARSITY_TESTS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.925, 0.95, 0.975]
CONFIG_STATES = ['all', 'baseline', 'magnitude', 'wanda']

# Number of times a model prune test is run for averaged results
ITERATIONS = 10

# Set seed for reproducibility
def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)
    random.seed(seed)

def prune(method, model, loaders: tuple, num_samples, nm: tuple[int, int], variant, iterations, output_filename):
    """
    Given a pruning method, will perform a prune across all sparsity levels and evaluate each.
    Saves the evaluation results to the csv file, {method}_{output_filename}
    """

    calibration_data, test_data = loaders

    data = []

    for i, sparsity in enumerate(SPARSITY_TESTS):

        results = []

        for j in range(iterations):

            # Create a copy of the model to be pruned and evaluated
            curr_model = copy.deepcopy(model)
            curr_model.to(device)

            if 'magnitude' in method:
                prune_magnitude(model=model, sparsity=sparsity, nm=nm)
        
            elif 'wanda' in method:
                prune_wanda(model, calibration_data, device, sparsity, num_samples, nm, variant)

            # Evaluate the pruned model
            eval_results = evaluate_model_sst2(curr_model, test_data, device)
            results[i] = eval_results

            # Free current model from memory
            del curr_model

        # Consolidate results
        general_results = evaluation(results)
        header = {
            "sparsity": sparsity,
            "method": method,
        }
        # sparsity, method, average_accuracy, accuracy_std, average_loss, loss_std, confusion_matrix_average
        data[i] = header | general_results

    # Save data to a csv file
    filename = f"{method}_{output_filename}"
    with open(filename, "w") as file:
        writer = csv.DictWriter(file, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


        
def evaluation(results):

    # Calculate accuracy average & std
    all_acc = [result["accuracy"] for result in results]
    all_acc_tensor = torch.tensor(all_acc)
    avg_acc = all_acc_tensor.mean().item()
    acc_std = all_acc_tensor.std().item()

    # Calculate loss average & std
    all_loss = [result["loss"] for result in results]
    all_loss_tensor = torch.tensor(all_loss)
    avg_loss = all_loss_tensor.mean().item()
    loss_std = all_loss_tensor.std().item()

    # Calculate averaged confusion matrix
    all_conf = [result["confusion_matrix"] for result in results]
    avg_conf = torch.stack(all_conf).mean(dim=0)


    # Return the data to be saved
    evalResults = {
         "average_accuracy": avg_acc,
         "accuracy_std": acc_std,
         "average_loss": avg_loss,
         "loss_std": loss_std,
         "confusion_matrix_average": avg_conf
    }

    return evalResults


if __name__ == "__main__":

    # TODO: Reevaluate output file name

    # Setup function arguments
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", default=0, type=int, help="Testing Configuration (Default: 0) | 0: all methods tested with default presets, 1: Baseline Evaluation only, 2: Magnitude pruning (no default N:M values), 3: WANDA Pruning (variant default is False)")
    parser.add_argument("--seed", default=591, type=int, help="Seed for reproducibility")
    parser.add_argument("--num_samples", default=128, type=int, help="The number of dataset samples to process for calibration and testing")
    parser.add_argument("--n_struct", default=0, type=int, help="Value N for N:M Pruning")
    parser.add_argument("--m_struct", default=0, type=int, help="Value M for N:M Pruning")
    parser.add_argument("--numTests", default=1, type=int, help="The number of times each method and evaluation is run.")
    parser.add_argument("--variant", default=False, action="store_true", help="Enable the WANDA Variant pruning")
    parser.add_argument("--output", default="output.csv", type=Path, help="Output File path for test results")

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

    # Check if the Model cache directory needs to be created
    if not os.path.isdir(MODEL_DIR):
            os.mkdir(MODEL_DIR)

    # Load the model
    base_model = load_model(device=device)

    # Load the tokenizer
    tokenizer = load_tokenizer()

    # Get the calibration data and test data loaded
    seqlen = base_model.config.max_position_embeddings
    calibration_data, test_data = get_loaders("sst2", nsamples=nsamples, seqlen=seqlen, tokenizer=tokenizer)

    # Evaluate the baseline model
    if args.config == 1:
        eval_results = evaluate_model_sst2(base_model, test_data, device)

        # TODO: Save the results

    # Magnitude Pruning OR Wanda Pruning
    elif args.config == 2 or args.config == 3:

        n_m = (args.n_struct, args.m_struct)

        pruned_model = copy.deepcopy(base_model)
        pruned_model.to(device)

        # TODO: Update output file name

        # Perform the pruning test and save the results
        prune(method=configState, model=pruned_model, loaders=(calibration_data, test_data), num_samples=nsamples, nm=n_m, variant=args.variant, iterations=ITERATIONS, output_filename=args.output)
    
    # Default Config
    elif args.config == 0:

        # TODO: Fill in

        # Evaluate Baseline Model

        # Perform Magnitude Pruning (No N:M)

        # Perform Magnitude Pruning (N:M)

        # Perform WANDA Pruning (N:M)

        # Perform WANDA Pruning (No N:M, No Variant)

        # Perform WANDA Pruning (No N:M, Variant)

        pass
    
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
