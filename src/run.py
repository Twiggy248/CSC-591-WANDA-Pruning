import argparse
from tarfile import SUPPORTED_TYPES
import torch
from tqdm import tqdm
import numpy as np
import random
import os
import copy
import csv
from data import get_loaders
from models import load_model, load_tokenizer, load_finetuned_model, finetune_model, SUPPORTED_MODELS
from evaluate import evaluate_model_sst2
from prune import prune_magnitude, prune_wanda

# Device for Torch to use (either cpu or CUDA)
device = None
DEFAULT_DATASET = "sst2"

# Default N:M is 2:4
NM_DEFAULT = (2,4)

SPARSITY_TESTS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
NM_TESTS = [(1, 8), (1, 6), (1, 4), (1, 3), (3, 8), (2, 4), (5, 8), (2, 3), (3, 4), (7, 8)]
CONFIG_STATES = ['all', 'baseline', 'magnitude', 'wanda']

# Number of times a model prune test is run for averaged results
ITERATIONS = 10

def set_seed(seed):
    """
    Sets the seed for reproducibility
    """
    np.random.seed(seed)
    torch.random.manual_seed(seed)
    random.seed(seed)


def get_data(dataset, dataParams, fine_tune=False):

    nsamples, seqlen, tokenizer = dataParams

    calibration_data, test_data = get_loaders(dataset, nsamples=nsamples, seqlen=seqlen, tokenizer=tokenizer, fine_tune=fine_tune)

    return calibration_data, test_data


def prune(method, model, nm: tuple[int, int], variant, iterations, output_filename, dataParams):
    """
    Given a pruning method, will perform a prune across all sparsity levels and evaluate each.
    Saves the evaluation results to the csv file, {method}_{output_filename}
    """

    nsamples, _, tokenizer = dataParams

    data = []
    ft_data = []

    if nm == (0, 0):
        sparsities = SPARSITY_TESTS
    else:
        sparsities = [nm[0] / nm[1]]

    for sparsity in sparsities:

        print(f"    * {sparsity * 100}% Sparsity")

        results = []
        ft_results = []

        # Magnitude pruning won't change much, so just do a single iteration
        if method == "magnitude":
            iterations = 1

        for j in tqdm(range(iterations), desc="Iterating..."):

            # if (iterations != 1):
            #     print(f"        -> Iteration {j}/{iterations}")
            # else:
            #     print(f"        -> Pruning...")

            calib_data, test_data = get_data("sst2", dataParams, False)

            # Create a copy of the model to be pruned and evaluated
            curr_model = copy.deepcopy(model)
            curr_model.to(device)

            if 'magnitude' in method:
                prune_magnitude(model=curr_model, sparsity=sparsity, nm=nm)
        
            elif 'wanda' in method:
                prune_wanda(model=curr_model, calibration_data=calib_data, device=device, sparsity=sparsity, num_samples=nsamples, nm=nm, variant=variant)

            # Evaluate the pruned model
            eval_results = evaluate_model_sst2(curr_model, test_data, device)
            results.append(eval_results)

            # Finetune the model and evaluate
            ft_model, _ = finetune_model(curr_model, tokenizer, dataset_name=DEFAULT_DATASET, device=device)
            ft_eval_results = evaluate_model_sst2(ft_model, test_data, device)
            ft_results.append(ft_eval_results)

            # Free current model from memory
            del curr_model, ft_model

        # Consolidate results
        general_results = consolidateMetrics(results)
        header = {
            "sparsity": sparsity,
            "method": method,
            "prune_n": nm[0],
            "prune_m": nm[1]
        }
        # sparsity, method, average_accuracy, accuracy_std, average_loss, loss_std, confusion_matrix_average
        data.append(header | general_results)

        ft_general = consolidateMetrics(ft_results)
        ft_data.append(header | ft_general)

    if output_filename is not None:
        # Save data to a csv file
        with open(output_filename, "w") as file:
            writer = csv.DictWriter(file, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)

        ft_output = output_filename.replace(".csv", "_ft.csv")
        with open(ft_output, "w") as file:
            writer = csv.DictWriter(file, fieldnames=ft_data[0].keys())
            writer.writeheader()
            writer.writerows(ft_data)
    else:
        return data, ft_data


def consolidateMetrics(results):
    """
    Given an array of results, returns the consolidated/averaged results and standard deviation
    """

    if len(results) == 1:

        data = results[0]
        conf_m = data["confusion_matrix"]

        return {
            "accuracy": data["accuracy"],
            "loss": data["loss"],
            "TN": conf_m[0, 0].item(),
            "FP": conf_m[0, 1].item(),
            "FN": conf_m[1, 0].item(),
            "TP": conf_m[1, 1].item()
        }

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
        "TN_avg": avg_conf[0, 0].item(),
        "FP_avg": avg_conf[0, 1].item(),
        "FN_avg": avg_conf[1, 0].item(),
        "TP_avg": avg_conf[1, 1].item()
    }

    return evalResults


def evaluateModel(model, device, filepath, data_parameters):

    results = []

    for _ in range(ITERATIONS):

        _, testloader = get_data("sst2", data_parameters, False)

        eval_results = evaluate_model_sst2(model, testloader, device)

        results.append(eval_results)

    normalizedResults = consolidateMetrics(results)
    
    # Save the results as .csv
    with open(filepath, "w") as file:
        writer = csv.DictWriter(file, fieldnames=normalizedResults.keys())
        writer.writeheader()
        writer.writerow(normalizedResults)


if __name__ == "__main__":

    # Setup function arguments
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", default=0, type=int, help="Testing Configuration (Default: 0) | 0: all methods tested with default presets, 1: Baseline Evaluation only, 2: Magnitude pruning (no default N:M values), 3: WANDA Pruning (variant default is False)")
    parser.add_argument("--model", default="distilbert-sst2", choices=list(SUPPORTED_MODELS.keys()), type=str, help="Model to use for evaluation and pruning")
    parser.add_argument("--seed", default=591, type=int, help="Seed for reproducibility")
    parser.add_argument("--num_samples", default=128, type=int, help="The number of dataset samples to process for calibration and testing")
    parser.add_argument("--n_struct", default=2, type=int, help="Value N for N:M Pruning")
    parser.add_argument("--m_struct", default=4, type=int, help="Value M for N:M Pruning")
    parser.add_argument("--variant", default=False, action="store_true", help="Enable the WANDA Variant pruning")
    parser.add_argument("--outputFolder", default="results", type=str , help="Output File path for test results")

    args = parser.parse_args()

    dataset_name = "sst2"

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

    # Verify the output folder exists
    outPath = args.outputFolder
    if not os.path.isdir(outPath):
        os.mkdir(outPath)

    # Evaluate the baseline model
    if args.config == 1:
        model_name = args.model
        base_model_name = SUPPORTED_MODELS[args.model]

        # If model name starts with "untuned", perform fine tuning for the current dataset
        if model_name.startswith("untuned"):
            print("Tuning model")

            # Either loads a previously fine-tuned model, or performs finetuning 
            # and returns both model and tokenizer
            base_model, tokenizer = load_finetuned_model(model_name, dataset_name, device=device)

            print("Model Tuned!")
        # Load the pre-finetuned model
        else:
            # Load the model
            base_model = load_model(name=base_model_name, device=device)
        
            # Load the tokenizer
            tokenizer = load_tokenizer(name=base_model_name)
    
        # Get number of samples to use
        nsamples = args.num_samples
    
        # Get the calibration data and test data loaded

        # Seqlen can be thrown off by RoBERTa's config
        seqlen = min(base_model.config.max_position_embeddings, tokenizer.model_max_length)
        data_parameters = (nsamples, seqlen, tokenizer)

        outputFilename = f"{outPath}/baseline_eval.csv"

        evaluateModel(base_model, device, outputFilename, data_parameters)

    # Magnitude Pruning OR Wanda Pruning
    elif args.config == 2 or args.config == 3:
        model_name = args.model
        base_model_name = SUPPORTED_MODELS[args.model]

        # If model name starts with "untuned", perform fine tuning for the current dataset
        if model_name.startswith("untuned"):

            # Either loads a previously fine-tuned model, or performs finetuning 
            # and returns both model and tokenizer
            base_model, tokenizer = load_finetuned_model(model_name, dataset_name, device=device)
        # Load the pre-finetuned model
        else:
            # Load the model
            base_model = load_model(name=base_model_name, device=device)
        
            # Load the tokenizer
            tokenizer = load_tokenizer(name=base_model_name)
    
        # Get number of samples to use
        nsamples = args.num_samples
        
        # Seqlen can be thrown off by RoBERTa's config
        seqlen = min(base_model.config.max_position_embeddings, tokenizer.model_max_length)
        
        data_parameters = (nsamples, seqlen, tokenizer)

        n_m = (args.n_struct, args.m_struct)
        nm_state = (args.n_struct != 0) and (args.m_struct != 0)

        # Output Filename
        outputFilename = f"{outPath}/{configState}"

        if nm_state:
            outputFilename += "_nm"

        if args.variant:
            outputFilename += "_var"

        outputFilename += "_eval.csv"

        # Perform the pruning test and save the results
        prune(method=configState, model=base_model, nm=n_m, variant=args.variant, 
              iterations=ITERATIONS, output_filename=outputFilename, dataParams=data_parameters)
    
    # Default Config
    elif args.config == 0:

        for model_name in SUPPORTED_MODELS:

            print(f"Model in Use: {model_name}")

            model_data_out = f"{outPath}/{model_name}"
            if not os.path.isdir(model_data_out):
                os.mkdir(model_data_out)

            # If model name starts with "untuned", perform fine tuning for the current dataset
            if model_name.startswith("untuned"):

                # Either loads a previously fine-tuned model, or performs finetuning 
                # and returns both model and tokenizer
                base_model, tokenizer = load_finetuned_model(model_name, dataset_name, device=device)

            # Otherwise load as normal
            else:

                # Load Model
                base_model_name = SUPPORTED_MODELS[model_name]
                
                # Load the model
                base_model = load_model(name=base_model_name, device=device)
            
                # Load the tokenizer
                tokenizer = load_tokenizer(name=base_model_name)

            # Get number of samples to use
            nsamples = args.num_samples
        
            # Get the calibration data and test data loaded
            
            # Seqlen can be thrown off by RoBERTa's config
            seqlen = min(base_model.config.max_position_embeddings, tokenizer.model_max_length)
            
            data_parameters = (nsamples, seqlen, tokenizer)


            print("Baseline Model")

            # Evaluate Baseline Model
            baselineFile = f"{model_data_out}/baseline_eval.csv"
            evaluateModel(base_model, device, baselineFile, data_parameters)

            print("Baseline Magnitude Pruning")
            # Perform Magnitude Pruning (No N:M)
            plainMagFile = f"{model_data_out}/magnitude_eval.csv"
            prune(method="magnitude", model=base_model, nm=(0,0), variant=False, 
                iterations=ITERATIONS, output_filename=plainMagFile, dataParams=data_parameters)

            print("Basline WANDA Pruning")
            # Perform WANDA Pruning (No N:M, No Variant)
            plainWandaFile = f"{model_data_out}/wanda_eval.csv"
            prune(method="wanda", model=base_model, nm=(0,0), variant=False, 
                    iterations=ITERATIONS, output_filename=plainWandaFile, dataParams=data_parameters)

            print("Variant WANDA Pruning")
            # Perform WANDA Pruning (No N:M, Variant)
            varWandaFile = f"{model_data_out}/wanda_var_eval.csv"
            prune(method="wanda", model=base_model, nm=(0,0), variant=True, 
                    iterations=ITERATIONS, output_filename=varWandaFile, dataParams=data_parameters)


            # Initalize some values for NM testing
            nmMagFile = f"{model_data_out}/magnitude_nm_eval.csv"
            nmWandaFile = f"{model_data_out}/wanda_nm_eval.csv"
            ft_nmMagFile = f"{model_data_out}/magnitude_nm_eval_ft.csv"
            ft_nmWandaFile = f"{model_data_out}/wanda_nm_eval_ft.csv"
            mag_nm_data = []
            wanda_nm_data = []
            ft_mag_nm_data = []
            ft_wanda_nm_data = []

            print("Magnitude and WANDA N:M Pruning")

            for nm_test_val in NM_TESTS:

                # Perform Magnitude Pruning (N:M)
                mag_nm, ft_mag_nm = prune(method="magnitude", model=base_model, nm=nm_test_val, variant=False, 
                    iterations=ITERATIONS, output_filename=None, dataParams=data_parameters)

                mag_nm_data.extend(mag_nm)
                ft_mag_nm_data.extend(ft_mag_nm)

                # Perform WANDA Pruning (N:M)
                wanda_nm, ft_wanda_nm = prune(method="wanda", model=base_model, nm=nm_test_val, variant=False, 
                    iterations=ITERATIONS, output_filename=None, dataParams=data_parameters)

                wanda_nm_data.extend(wanda_nm)
                ft_wanda_nm_data.extend(ft_wanda_nm)

            # Write the NM data results to a .csv file
            with open(nmMagFile, "w") as file:
                writer = csv.DictWriter(file, fieldnames=mag_nm_data[0].keys())
                writer.writeheader()
                writer.writerows(mag_nm_data)
            with open(nmWandaFile, "w") as file:
                writer = csv.DictWriter(file, fieldnames=wanda_nm_data[0].keys())
                writer.writeheader()
                writer.writerows(wanda_nm_data)
            with open(ft_nmMagFile, "w") as file:
                writer = csv.DictWriter(file, fieldnames=ft_mag_nm_data[0].keys())
                writer.writeheader()
                writer.writerows(ft_mag_nm_data)
            with open(ft_nmWandaFile, "w") as file:
                writer = csv.DictWriter(file, fieldnames=ft_wanda_nm_data[0].keys())
                writer.writeheader()
                writer.writerows(ft_wanda_nm_data)