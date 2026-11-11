import os
import matplotlib
import matplotlib.axes
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

import run

RESULTS_FOLDER = "./results"
GRAPHS_FOLDER = "./graphs"
MODELS_GRAPHS_FOLDER = "./graphs/models"
METHODS_GRAPHS_FOLDER = "./graphs/methods"
MATRIX_FOLDER = "./graphs/matrices"

PRUNE_METHOD_TITLES = {
    "magnitude": "Magnitude (Base)",
    "magnitude_nm": "Magnitude (N:M)",
    "wanda": "WANDA (Base)",
    "wanda_nm": "WANDA (N:M)",
    "wanda_var": "WANDA (Variant)"
}

def readData(models, data_files) -> dict:
    """
    Load the data from each csv file
    """

    results = {}

    for model in models:
        model_path = os.path.join(RESULTS_FOLDER, model)

        results[model] = {}

        for file in data_files:
            filepath_full = os.path.join(model_path, file)
            method = Path(file).stem.rsplit("_", 1)[0]

            data = pd.read_csv(filepath_full)

            results[model][method] = data

    return results

def singleAccuracyPlot(ax: matplotlib.axes.Axes, data, label, color=None):
    """
    Plot accuracy against sparsity for a single instance
    """

    data = data.sort_values("sparsity")

    x = data["sparsity"]

    accLabel = "average_accuracy" if "average_accuracy" in data.columns else "accuracy"
    y = data[accLabel]

    ax.plot(x, y, marker="o", label=label, color=color)

def singleConfPlot(ax: matplotlib.axes.Axes, data, label):
    """
    Plot TN/FN/FP/TP against sparsity for a single instance
    """

    data = data.sort_values("sparsity")
    colors = plt.get_cmap("tab10").colors

    x = data["sparsity"]
    y_1 = data[next(col for col in data.columns if col.startswith("TN"))]
    y_2 = data[next(col for col in data.columns if col.startswith("TP"))]
    y_3 = data[next(col for col in data.columns if col.startswith("FP"))]
    y_4 = data[next(col for col in data.columns if col.startswith("FN"))]

    ax.plot(x, y_1, marker="o", label=f"{label} TN", color=colors[1])
    ax.plot(x, y_2, marker="o", label=f"{label} TP", color=colors[2])
    ax.plot(x, y_3, marker="o", label=f"{label} FP", color=colors[3])
    ax.plot(x, y_4, marker="o", label=f"{label} FN", color=colors[4])

def singleModelAccGraphs(data):

    for model, model_data in data.items():

        # Output folder prep
        output_path = os.path.join(MODELS_GRAPHS_FOLDER, model)
        
        if not os.path.isdir(output_path):
                os.mkdir(output_path)

        # The baseline will be a horizontal line on each graph
        accLabel = "average_accuracy" if "average_accuracy" in model_data["baseline"].columns else "accuracy"
        baseline = model_data["baseline"][accLabel].iloc[0]

        # The comparison graphs to produce
        comparisons = {
                "magnitude_comparison": ["magnitude", "magnitude_nm"],
                "wanda_comparison": ["wanda", "wanda_nm", "wanda_var"],
                "regular_comparison": ["magnitude", "wanda"],
                "nm_comparison": ["magnitude_nm", "wanda_nm"]}

        for graph_name, methods in comparisons.items():
            
            fig, ax = plt.subplots(figsize=(10, 6))

            # Add baseline accuracy as the horizontal line
            ax.axhline(y=baseline, color="black", linestyle="--", label="Baseline")

            # Plot data from specificed pruning methods
            for method in methods:
                singleAccuracyPlot(ax, model_data[method], PRUNE_METHOD_TITLES[method])

            ax.set_title(f"{model}: {graph_name.replace('_', ' ').title()}")
            ax.set_xlabel("Sparsity")
            ax.set_ylabel("Accuracy")
            ax.set_xlim(0, 1)
            ax.grid(True, alpha=0.3)
            ax.legend()

            fig.tight_layout()

            fig.savefig(os.path.join(output_path, f"{graph_name}.png"), dpi=300)

            plt.close(fig)

def singleModelConfGraph(data):

    for model, model_data in data.items():

        # Output folder prep
        output_path = os.path.join(MODELS_GRAPHS_FOLDER, model)
        
        if not os.path.isdir(output_path):
                os.mkdir(output_path)

        # The comparison graphs to produce
        comparisons = {
                "magnitude_comparison": ["magnitude", "magnitude_nm"],
                "wanda_comparison": ["wanda", "wanda_nm", "wanda_var"],
                "regular_comparison": ["magnitude", "wanda"],
                "nm_comparison": ["magnitude_nm", "wanda_nm"]}

        for graph_name, methods in comparisons.items():
            
            fig, ax = plt.subplots(figsize=(10, 6))

            # Plot data from specificed pruning methods
            for method in methods:
                singleConfPlot(ax, model_data[method], PRUNE_METHOD_TITLES[method])

            ax.set_title(f"{model}: {graph_name.replace('_', ' ').title()}")
            ax.set_xlabel("Sparsity")
            ax.set_ylabel("Confusion Matrix Value")
            ax.set_xlim(0, 1)
            ax.set_xlim(0, 1)
            ax.grid(True, alpha=0.3)
            ax.legend()

            fig.tight_layout()

            fig.savefig(os.path.join(output_path, f"{graph_name}_conf.png"), dpi=300)

            plt.close(fig)

def singleMethodAccGraphs(data):
    """
    Generate a graph for each pruning method comparing all models and their respective baselines.
    """

    colors = plt.get_cmap("tab10").colors

    for method_name, method_title in PRUNE_METHOD_TITLES.items():

        fig, ax = plt.subplots(figsize=(12, 7))

        for i, (model, model_data) in enumerate(data.items()):

            color = colors[i % len(colors)]

            # Model baseline
            # accLabel = "average_accuracy" if "average_accuracy" in model_data["baseline"].columns else "accuracy"
            # baseline = model_data["baseline"][accLabel].iloc[0]
            # ax.axhline(y=baseline, color=color, linestyle="--", alpha=0.6, label=f"{model} Baseline")

            # Plot the model's performance across sparsity levels using the specified method
            singleAccuracyPlot(ax, model_data[method_name], model, color=color)

        ax.set_title(f"{method_title} Performance")
        ax.set_xlabel("Sparsity")
        ax.set_ylabel("Accuracy")
        ax.set_xlim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend()

        fig.tight_layout()

        fig.savefig(os.path.join(METHODS_GRAPHS_FOLDER, f"{method_name}.png"), dpi=300)

        plt.close(fig)


if __name__ == "__main__":

    # Get the names of the subfolders (models)
    folders = [
        name for name in os.listdir(RESULTS_FOLDER)
        if os.path.isdir(os.path.join(RESULTS_FOLDER, name))
    ]

    # Get the data file names
    temp_path = os.path.join(RESULTS_FOLDER, folders[0])
    data_files = [
        name for name in os.listdir(temp_path)
        if os.path.isfile(os.path.join(temp_path, name))
    ]

    run_data = readData(folders, data_files)

    # Prep output folders
    if not os.path.isdir(GRAPHS_FOLDER):
        os.mkdir(GRAPHS_FOLDER)
    if not os.path.isdir(MODELS_GRAPHS_FOLDER):
        os.mkdir(MODELS_GRAPHS_FOLDER)
    if not os.path.isdir(METHODS_GRAPHS_FOLDER):
        os.mkdir(METHODS_GRAPHS_FOLDER)
    if not os.path.isdir(MATRIX_FOLDER):
        os.mkdir(MATRIX_FOLDER)

    # Create the Per-Model graphs
    singleModelAccGraphs(run_data)

    # Create the Per-Method Graphs
    singleMethodAccGraphs(run_data)
    singleModelConfGraph(run_data)