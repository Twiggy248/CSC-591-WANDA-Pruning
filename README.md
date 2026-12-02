# Evaluating WANDA Pruning on Encoder-only Models

Important Notes: 
* Raw data results can be found in src/results/
* Graphs can be found in src/graphs/
    - graphs/methods contains graphs for a specific pruning method and all model performances across sparsiy levels
    - graphs/models contains graphs for indiviual model pefromance for different pruning methods across sparsity levels


Requirements for running the pruning process
* Install the CUDA version of PyTorch (https://pytorch.org/get-started/locally/)
* pip install -r requirements.txt