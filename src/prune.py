# High-level program for pruning a model

def prune_model_uniform(model, activation_norms, sparsity):
    pass

def prune_model_layerwise(model, activation_norms, sparsity_map):
    pass

# See check_sparsity.py in WANDA repo
def calculate_model_sparsity(model, target_layers):
    pass

# prune_magnitude.py in WANDA repo as an optional baseline