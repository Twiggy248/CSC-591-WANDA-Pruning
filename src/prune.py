import torch
import torch.nn as nn
import pandas as pd
from .data import get_loaders


class WrappedBERT:
    """
    Wraps a BERT-like model layer to collect input activation values 

    Adapted from the Original WrappedGPT class in the WANDA Pruning Repository
    """

    def __init__(self, layer):

        # The GPT layer being wrapped
        self.layer = layer

        # Initalize the activation matrix
        self.scaler_row = torch.zeros((layer.weight.data.shape[1]), device=self.layer.weight.device)
        
        # Number of calibration samples processed
        self.nsamples = 0

    def add_batch(self, inp, attention_mask=None):

        # Standarize the dimensions
        if len(inp.shape) == 2:
            # Need shape to be (batch_size, input_features, output_features) to pull out batch_size
            inp = inp.unsqueeze(0)

        # Reshape input features for linear layers
        if isinstance(self.layer, nn.Linear):
            if len(inp.shape) == 3:
                # Combine batch and sequence dimensions, such that rows are tokens and columns are input features
                inp = inp.reshape((-1, inp.shape[-1]))

            # Remove padded tokens from the calibration input
            if attention_mask is not None:
                # Flatten the attention mask to match the token dimension
                attention_mask = attention_mask.reshape(-1).bool()

                # Retain only tokens marked as valid by the attention mask
                inp = inp[attention_mask]
            
            # Transpose such that Rows = Input features & Columns = tokens
            inp = inp.t()

        # Number of valid tokens in the current batch
        batch_size = inp.shape[1]

        # Rescale to account for new batch
        self.scaler_row *= self.nsamples / (self.nsamples+batch_size)

        # Update with batch size
        self.nsamples += batch_size

        inp = inp.type(torch.float32)

        # Calculates the squared L2 norm for each input feature
        self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2  / self.nsamples


def check_bert_sparsity(model, output):
    """
    Calculates the sparsity of a model and each of its layers
    Adapted from the check_sparsity function from the WANDA repo
    """

    use_cache = model.config.use_cache 
    model.config.use_cache = False 

    blocks = model.distilbert.transformer.layer

    count = 0 
    total_params = 0

    # TODO: Open the output file for the current model

    # Calculate the sparsity for each layer
    for i in range(len(blocks)):
        block = blocks[i]
        layers = find_layers(block)

        sub_count = 0
        sub_params = 0
        for name in layers:
            W = layers[name].weight.data
            W_count = (W==0).sum().item()
            W_params += W.numel()

            count += W_count
            sub_count += W_count
            total_params += W_params
            sub_params += W_params
        
        sparsity = float(sub_count)/sub_params

        # TODO: Save the current layer sparsity to the output file

        print(f"layer {i} sparsity {sparsity:.6f}")

    model_sparsity = float(count)/total_params

    # TODO: Save the total model sparsity
    
    model.config.use_cache = use_cache 
    return model_sparsity





# Adapted from the WANDA Repo
class WrappedGPT:
    """
    Wraps GPT Layer to collect input activation values 

    Adapted from the Original WANDA Pruning Repository
    """

    def __init__(self, layer):

        # The GPT layer being wrapped
        self.layer = layer

        # Initalize the activation matrix
        self.scaler_row = torch.zeros((layer.weight.data.shape[1]), device=self.layer.weight.device)
        
        # Number of calibration samples processed
        self.nsamples = 0

    def add_batch(self, inp):

        # Standarize the dimensions
        if len(inp.shape) == 2:
            # Need shape to be (batch_size, input_features, output_features) to pull out batch_size
            inp = inp.unsqueeze(0)
        batch_size = inp.shape[0]

        # Reshape input features for linear layers
        if isinstance(self.layer, nn.Linear):
            if len(inp.shape) == 3:
                # Combine batch and sequence dimensions, such that rows are tokens and columns are input features
                inp = inp.reshape((-1, inp.shape[-1]))
            # Transpose such that Rows = Input features & Columns = tokens
            inp = inp.t()

        # Rescale to account for new batch
        self.scaler_row *= self.nsamples / (self.nsamples+batch_size)

        # Update with batch size
        self.nsamples += batch_size

        inp = inp.type(torch.float32)

        # Calculates the squared L2 norm for each input feature
        self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2  / self.nsamples


def check_model_sparsity(model, output):
    """
    Calculates the sparsity of a model and each of its layers
    Adapted from the check_sparsity function from the WANDA repo
    """

    use_cache = model.config.use_cache 
    model.config.use_cache = False 

    layers = model.model.layers
    count = 0 
    total_params = 0

    # TODO: Open the output file for the current model

    # Calculate the sparsity for each layer
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        sub_count = 0
        sub_params = 0
        for name in subset:
            W = subset[name].weight.data
            count += (W==0).sum().item()
            total_params += W.numel()

            sub_count += (W==0).sum().item()
            sub_params += W.numel()
        
        sparsity = float(sub_count)/sub_params

        # TODO: Save the current layer sparsity to the output file

        print(f"layer {i} sparsity {sparsity:.6f}")

    model_sparsity = float(count)/total_params

    # TODO: Save the total model sparsity
    
    model.config.use_cache = use_cache 
    return model_sparsity


def find_layers(module, layers=[nn.Linear], name=''):
    """
    Recursively find the layers of a certain type in a module.
    From the WANDA Repo

    Args:
        module (nn.Module): PyTorch module.
        layers (list): List of layer types to find.
        name (str): Name of the module.

    Returns:
        dict: Dictionary of layers of the given type(s) within the module.
    """
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res


def prune_magnitude(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    """
    Performs Magnitude Pruning on a Model
    Adapted from prune_magnitude from the WANDA Repo
    """

    layers = model.model.layers 

    # Go through each layer to prune
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        for name in subset:

            # Get the weight matrix for the sublayer
            W = subset[name].weight.data 
            W_metric = torch.abs(W)

            # Structured N:M Sparsity, where at most N out of every M continiguous weights to be non-zero (See Section 3, Page 4)
            if prune_n != 0:
                W_mask = (torch.zeros_like(W)==1)
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:,ii:(ii+prune_m)].float()
                        W_mask.scatter_(1,ii+torch.topk(tmp, prune_n,dim=1, largest=False)[1], True)
            
            # Unstructured Sparsity
            else:
                thresh = torch.sort(W_metric.flatten().cuda())[0][int(W.numel()*args.sparsity_ratio)].cpu()
                W_mask = (W_metric<=thresh)

            # Apply the mask such that all weights determined to be under the thresehold, are now 0
            W[W_mask] = 0


def return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before):
    """
    Docstring for return_given_alpha
    Adapted from WANDA repo
    
    :param alpha: Fraction of total importance permitted
    :param sort_res: Sorted weight matrix along each row in ascending order
    :param W_metric: Original Weight Matrix
    :param tmp_metric: Cumulative sums of the sorted importance values
    :param sum_before: Sum of importance values for each row
    """

    # Multilpy total importance of row by alpha
    thres_cumsum = sum_before * alpha

    # Identifies the cumultaive sums below the threshold
    sort_mask = tmp_metric <= thres_cumsum.reshape((-1,1))

    # Determine pruning threshold for each row
    thres = torch.gather(sort_res[0], dim=1, index=sort_mask.sum(dim=1, keepdims=True)-1)

    # Generate pruning mask
    W_mask = (W_metric <= thres)

    # Calculate sparsity result
    cur_sparsity = (W_mask==True).sum() / W_mask.numel()
    return W_mask, cur_sparsity


def prepare_calibration_input(model, dataloader, device):
    """
    Captures the hidden states entering the first transformer layer

    Adapted from the WANDA Repo
    """
    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers

    # dev = model.hf_device_map["model.embed_tokens"]
    if "model.embed_tokens" in model.hf_device_map:
        device = model.hf_device_map["model.embed_tokens"]

    dtype = next(iter(model.parameters())).dtype

    # Tensor to store the hidden states during calibration
    inps = torch.zeros((128, model.seqlen, model.config.hidden_size), dtype=dtype, device=device)
    inps.requires_grad = False
    cache = {'i': 0, 'attention_mask': None, "position_ids": None}

    class Catcher(nn.Module):
        """
        Catcher will temporarily replace a layer such that the input values can be intercepted and stored.
        The original layer is restored after calibration
        """
        def __init__(self, module):
            super().__init__()
            self.module = module
        def forward(self, inp, **kwargs):
            """
            Capture the input
            """
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['attention_mask'] = kwargs['attention_mask']
            cache['position_ids'] = kwargs['position_ids']

            # Stop the forward pass
            raise ValueError

    # Replace the first transformer layer (temporarily)
    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(device))
        except ValueError:
            pass 

    # Restore the transformer layer
    layers[0] = layers[0].module

    # Empty tensor for the transformer layer outputs
    outs = torch.zeros_like(inps)

    attention_mask = cache['attention_mask']
    position_ids = cache['position_ids']

    model.config.use_cache = use_cache

    return inps, outs, attention_mask, position_ids 


def prune_wanda(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    """
    Performs WANDA Pruning
        -> Unstructured Sparsity if prune_n and prune_m are 0
        -> Structured N:M Sparsity if prune_n and prune_m are > 0
    Adapted from the WANDA Repo
    """
    use_cache = model.config.use_cache 
    model.config.use_cache = False 

    # TODO: Verify if this is the calibration dataset we want to use
    print("loading calibdation data")
    dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=model.seqlen,tokenizer=tokenizer)
    print("dataset loading complete")

    # Capture the inputs
    with torch.no_grad():
        inps, outs, attention_mask, position_ids = prepare_calibration_input(model, dataloader, device)

    # Process through each transformer block
    blocks = model.model.layers
    for i in range(len(blocks)):

        # Get the pruneable layers from the current block
        block = blocks[i]
        layers = find_layers(block)

        if f"model.layers.{i}" in model.hf_device_map:   ## handle the case for llama-30B and llama-65B, when the device map has multiple GPUs;
            dev = model.hf_device_map[f"model.layers.{i}"]
            inps, outs, attention_mask, position_ids = inps.to(dev), outs.to(dev), attention_mask.to(dev), position_ids.to(dev)

        # Save the pruneable layers as an instance of the WrappedGPT class
        wrapped_layers = {}
        for name in layers:
            wrapped_layers[name] = WrappedGPT(layers[name])

        # Python Forward hook: executed after the forward() method
        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)
            return tmp

        # Track the hooks for each prunable layer
        handles = []
        for name in wrapped_layers:
            handles.append(layers[name].register_forward_hook(add_batch(name)))

        # Collect activation statistics
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = block(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
        # Remove the hooks since the activation values have been collected
        for h in handles:
            h.remove()

        # Calculate the WANDA Importance Scores
        # S_ij = |W_ij| * ||X_j||_2
        for name in layers:
            print(f"pruning layer {i} name {name}")

            # S_ij = |W_ij| * ||X_j||_2
            W_metric = torch.abs(layers[name].weight.data) * torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))

            # Initalizes the pruning mask
            W_mask = (torch.zeros_like(W_metric) == 1)

            # Structured n:m sparsity
            if prune_n != 0:
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:,ii:(ii+prune_m)].float()
                        W_mask.scatter_(1,ii+torch.topk(tmp, prune_n,dim=1, largest=False)[1], True)
            
            # Unstructured Sparsity
            else:

                # Sort the importance scores
                sort_res = torch.sort(W_metric, dim=-1, stable=True)

                # WANDA Variant, using the given_alpha function
                if args.use_variant:
                    # Calculative cumulative sum of the sorted importance scores within each row
                    tmp_metric = torch.cumsum(sort_res[0], dim=1)
                    # Calculate total importance of each row
                    sum_before = W_metric.sum(dim=1)

                    # Current Cumuluative Importance Fraction
                    alpha = 0.4
                    # Lower and Upper Bounds for the search
                    alpha_hist = [0., 0.8]

                    # Evaluates current alpha to produce a mask and calculate current sparsity
                    W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)

                    # Adjust alpha using binary search for a target difference of <= 0.001
                    while (torch.abs(cur_sparsity - args.sparsity_ratio)>0.001) and (alpha_hist[1]-alpha_hist[0]>=0.001):

                        # Too many weights => Decrease alpha
                        if cur_sparsity > args.sparsity_ratio:
                            alpha_new = (alpha + alpha_hist[0]) / 2.0
                            alpha_hist[1] = alpha
                        
                        # Too few weights => Increase Alpha
                        else:
                            alpha_new = (alpha + alpha_hist[1]) / 2.0
                            alpha_hist[0] = alpha

                        alpha = alpha_new 

                        # Get the updated mask and sparsity from the new alpha
                        W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                    print(f"alpha found {alpha} sparsity {cur_sparsity:.6f}")

                # Basic unstructured pruning
                else:
                    # Selects indices of the lowest-importance
                    indices = sort_res[1][:,:int(W_metric.shape[1]*args.sparsity_ratio)]
                    W_mask.scatter_(1, indices, True)

            # Apply the mask to the pruned values, by setting the relevant weights to zero
            layers[name].weight.data[W_mask] = 0  ## set weights to zero 

        # Recalculate the outputs of the pruned transformer block
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = block(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
        # Swap the input and output buffers
        inps, outs = outs, inps

    # Restore config and release cached memory
    model.config.use_cache = use_cache 
    torch.cuda.empty_cache()
