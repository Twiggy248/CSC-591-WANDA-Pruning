import urllib as url
import zipfile, os
import random, torch
import numpy as np
from datasets import load_dataset

SST = "https://dl.fbaipublicfiles.com/glue/data/SST-2.zip"

DATA_OPTIONS = ["SST-2", "C4", "Wikitext-2"]

# Data Option Descriptions
#   1. SST-2: Single-sentences with a binary sentiment label (positive vs negative)
#   2: C4: Dataset from Webcrawlers, preprocessed in text corpi
#   3: Wikitext-2: Datatset from Verified Good and Featured Wikipedia articles

# Set seed for reproducibility
def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)

# Wrapper for tokenized input IDs
class TokenizerWrapper:
    def __init__(self, input_ids):
        self.input_ids = input_ids

def get_sst2(nsamples, seed, seqlen, tokenizer):

    # Get the SST-2 dataset
    data_file = "SST.zip"
    data_dir =  "SST-2/"
    os.mkdir(data_dir)

    url.urlretrieve(SST, data_file)
    with zipfile.ZipFile(data_file) as zip_ref:
            zip_ref.extractall(data_dir)
    os.remove(data_file)

    # Load the train and test datasets
    traindata = load_dataset("SST-2/train.tsv")
    testdata = load_dataset("SST-2/dev.tsv")

    # Tokenize the dataset
    trainenc = tokenizer(" ".join(traindata['text']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

    # Generate samples from training set
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc


# Function to select the appropriate loader based on dataset name
def get_loaders(name, nsamples=128, seed=0, seqlen=2048, tokenizer=None):
    """
    Get the loaders for the specified dataset

    Adapted from the original WANDA Repoistory code
    """
    if "sst2" in name:
        return get_sst2(nsamples, seed, seqlen, tokenizer)