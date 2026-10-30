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

# Wrapper for tokenized input IDs

# Load and process wikitext2 dataset
def get_wikitext2(nsamples, seed, seqlen, tokenizer):

    # TODO: Should we randomize which shard of the C4 dataset is loaded for training/validation?
    # TODO: Check the dataset name to verify it is not outdated
    # Load train and test datasets
    traindata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
    testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')

    # Tokenize the datasets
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


def get_c4(nsamples, seed, seqlen, tokenizer):
    """
    Loads the calibration and validation data from the C4 Dataset

    Adapted from the WANDA Repo
    
    :param nsamples: Number of Calibration Samples to generate
    :param seed: Random seed for reproducibility
    :param seqlen: Number of tokens for each calibration sample
    :param tokenizer: Tokenizer used for converting text into tokens
    """

    # TODO: Should we randomize which shard of the C4 dataset is loaded for training/validation?
    # TODO: Check the dataset name to verify it is not outdated
    # Load train and validation datasets
    traindata = load_dataset('allenai/c4', 'allenai--c4', data_files={'train': 'en/c4-train.00000-of-01024.json.gz'}, split='train')
    valdata = load_dataset('allenai/c4', 'allenai--c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'}, split='validation')

    random.seed(seed)
    trainloader = []

    # Generate samples from training set
    for _ in range(nsamples):

        # Find a long enough document
        while True:
            # Select a random document and tokenize
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')

            # If the document has more tokens than the sequence length, exit the search loop
            if trainenc.input_ids.shape[1] > seqlen:
                break

        # Extract a sequence of the desire length from the document
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    # Prepare validation dataset
    valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt')
    valenc = valenc.input_ids[:, :(256 * seqlen)]
    valenc = TokenizerWrapper(valenc)
    return trainloader, valenc


# Function to select the appropriate loader based on dataset name
def get_loaders(name, nsamples=128, seed=0, seqlen=2048, tokenizer=None):
    """
    Get the loaders for the specified dataset

    Adapted from the original WANDA Repoistory code
    """
    if 'wikitext2' in name:
        return get_wikitext2(nsamples, seed, seqlen, tokenizer)
    if "c4" in name:
        return get_c4(nsamples, seed, seqlen, tokenizer)
    if "sst2" in name:
        return get_sst2(nsamples, seed, seqlen, tokenizer)