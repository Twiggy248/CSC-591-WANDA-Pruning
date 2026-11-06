from urllib.request import urlretrieve
import zipfile, os
import random
import torch
from datasets import load_dataset

SST = "https://dl.fbaipublicfiles.com/glue/data/SST-2.zip"

# Wrapper for tokenized input IDs
class TokenizerWrapper:
    def __init__(self, input_ids):
        self.input_ids = input_ids

def get_sst2(nsamples, seqlen, tokenizer):

    # Get the SST-2 dataset
    data_file = "SST.zip"
    data_dir =  "SST-2/"

    # Check if the dataset has already been downloaded
    if not os.path.isdir(data_dir):

        urlretrieve(SST, data_file)
        with zipfile.ZipFile(data_file) as zip_ref:
                zip_ref.extractall(".")
        
        os.remove(data_file)

    # Load the train and test datasets
    traindata = load_dataset("csv", data_files="./SST-2/train.tsv", delimiter="\t", split="train")
    testdata = load_dataset("csv", data_files="./SST-2/dev.tsv", delimiter="\t", split="train")

    # Get the calibration data
    trainloader = []
    sample_indices = random.sample(range(len(traindata)), nsamples)

    for i in sample_indices:

        inp = tokenizer(traindata[i]["sentence"], return_tensors="pt", 
                        padding="max_length", truncation=True, max_length=seqlen)

        trainloader.append(inp)

    # Generate evaluation samples from the development set
    testloader = []

    for sample in testdata:

        inp = tokenizer(sample["sentence"], return_tensors="pt", 
                        padding="max_length", truncation=True, max_length=seqlen)

        inp["labels"] = torch.tensor([sample["label"]])

        testloader.append(inp)

    return trainloader, testloader


# Function to select the appropriate loader based on dataset name
def get_loaders(name, nsamples=128, seqlen=2048, tokenizer=None):
    """
    Get the loaders for the specified dataset

    Adapted from the original WANDA Repoistory code
    """
    if "sst2" in name:
        return get_sst2(nsamples, seqlen, tokenizer)