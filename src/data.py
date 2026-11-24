from urllib.request import urlretrieve
import zipfile, os
import random
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

SST = "https://dl.fbaipublicfiles.com/glue/data/SST-2.zip"

# Wrapper for tokenized input IDs
class TokenizerWrapper:
    def __init__(self, input_ids):
        self.input_ids = input_ids

def get_sst2(nsamples, seqlen, tokenizer, fine_tune = False):

    # Get the SST-2 dataset
    data_file = "SST.zip"
    data_dir =  "SST-2/"

    # Check if the dataset has already been downloaded
    if not os.path.isdir(data_dir):

        urlretrieve(SST, data_file)
        with zipfile.ZipFile(data_file) as zip_ref:
                zip_ref.extractall(".")
        
        os.remove(data_file)
    if not fine_tune:
        # Load the train and test datasets
        traindata = load_dataset("csv", data_files="./SST-2/train.tsv", delimiter="\t", split="train")
        testdata = load_dataset("csv", data_files="./SST-2/dev.tsv", delimiter="\t", split="train")
    
        # Get a subsection of the training data for calibration purposes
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

    # Optimize dataset for finetuning
    else: 
        traindata = load_dataset("csv", data_files="./SST-2/train.tsv", delimiter="\t", split="train")

        # Encode the label column
        traindata = traindata.class_encode_column("label")

        # 90-10 stratified data split for 
        split_data = traindata.train_test_split(test_size=0.1, shuffle=True, stratify_by_column="label")

        finetune_set = split_data["train"]
        finetune = []

        for sample in finetune_set:
        
            inp = tokenizer(sample["sentence"], return_tensors="pt", 
                            padding="max_length", truncation=True, max_length=seqlen)

            inp["label"] = torch.tensor([sample["label"]])

            finetune.append(inp)

        eval_set = split_data["test"]
        eval = []

        for sample in eval_set:
                
            inp = tokenizer(sample["sentence"], return_tensors="pt", 
                            padding="max_length", truncation=True, max_length=seqlen)

            inp["label"] = torch.tensor([sample["label"]])

            eval.append(inp)

        return finetune, eval


# Function to select the appropriate loader based on dataset name
def get_loaders(name, nsamples=128, seqlen=2048, tokenizer=None, fine_tune=False):
    """
    Get the loaders for the specified dataset

    Adapted from the original WANDA Repoistory code
    """
    if "sst2" in name:
        return get_sst2(nsamples, seqlen, tokenizer, fine_tune)