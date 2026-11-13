from transformers import AutoModelForSequenceClassification, AutoTokenizer

##############################################################
# OPTIONAL 
import logging

from transformers import logging as transformers_logging
from huggingface_hub import logging as hub_logging
from huggingface_hub.utils import disable_progress_bars

# Only display error-level log messages
transformers_logging.set_verbosity_error()
hub_logging.set_verbosity_error()

# Disable progress bars
transformers_logging.disable_progress_bar()
disable_progress_bars()

# Suppress warnings from the Hugging Face Hub logger
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
##############################################################

DEFAULT_MODEL_NAME = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
MODEL_DIR = "./models"

# Supported SST-2 classification models
SUPPORTED_MODELS = {
    "distilbert": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    "bert": "textattack/bert-base-uncased-SST-2",
    "roberta": "textattack/roberta-base-SST-2",
    "electra": "howey/electra-base-sst2",
    "distilroberta": "distilbert/distilroberta-base",
    "bert-large": "yoshitomo-matsubara/bert-large-uncased-sst2",
    "untuned-bert": "google-bert/bert-base-uncased",
    "untuned-bert-large": "google-bert/bert-large-uncased"
}

def load_tokenizer(name=DEFAULT_MODEL_NAME):
    tokenizer = AutoTokenizer.from_pretrained(name, cache_dir=MODEL_DIR, use_fast=True)
    return tokenizer

# Load model (DistilBERT)
def load_model(name=DEFAULT_MODEL_NAME, device=None):
    model = AutoModelForSequenceClassification.from_pretrained(name,cache_dir=MODEL_DIR)

    if device is not None:
        model = model.to(device)

    return model
