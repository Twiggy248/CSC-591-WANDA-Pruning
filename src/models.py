from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL_NAME = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
MODEL_DIR = "./models"

# Supported SST-2 classification models
SUPPORTED_MODELS = {
    "distilbert": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    "bert": "textattack/bert-base-uncased-SST-2",
    "roberta": "textattack/roberta-base-SST-2",
    "electra": "howey/electra-base-sst2",
    "distilroberta": "azizbarank/distilroberta-base-sst2-distilled",
    "bert-large": "yoshitomo-matsubara/bert-large-uncased-sst2"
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
