import os
import shutil
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
from transformers.trainer_callback import PrinterCallback

from data import get_loaders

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
FINE_TUNED_MODELS_DIR = "./models-ft"

# Supported Models
SUPPORTED_MODELS = {
    # SST-2 Fine-tuned models
    "distilbert-sst2": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    "bert-sst2": "textattack/bert-base-uncased-SST-2",
    "roberta-sst2": "textattack/roberta-base-SST-2",
    "electra-sst2": "howey/electra-base-sst2",
    "bert-large-sst2": "yoshitomo-matsubara/bert-large-uncased-sst2",

    # Untuned models
    
    # # BERT
    # "untuned-bert-cased": "google-bert/bert-base-cased",
    # "untuned-bert-large-cased": "google-bert/bert-large-cased",
    "untuned-bert": "google-bert/bert-base-uncased",
    "untuned-bert-large": "google-bert/bert-large-uncased",

    # RoBERTa
    "untuned-roberta": "FacebookAI/roberta-base",
    "untuned-roberta-large": "FacebookAI/roberta-large",

    # ELECTRA
    "untuned-electra": "google/electra-base-discriminator",
    
    # DistilRoBERTa
    "untuned-distilroberta": "distilbert/distilroberta-base",

    # DistilBERT
    "untuned-distilbert" : "distilbert/distilbert-base-uncased",
    # "untuned-distilbert-cased": "distilbert/distilbert-base-cased",
}

# Default values for Finetuning
# Parameters from https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english
FT_DEFAULT_EPOCHS = 3
FT_DEFAULT_LR = 1e-5
FT_DEFAULT_BATCH_SIZE = 32
FT_DEFAULT_WEIGHTDECAY = 0.01
FT_DEFAULT_WARMUP = 600


def finetune_model(base_model, base_tokenizer, dataset_name, device, save_model=False, model_path=None):

    seqlen = min(base_model.config.max_position_embeddings, base_tokenizer.model_max_length)
    
    finetune_set, eval_set = get_loaders(name=dataset_name, seqlen=seqlen, tokenizer=base_tokenizer, fine_tune=True)

    tuning_args = TrainingArguments(
        output_dir=model_path if save_model else None,

        num_train_epochs=FT_DEFAULT_EPOCHS,
        learning_rate=FT_DEFAULT_LR,
        per_device_eval_batch_size=FT_DEFAULT_BATCH_SIZE,
        per_device_train_batch_size=FT_DEFAULT_BATCH_SIZE,

        weight_decay=FT_DEFAULT_WEIGHTDECAY,
        warmup_steps=FT_DEFAULT_WARMUP,
        
        eval_strategy="epoch",
        metric_for_best_model="eval_loss" if save_model else None,
        greater_is_better=False if save_model else None,

        save_strategy="epoch" if save_model else "no",
        save_total_limit=2 if save_model else None,
        load_best_model_at_end=save_model,

        # Optional: Reduces command line output
        logging_strategy="no",
        disable_tqdm=True,
        log_level="error",
        log_level_replica="error",
        report_to="none",

        seed=torch.initial_seed()

    )

    # Initialize Trainer
    trainer = Trainer(
        model=base_model,
        args=tuning_args,
        train_dataset=finetune_set,
        eval_dataset=eval_set,
        processing_class=base_tokenizer
    )

    # Optional: Supresses output
    trainer.remove_callback(PrinterCallback)

    # Fine-tune the model
    trainer.train()

    if save_model:
        # Delete training checkpoints
        for filename in os.listdir(model_path):

            filepath = os.path.join(model_path, filename)

            if filename.startswith("checkpoint-") and os.path.isdir(filepath):
                shutil.rmtree(filepath)

        # Save fine-tuned model and tokenizer
        trainer.save_model(model_path)

    model = trainer.model

    if device is not None:
        model = model.to(device)

    model.eval()
    
    return trainer.model, trainer.processing_class


# Load tokenizer
def load_tokenizer(name=DEFAULT_MODEL_NAME):
    if not os.path.isdir(MODEL_DIR):
        os.mkdir(MODEL_DIR)

    tokenizer = AutoTokenizer.from_pretrained(name, cache_dir=MODEL_DIR, use_fast=True)
    return tokenizer

# Load model
def load_model(name=DEFAULT_MODEL_NAME, device=None):

    if not os.path.isdir(MODEL_DIR):
        os.mkdir(MODEL_DIR)

    model = AutoModelForSequenceClassification.from_pretrained(name,cache_dir=MODEL_DIR)

    if device is not None:
        model = model.to(device)

    return model

def load_finetuned_model(model_name, dataset_name, device):
    # Check if under FINE_TUNED_MODELS_DIR/MODEL_NAME that "nicename"_{dataset_name} exists

    model_folder = f"{FINE_TUNED_MODELS_DIR}/{model_name}"
    model_path = f"{model_folder}/{model_name.removeprefix("untuned-")}_{dataset_name}"

    model = None
    tokenizer = None
    if os.path.isdir(model_path):
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)

        if device is not None:
                model = model.to(device)
        
        return model, tokenizer

    
    ############################
    # Perform model finetuning #
    ############################

    # Create the output folder
    if not os.path.isdir(model_folder):
        os.makedirs(model_folder, exist_ok=True)

    model_addr = SUPPORTED_MODELS[model_name]

    # Get the base model and tokenizer, and get the finetuning dataset
    base_model = load_model(model_addr, device)
    base_tokenizer = load_tokenizer(model_addr)

    model, tokenizer = finetune_model(base_model, base_tokenizer, dataset_name, device, save_model=True, model_path=model_path)

    return model, tokenizer
