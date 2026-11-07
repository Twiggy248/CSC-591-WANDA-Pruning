from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

MODEL_NAME = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
MODEL_DIR = "./models"

# TODO: Update to include options for using
#   -> "textattack/bert-base-uncased-SST-2"
#   -> 	textattack/roberta-base-SST-2
#   -> 	howey/electra-base-sst2
#   -> 	azizbarank/distilroberta-base-sst2-distilled
#   -> 	yoshitomo-matsubara/bert-large-uncased-sst2

def load_tokenizer(name=MODEL_NAME):
    tokenizer = DistilBertTokenizerFast.from_pretrained(name, cache_dir=MODEL_DIR)
    return tokenizer

# Load model (DistilBERT)
def load_model(name=MODEL_NAME, device=None):
    model = DistilBertForSequenceClassification.from_pretrained(name, num_labels=2, cache_dir=MODEL_DIR)

    if device is not None:
        model = model.to(device)

    return model

# Get attention layers
def get_attention_layers(model: DistilBertForSequenceClassification):
    layers = {}

    model_layers = model.distilbert.transformer.layer

    for index, m_layer in enumerate(model_layers):

        attention = m_layer.attention
        for layer_name in ("q_lin", "k_lin", "v_lin", "out_lin"):
                name = f"distilbert.transformer.layer.{index}.attention.{layer_name}"
    
                layers[name] = getattr(attention, layer_name)
    
    return layers

# Get forward feed network (ffn) layers
def get_ffn_layers(model: DistilBertForSequenceClassification):
    layers = {}
    model_layers = model.distilbert.transformer.layer

    for index, m_layer in enumerate(model_layers):
        ffn = m_layer.ffn
        for layer_name in ("lin1", "lin2"):
            name = f"distilbert.transformer.layer.{index}.ffn.{layer_name}"
            layers[name] = getattr(ffn, layer_name)
    
    return layers


# Get pruneable layers (See find_layers() in Wanda repo)
def get_prunable_layers(model: DistilBertForSequenceClassification):
    layers = {}

    layers.update(get_attention_layers(model))
    layers.update(get_ffn_layers(model))

    return layers
