import torch
from transformers.masking_utils import create_bidirectional_mask

class ModelAdapter:
    """
    Provides a common interface for accessing transformer blocks and running individual blocks during pruning.
    """

    def __init__(self, model):

        self.model = model
        self.model_type = model.config.model_type

        # Identify the underlying transformer model
        if self.model_type == "distilbert":
            self.base_model = model.distilbert
            self.blocks = self.base_model.transformer.layer

        elif self.model_type == "bert":
            self.base_model = model.bert
            self.blocks = self.base_model.encoder.layer

        elif self.model_type == "roberta":
            self.base_model = model.roberta
            self.blocks = self.base_model.encoder.layer

        elif self.model_type == "electra":
            self.base_model = model.electra
            self.blocks = self.base_model.encoder.layer

    # Return the transformer blocks
    def get_transformer_blocks(self):
        return self.blocks

    # Return hidden-state dimension
    def get_hidden_size(self):

        if self.model_type == "distilbert":
            return self.model.config.dim

        return self.model.config.hidden_size

    # Return maximum sequence length
    def get_max_sequence_length(self):
        return self.model.config.max_position_embeddings

    # Prepare attention mask expected by an individual block
    def prepare_attention_mask(self, attention_mask, hidden_states):

        # Some BERT-models require a different way to prep the attention mask, so this standardizes it for consistent results
        return create_bidirectional_mask(config=self.base_model.config, inputs_embeds=hidden_states, attention_mask=attention_mask)

    # Execute an individual transformer block
    def forward_block(self, block, hidden_states, attention_mask):

        mask = self.prepare_attention_mask(attention_mask, hidden_states)

        if self.model_type == "distilbert":
            outputs = block(hidden_states, attn_mask=mask)

        else:
            outputs = block(hidden_states, attention_mask=mask)

        # Return the updated hidden states
        return outputs[0]
