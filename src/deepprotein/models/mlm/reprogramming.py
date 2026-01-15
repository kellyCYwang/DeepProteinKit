import torch
import torch.nn as nn
from transformers import BertConfig, BertForMaskedLM, BertModel
from transformers.models.bert.modeling_bert import (BertEmbeddings,
                                                    BertLMPredictionHead,
                                                    BertOnlyMLMHead,
                                                    BertPreTrainedModel)


class BertConfigProtein(BertConfig):
    def __init__(
        self, vocab_size_protein=None, pad_token_id_prot=None, *args, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.vocab_size_protein = vocab_size_protein
        self.pad_token_id_prot = pad_token_id_prot


class ModifiedBertLMPredictionHead(BertLMPredictionHead):
    def __init__(self, config):
        super().__init__(config)
        self.gamma = nn.Linear(config.vocab_size, config.vocab_size_protein, bias=False)
        self.gamma.bias = nn.Parameter(torch.zeros(config.vocab_size_protein))

    def forward(self, hidden_states):
        hidden_states = super().forward(hidden_states)
        hidden_states = self.gamma(hidden_states)
        return hidden_states


class ModifiedBertOnlyMLMHead(BertOnlyMLMHead):
    def __init__(self, config):
        super().__init__(config)
        self.predictions = ModifiedBertLMPredictionHead(config)

    def forward(self, sequence_output):
        prediction_scores = self.predictions(sequence_output)
        return prediction_scores


class ModifiedBertEmbeddings(BertEmbeddings):
    def __init__(self, config):
        super().__init__(config)
        self.conf = config
        # Project protein vocabulary to English vocabulary
        self.theta = nn.Embedding(
            config.vocab_size_protein,
            config.vocab_size,
            padding_idx=config.pad_token_id_prot,
        )

    def forward(
        self,
        input_ids=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
        past_key_values_length=0,
    ):
        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]

        seq_length = input_shape[1]

        if position_ids is None:
            position_ids = self.position_ids[
                :, past_key_values_length : seq_length + past_key_values_length
            ]

        if token_type_ids is None:
            if hasattr(self, "token_type_ids"):
                buffered_token_type_ids = self.token_type_ids[:, :seq_length]
                buffered_token_type_ids_expanded = buffered_token_type_ids.expand(
                    input_shape[0], seq_length
                )
                token_type_ids = buffered_token_type_ids_expanded
            else:
                token_type_ids = torch.zeros(
                    input_shape, dtype=torch.long, device=self.position_ids.device
                )

        if inputs_embeds is None:
            inputs_embeds = self.theta(input_ids)
            inputs_embeds = torch.matmul(inputs_embeds, self.word_embeddings.weight)

        token_type_embeddings = self.token_type_embeddings(token_type_ids)
        embeddings = inputs_embeds + token_type_embeddings
        if self.position_embedding_type == "absolute":
            position_embeddings = self.position_embeddings(position_ids)
            embeddings += position_embeddings
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings


class BertForMaskedLMProt(BertForMaskedLM):
    def __init__(self, config):
        super().__init__(config)
        self.bert = BertModel(config, add_pooling_layer=False)
        self.bert.embeddings = ModifiedBertEmbeddings(config)
        self.cls = ModifiedBertOnlyMLMHead(config)
        self.init_weights()
