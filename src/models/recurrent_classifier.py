"""RNN/LSTM text classifier using packed variable-length sequences."""

from __future__ import annotations

import torch
from torch import nn


class RecurrentTextClassifier(nn.Module):
    def __init__(
        self,
        *,
        vocabulary_size: int,
        embedding_dim: int,
        hidden_dim: int,
        cell_type: str,
        bidirectional: bool,
        dropout: float,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        normalized_type = cell_type.lower()
        if normalized_type not in {"rnn", "lstm"}:
            raise ValueError("cell_type must be 'rnn' or 'lstm'.")

        self.cell_type = normalized_type
        self.bidirectional = bidirectional
        self.embedding = nn.Embedding(
            vocabulary_size, embedding_dim, padding_idx=padding_idx
        )
        self.embedding_dropout = nn.Dropout(dropout)

        recurrent_class = nn.RNN if normalized_type == "rnn" else nn.LSTM
        recurrent_kwargs = {
            "input_size": embedding_dim,
            "hidden_size": hidden_dim,
            "num_layers": 1,
            "batch_first": True,
            "bidirectional": bidirectional,
        }
        if normalized_type == "rnn":
            recurrent_kwargs["nonlinearity"] = "tanh"
        self.recurrent = recurrent_class(**recurrent_kwargs)

        representation_dim = hidden_dim * (2 if bidirectional else 1)
        self.output_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(representation_dim, 1)

    def forward(
        self, input_ids: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        embedded = self.embedding_dropout(self.embedding(input_ids))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.recurrent(packed)
        if self.cell_type == "lstm":
            hidden = hidden[0]

        if self.bidirectional:
            representation = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            representation = hidden[-1]
        return self.classifier(self.output_dropout(representation)).squeeze(-1)
