"""TextCNN classifier for tokenized text sequences."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class TextCNN(nn.Module):
    def __init__(
        self,
        *,
        vocabulary_size: int,
        embedding_dim: int,
        filter_count: int,
        kernel_sizes: list[int] | tuple[int, ...],
        dropout: float,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        if vocabulary_size <= 2:
            raise ValueError("vocabulary_size must exceed the special tokens.")
        if not kernel_sizes or any(size <= 0 for size in kernel_sizes):
            raise ValueError("kernel_sizes must contain positive integers.")

        self.kernel_sizes = tuple(int(size) for size in kernel_sizes)
        self.embedding = nn.Embedding(
            vocabulary_size,
            embedding_dim,
            padding_idx=padding_idx,
        )
        self.convolutions = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=embedding_dim,
                    out_channels=filter_count,
                    kernel_size=kernel_size,
                )
                for kernel_size in self.kernel_sizes
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(filter_count * len(self.kernel_sizes), 1)

    def forward(
        self, input_ids: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        embedded = self.embedding(input_ids).transpose(1, 2)
        pooled_outputs: list[torch.Tensor] = []

        for kernel_size, convolution in zip(
            self.kernel_sizes, self.convolutions
        ):
            activations = F.relu(convolution(embedded))
            output_width = activations.size(2)

            valid_widths = (lengths - kernel_size + 1).clamp(
                min=1, max=output_width
            )
            positions = torch.arange(
                output_width, device=activations.device
            ).unsqueeze(0)
            padding_mask = positions >= valid_widths.unsqueeze(1)
            activations = activations.masked_fill(
                padding_mask.unsqueeze(1), torch.finfo(activations.dtype).min
            )
            pooled_outputs.append(activations.max(dim=2).values)

        representation = torch.cat(pooled_outputs, dim=1)
        return self.classifier(self.dropout(representation)).squeeze(-1)
