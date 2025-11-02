import torch
import torch.nn as nn
import torch.nn.functional as F


class SkimRNN(nn.Module):
    """
    Light-weight Skim-RNN variant for continuous feature sequences.
    The module keeps two GRU towers (large & small) and learns a per-sequence
    gate that softly selects which tower to rely on.
    """

    def __init__(
        self,
        input_dim: int,
        large_cell_size: int,
        small_cell_size: int,
        n_class: int,
        embed_dim: int | None = None,
        num_layers: int = 2,
        dropout: float = 0.1,
        tau: float = 1.0,
        gate_hidden: int = 128,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.embed_dim = embed_dim or input_dim
        self.large_cell_size = large_cell_size
        self.small_cell_size = small_cell_size
        self.n_class = n_class
        self.num_layers = num_layers
        self.dropout_prob = dropout
        self.tau = tau

        if self.embed_dim != self.input_dim:
            self.input_proj = nn.Linear(self.input_dim, self.embed_dim)
        else:
            self.input_proj = nn.Identity()

        gru_dropout = dropout if num_layers > 1 else 0.0
        self.large_rnn = nn.GRU(
            self.embed_dim,
            self.large_cell_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.small_rnn = nn.GRU(
            self.embed_dim,
            self.small_cell_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )

        gate_in_dim = self.embed_dim + self.large_cell_size + self.small_cell_size
        self.gate = nn.Sequential(
            nn.Linear(gate_in_dim, gate_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(gate_hidden, 2),
        )

        self.time_classifier_large = nn.Linear(self.large_cell_size, self.n_class)
        self.time_classifier_small = nn.Linear(self.small_cell_size, self.n_class)

        self.classifier_large = nn.Sequential(
            nn.Linear(self.large_cell_size, 512),
            nn.Dropout(dropout),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.n_class),
        )
        self.classifier_small = nn.Sequential(
            nn.Linear(self.small_cell_size, 512),
            nn.Dropout(dropout),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.n_class),
        )

    def forward(self, features, lengths, tau: float | None = None):
        """
        Args:
            features: padded batch tensor [B, T, input_dim]
            lengths: tensor of true sequence lengths [B]
            tau: optional temperature for Gumbel-Softmax during training

        Returns:
            logits: [B, n_class]
            gate_probs: [B, 2]
            tower_states: dict with keys 'large' and 'small'
        """
        tau = tau or self.tau

        embedded = self.input_proj(features)

        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_large, h_large = self.large_rnn(packed)
        packed_small, h_small = self.small_rnn(packed)

        out_large, _ = nn.utils.rnn.pad_packed_sequence(
            packed_large, batch_first=True
        )
        out_small, _ = nn.utils.rnn.pad_packed_sequence(
            packed_small, batch_first=True
        )

        h_last_large = h_large[-1]
        h_last_small = h_small[-1]

        pooled = embedded.mean(dim=1)
        gate_in = torch.cat([pooled, h_last_large, h_last_small], dim=-1)
        gate_logits = self.gate(gate_in)

        if self.training:
            eps = 1e-9
            u = torch.rand_like(gate_logits).clamp_(eps, 1 - eps)
            gumbel_noise = -torch.log(-torch.log(u))
            gate_logits = (gate_logits + gumbel_noise) / tau
            gate_probs = F.softmax(gate_logits, dim=-1)
        else:
            gate_probs = F.one_hot(
                gate_logits.argmax(dim=-1), num_classes=gate_logits.size(-1)
            ).float()

        step_logits_large = self.time_classifier_large(out_large)
        step_logits_small = self.time_classifier_small(out_small)
        step_logits = (
            gate_probs[:, 0:1, None] * step_logits_large
            + gate_probs[:, 1:2, None] * step_logits_small
        )

        logits_large = self.classifier_large(h_last_large)
        logits_small = self.classifier_small(h_last_small)
        seq_logits = (
            gate_probs[:, 0:1] * logits_large
            + gate_probs[:, 1:2] * logits_small
        )

        tower_states = {
            "large": out_large,
            "small": out_small,
        }

        return step_logits, seq_logits, gate_probs, tower_states
