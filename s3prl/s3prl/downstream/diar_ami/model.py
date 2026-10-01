# -*- coding: utf-8 -*- #
"""*********************************************************************************************"""
#   FileName     [ model.py ]
#   Synopsis     [ Baseline model for speaker diarization ]
#   Author       [ Jiatong ]
#   Copyright    [ Copyright(c), Johns Hopkins University ]
"""*********************************************************************************************"""


###############
# IMPORTATION #
###############
import torch
import torch.nn as nn


#########
# MODEL #
#########
class Model(nn.Module):
    def __init__(self, input_dim, output_class_num, rnn_layers, hidden_size, bidirectional=False, **kwargs):
        super(Model, self).__init__()

        # init attributes
        self.use_rnn = rnn_layers > 0
        if self.use_rnn:
            self.rnn = nn.LSTM(
                input_dim, hidden_size, num_layers=rnn_layers, batch_first=True, bidirectional=bidirectional
            )
            if bidirectional:
                self.linear = nn.Linear(hidden_size * 2, output_class_num)
            else:
                self.linear = nn.Linear(hidden_size, output_class_num)
        else:
            self.linear = nn.Linear(input_dim, output_class_num)

    def forward(self, features):
        features = features.float()
        if self.use_rnn:
            hidden, _ = self.rnn(features)
            predicted = self.linear(hidden)
        else:
                predicted = self.linear(features)
        return predicted

class BLSTM_FILM(nn.Module):
    def __init__(
            self,
            input_dim=768,
            hidden_size: int = 512,
            rnn_layers: int = 2,
            film_dim=1,
            output_class_num = None,
            bidirectional=True, **kwargs,
            # attention_in: int = 256,
    ) -> None:
        super().__init__()

        assert rnn_layers in [2, 3], "Currently only 2 or 3 layers supported for blstm"
        if rnn_layers == 2:
            self.blstm_layers = nn.ModuleList([
                FiLM(input_dim, film_dim), # att oder input size?
                torch.nn.LSTM(input_dim, hidden_size, num_layers=1, bidirectional=True, batch_first=True),
                FiLM(2*hidden_size, film_dim),
                torch.nn.LSTM(2*hidden_size, hidden_size, num_layers=1, bidirectional=True, batch_first=True),
            ])
        else:
            self.blstm_layers = nn.ModuleList([
            FiLM(input_dim, film_dim),
            torch.nn.LSTM(input_dim, hidden_size, num_layers=1, bidirectional=True, batch_first=True),
            FiLM(2*hidden_size, film_dim),
            torch.nn.LSTM(2*hidden_size, hidden_size, num_layers=1, bidirectional=True, batch_first=True),
            FiLM(2*hidden_size, film_dim),
            torch.nn.LSTM(2*hidden_size, hidden_size, num_layers=1, bidirectional=True, batch_first=True),
        ])
        self.linear = nn.Linear(hidden_size * 2, output_class_num)


    def forward(self, x: torch.Tensor, num_spk) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input tensor (#batch, time, idim).
        """
        hidden=None
        for cnt, layer in enumerate(self.blstm_layers):
            if cnt % 2 == 0:  # FiLM layer
                x = layer(x, num_spk)
                # print("film", x.shape) #first [16, 399, 768], then [16, 399, 1024]
            else:
                x, _ = layer(x) # No dedicated hidden initialization
                # print("blstm", x.shape) [16, 399, 1024]
        predicted = self.linear(x)
        return predicted

class FiLM(nn.Module):
    def __init__(self, feature_dim, conditioning_dim, hidden=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(conditioning_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2 * feature_dim)  # gamma and beta
        )

    def forward(self, x, cond):
        """
        x: (B, T, F) mainfeatures
        cond: (B, T, C) or (B, C) Modulationsignal (z.B. num_spk)
        """
        if cond.dim() == 2:  # time dimension
            cond = cond.unsqueeze(1).expand(-1, x.size(1), -1)

        gamma_beta = self.mlp(cond)          # (B, T, 2F)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=-1)

        return gamma * x + beta