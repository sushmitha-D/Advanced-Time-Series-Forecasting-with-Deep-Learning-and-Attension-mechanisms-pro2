
import torch
import torch.nn as nn

class Attention(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.attn = nn.Linear(hidden*2, hidden)
        self.v = nn.Linear(hidden, 1, bias=False)

    def forward(self, hidden, enc_out):
        seq_len = enc_out.size(1)
        hidden = hidden.unsqueeze(1).repeat(1, seq_len, 1)
        energy = torch.tanh(self.attn(torch.cat((hidden, enc_out), dim=2)))
        return torch.softmax(self.v(energy).squeeze(2), dim=1)

class Seq2Seq(nn.Module):
    def __init__(self, input_dim, hidden, horizon):
        super().__init__()
        self.encoder = nn.LSTM(input_dim, hidden, batch_first=True)
        self.decoder = nn.LSTM(1, hidden, batch_first=True)
        self.attn = Attention(hidden)
        self.fc = nn.Linear(hidden*2, horizon)

    def forward(self, x):
        enc_out, (h, c) = self.encoder(x)
        weights = self.attn(h[-1], enc_out)
        context = torch.bmm(weights.unsqueeze(1), enc_out).squeeze(1)
        out = self.fc(torch.cat((context, h[-1]), dim=1))
        return out, weights
