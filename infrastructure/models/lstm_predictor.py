import torch
import torch.nn as nn

class LSTMPredictor(nn.Module):
    """
    Hierarchical Workload Predictor (HWP).
    Uses an LSTM to forecast per-level cache hit-ratio trajectories.
    Input: Sequence of memory accesses or recent cache statistics.
    Output: Predicted hit-ratio for the next epoch.
    """
    def __init__(self, input_dim: int = 1, hidden_dim: int = 32, num_layers: int = 1, output_dim: int = 1):
        super(LSTMPredictor, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Batch_first=True means input should be (batch, seq, feature)
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        
        # Fully connected layer to map LSTM output to expected hit-ratio
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        """
        x: shape (batch_size, sequence_length, input_dim)
        """
        # Initialize hidden state and cell state with zeros
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        
        # Forward propagate LSTM
        # out: tensor of shape (batch_size, seq_length, hidden_dim)
        out, _ = self.lstm(x, (h0, c0))
        
        # Decode the hidden state of the last time step
        # out[:, -1, :] takes the output of the last sequence step
        out = self.fc(out[:, -1, :])
        
        # Use sigmoid to ensure the predicted hit-ratio is between 0 and 1
        out = torch.sigmoid(out)
        return out
