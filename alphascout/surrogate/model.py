import torch
import torch.nn as nn
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from lightgbm import LGBMRegressor

class NeuralSurrogate(nn.Module):
    def __init__(self, vocab_size: int, config_dim: int, hidden_dim: int = 64):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.ast_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        
        self.config_encoder = nn.Sequential(
            nn.Linear(config_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)
        )
        
    def forward(self, ast_seq: torch.Tensor, config: torch.Tensor):
        # ast_seq: (batch, seq_len)
        emb = self.embedding(ast_seq)
        _, h_n = self.ast_gru(emb)
        h_ast = h_n[-1] # take the last hidden state from the top GRU layer
        
        h_config = self.config_encoder(config)
        
        fused = torch.cat([h_ast, h_config], dim=-1)
        out = self.head(fused)
        
        mu = out[:, 0]
        log_var = out[:, 1]
        
        return mu, log_var
        


class MeanBaseline:
    def __init__(self):
        self.mean = 0.0
        
    def fit(self, y):
        self.mean = np.mean(y)
        
    def predict(self, X):
        return np.full((len(X),), self.mean)

def get_gbdt_model():
    return HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, random_state=42)

def get_lgbm_model():
    # verbose=-1 suppresses output warnings/info logs
    # n_jobs=1 prevents silent OpenMP crashes on Mac OS Apple Silicon
    return LGBMRegressor(n_estimators=100, learning_rate=0.1, random_state=42, verbose=-1, n_jobs=1)
