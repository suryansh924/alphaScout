import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np

def gaussian_nll_loss(mu, log_var, target):
    # log_var = log(sigma^2)
    # NLL = 0.5 * (log_var + (target - mu)^2 / exp(log_var))
    # We ignore the constant log(2pi) term
    loss = 0.5 * (log_var + ((target - mu) ** 2) / torch.exp(log_var))
    return loss.mean()

def train_neural_surrogate(model, train_loader, val_loader, epochs=50, lr=1e-3, device="cpu"):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_loss = float('inf')
    best_state = None
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for feat, target in train_loader:
            ast = feat["ast"].to(device)
            ast_seq = feat["ast_seq"].to(device)
            config = feat["config"].to(device)
            target = target.to(device)
            
            optimizer.zero_grad()
            mu, log_var = model(ast_seq, config)
            loss = gaussian_nll_loss(mu, log_var, target)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * len(target)
            
        train_loss /= len(train_loader.dataset)
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for feat, target in val_loader:
                ast = feat["ast"].to(device)
                ast_seq = feat["ast_seq"].to(device)
                config = feat["config"].to(device)
                target = target.to(device)
                mu, log_var = model(ast_seq, config)
                loss = gaussian_nll_loss(mu, log_var, target)
                val_loss += loss.item() * len(target)
                
        val_loss /= len(val_loader.dataset)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            
    model.load_state_dict(best_state)
    return model

def evaluate_neural_surrogate(model, loader, device="cpu"):
    model.eval()
    mus, sigmas, targets = [], [], []
    with torch.no_grad():
        for feat, target in loader:
            ast = feat["ast"].to(device)
            ast_seq = feat["ast_seq"].to(device)
            config = feat["config"].to(device)
            mu, log_var = model(ast_seq, config)
            sigma = torch.exp(0.5 * log_var)
            
            mus.append(mu.cpu().numpy())
            sigmas.append(sigma.cpu().numpy())
            targets.append(target.numpy())
            
    return np.concatenate(mus), np.concatenate(sigmas), np.concatenate(targets)
