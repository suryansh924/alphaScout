import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C
from sklearn.preprocessing import StandardScaler
from typing import Optional, List, Tuple, Dict, Any
from alphascout.bo.simulator import SearchEnvironment
from alphascout.bo.neighbors import robust_acquisition_scores
from alphascout.surrogate.model import get_lgbm_model, NeuralSurrogate
from torch.utils.data import DataLoader, TensorDataset
import copy
import torch.optim as optim

class BaseStrategy:
    def __init__(self, name: str):
        self.name = name
        
    def run(self, env: SearchEnvironment, context: Dict[str, Any]):
        raise NotImplementedError()


class RandomSearch(BaseStrategy):
    def __init__(self):
        super().__init__("RandomSearch")
        
    def run(self, env: SearchEnvironment, context: Dict):
        candidates = env.candidate_space["config_hash"].tolist()
        np.random.shuffle(candidates)
        for chash in candidates:
            if env.is_done():
                break
            env.evaluate(chash)


class GridSearch(BaseStrategy):
    def __init__(self):
        super().__init__("GridSearch")
        
    def run(self, env: SearchEnvironment, context: Dict):
        candidates = sorted(env.candidate_space["config_hash"].tolist())
        for chash in candidates:
            if env.is_done():
                break
            env.evaluate(chash)


class GaussianProcessBO(BaseStrategy):
    def __init__(self):
        super().__init__("GaussianProcessBO")
        
    def run(self, env: SearchEnvironment, context: Dict):
        candidates = env.candidate_space["config_hash"].tolist()
        feat_dict = context["config_features"]
        
        np.random.shuffle(candidates)
        initial = candidates[:2]
        for chash in initial:
            if not env.is_done():
                env.evaluate(chash)
                
        while not env.is_done():
            history = env.history
            X_train = np.array([feat_dict[h[0]] for h in history])
            y_train = np.array([h[1] for h in history])
            
            scaler = StandardScaler()
            if len(X_train) > 1:
                X_train_scaled = scaler.fit_transform(X_train)
            else:
                X_train_scaled = X_train
                scaler.fit(X_train)
                
            kernel = C(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=2.5)
            gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-2, n_restarts_optimizer=3, random_state=42)
            
            y_mean, y_std = y_train.mean(), y_train.std() + 1e-6
            y_train_scaled = (y_train - y_mean) / y_std
            
            gp.fit(X_train_scaled, y_train_scaled)
            
            unseen = [c for c in candidates if c not in [h[0] for h in history]]
            if not unseen:
                break
                
            X_test = np.array([feat_dict[c] for c in unseen])
            X_test_scaled = scaler.transform(X_test)
            
            mu, sigma = gp.predict(X_test_scaled, return_std=True)
            ucb = mu + 2.0 * sigma
            
            best_idx = np.argmax(ucb)
            env.evaluate(unseen[best_idx])


class ConfigOnlyBO(BaseStrategy):
    def __init__(self, epsilon: float = 0.1):
        super().__init__(f"ConfigOnlyBO_eps_{epsilon}")
        self.epsilon = epsilon
        
    def run(self, env: SearchEnvironment, context: Dict):
        candidates = env.candidate_space["config_hash"].tolist()
        feat_dict = context["config_features"]
        
        prior_X = context["prior_X_config"]
        prior_y = context["prior_y"]
        
        np.random.shuffle(candidates)
        if not env.is_done():
            env.evaluate(candidates[0])
            
        while not env.is_done():
            history = env.history
            X_hist = np.array([feat_dict[h[0]] for h in history])
            y_hist = np.array([h[1] for h in history])
            
            if prior_X is not None and len(prior_X) > 0:
                X_train = np.vstack([prior_X, X_hist])
                y_train = np.concatenate([prior_y, y_hist])
            else:
                X_train, y_train = X_hist, y_hist
                
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            
            lgbm = get_lgbm_model()
            lgbm.fit(X_train_scaled, y_train)
            
            unseen = [c for c in candidates if c not in [h[0] for h in history]]
            if not unseen:
                break
                
            if np.random.rand() < self.epsilon:
                next_hash = np.random.choice(unseen)
            else:
                X_test = np.array([feat_dict[c] for c in unseen])
                X_test_scaled = scaler.transform(X_test)
                preds = lgbm.predict(X_test_scaled)
                best_idx = np.argmax(preds)
                next_hash = unseen[best_idx]
                
            env.evaluate(next_hash)


class NeuralBO(BaseStrategy):
    def __init__(self, beta: float):
        super().__init__(f"NeuralBO_beta_{beta}")
        self.beta = beta
        
    def run(self, env: SearchEnvironment, context: Dict):
        candidates = env.candidate_space["config_hash"].tolist()
        ast_features = context["ast_features"]
        
        # Start with fresh copy of pretrained model
        model = copy.deepcopy(context["pretrained_neural_model"])
        optimizer = optim.Adam(model.parameters(), lr=1e-4)
        criterion = nn.GaussianNLLLoss()
        
        np.random.shuffle(candidates)
        initial = candidates[:2]
        for chash in initial:
            if not env.is_done():
                env.evaluate(chash)
                
        while not env.is_done():
            # Finetune on history
            history = env.history
            
            model.train()
            # 5 epochs of finetuning
            if len(history) > 0:
                h_ast = torch.from_numpy(np.stack([ast_features[h[0]]["ast_seq"] for h in history])).long()
                h_cfg = torch.from_numpy(np.stack([ast_features[h[0]]["config"] for h in history])).float()
                h_y = torch.tensor([h[1] for h in history], dtype=torch.float32)
                
                for _ in range(5):
                    optimizer.zero_grad()
                    mu, log_var = model(h_ast, h_cfg)
                    var = torch.exp(log_var) + 1e-6
                    loss = criterion(mu, h_y, var)
                    loss.backward()
                    optimizer.step()
                    
            unseen = [c for c in candidates if c not in [h[0] for h in history]]
            if not unseen:
                break
                
            model.eval()
            with torch.no_grad():
                ast_seqs = torch.from_numpy(np.stack([ast_features[c]["ast_seq"] for c in unseen])).long()
                configs = torch.from_numpy(np.stack([ast_features[c]["config"] for c in unseen])).float()
                
                dataset = TensorDataset(ast_seqs, configs)
                loader = DataLoader(dataset, batch_size=256, shuffle=False)
                
                mu_list, log_var_list = [], []
                for batch_ast, batch_cfg in loader:
                    mu, log_var = model(batch_ast, batch_cfg)
                    mu_list.append(mu)
                    log_var_list.append(log_var)
                    
                all_mu = torch.cat(mu_list).numpy()
                all_sigma = np.exp(0.5 * torch.cat(log_var_list).numpy())
                
                ucb = all_mu + self.beta * all_sigma

            best_idx = np.argmax(ucb)
            env.evaluate(unseen[best_idx])


class RobustAcquisitionBO(BaseStrategy):
    """
    NeuralBO's UCB, penalized by how much a config's predicted mean towers over
    its grid neighbours (BUILD_AlphaScout.md Phase 5). lam=0 recovers plain
    NeuralBO exactly, which is the ablation the build guide asks for.
    """

    def __init__(self, beta: float, lam: float):
        super().__init__(f"RobustAcquisitionBO_beta_{beta}_lam_{lam}")
        self.beta = beta
        self.lam = lam

    def run(self, env: SearchEnvironment, context: Dict):
        candidates = env.candidate_space["config_hash"].tolist()
        ast_features = context["ast_features"]
        neighbor_map = context["neighbor_map"]

        model = copy.deepcopy(context["pretrained_neural_model"])
        optimizer = optim.Adam(model.parameters(), lr=1e-4)
        criterion = nn.GaussianNLLLoss()

        np.random.shuffle(candidates)
        initial = candidates[:2]
        for chash in initial:
            if not env.is_done():
                env.evaluate(chash)

        while not env.is_done():
            history = env.history

            model.train()
            if len(history) > 0:
                h_ast = torch.from_numpy(np.stack([ast_features[h[0]]["ast_seq"] for h in history])).long()
                h_cfg = torch.from_numpy(np.stack([ast_features[h[0]]["config"] for h in history])).float()
                h_y = torch.tensor([h[1] for h in history], dtype=torch.float32)

                for _ in range(5):
                    optimizer.zero_grad()
                    mu, log_var = model(h_ast, h_cfg)
                    var = torch.exp(log_var) + 1e-6
                    loss = criterion(mu, h_y, var)
                    loss.backward()
                    optimizer.step()

            unseen = [c for c in candidates if c not in [h[0] for h in history]]
            if not unseen:
                break

            # Predict over the FULL candidate space, not just `unseen` -- the
            # spike penalty needs predicted means for neighbours too, some of
            # which may already be in `history`.
            model.eval()
            with torch.no_grad():
                ast_seqs = torch.from_numpy(np.stack([ast_features[c]["ast_seq"] for c in candidates])).long()
                configs = torch.from_numpy(np.stack([ast_features[c]["config"] for c in candidates])).float()

                dataset = TensorDataset(ast_seqs, configs)
                loader = DataLoader(dataset, batch_size=256, shuffle=False)

                mu_list, log_var_list = [], []
                for batch_ast, batch_cfg in loader:
                    mu, log_var = model(batch_ast, batch_cfg)
                    mu_list.append(mu)
                    log_var_list.append(log_var)

                all_mu = torch.cat(mu_list).numpy()
                all_sigma = np.exp(0.5 * torch.cat(log_var_list).numpy())

            mu_map = dict(zip(candidates, all_mu))
            sigma_map = dict(zip(candidates, all_sigma))

            scores = robust_acquisition_scores(
                unseen, mu_map, sigma_map, neighbor_map, self.beta, self.lam
            )
            best_c = max(scores, key=scores.get)
            env.evaluate(best_c)
