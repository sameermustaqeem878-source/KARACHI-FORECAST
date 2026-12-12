"""Deep learning family: one multi-output LSTM (PyTorch) for all targets.
Input = the last 24 hourly feature vectors, output = the CHANGE over the next 24 h of every
target (the current value is added back, same idea as in classical.py)."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.features import BASE_COLS

SEQ = 24
LSTM_FEATURES = BASE_COLS + ["hour_sin", "hour_cos", "month_sin", "month_cos"]


def _build_net(n_in, n_out, hidden):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
            self.head = nn.Linear(hidden, n_out)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    return Net()


def fit_lstm(all_df, train_rows, targets, epochs=40, hidden=64, seed=0):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    feats = [c for c in LSTM_FEATURES if c in all_df.columns]
    y_cols = [f"target_{t}" for t in targets]

    medians = all_df.loc[train_rows, feats].median()
    x_scaler = StandardScaler().fit(all_df.loc[train_rows, feats].fillna(medians).values)
    delta_all = all_df[y_cols].values - all_df[list(targets)].values       # 24 h change
    delta_train = delta_all[all_df.index.get_indexer(train_rows)]
    y_scaler = StandardScaler().fit(delta_train)

    X = x_scaler.transform(all_df[feats].fillna(medians).values)
    pos = all_df.index.get_indexer(train_rows)
    pos = pos[pos >= SEQ - 1]
    Xw = np.stack([X[p - SEQ + 1: p + 1] for p in pos]).astype("float32")
    Y = y_scaler.transform(delta_all[pos]).astype("float32")

    net = _build_net(len(feats), len(targets), hidden)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    Xt, Yt = torch.tensor(Xw), torch.tensor(Y)
    n = len(Xt)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            loss = loss_fn(net(Xt[idx]), Yt[idx])
            loss.backward()
            opt.step()

    return {"family": "lstm", "features": feats, "targets": list(targets), "hidden": hidden,
            "medians": medians, "x_scaler": x_scaler, "y_scaler": y_scaler,
            "state": {k: v.cpu() for k, v in net.state_dict().items()}}


def predict_bundle(bundle, all_df, rows):
    """Returns the 24 h-ahead VALUE (current value + predicted change) for `rows`."""
    import torch

    net = _build_net(len(bundle["features"]), len(bundle["targets"]), bundle["hidden"])
    net.load_state_dict(bundle["state"])
    net.eval()
    X = bundle["x_scaler"].transform(all_df[bundle["features"]].fillna(bundle["medians"]).values)
    pos = all_df.index.get_indexer(rows)
    out = np.full((len(rows), len(bundle["targets"])), np.nan)
    ok = pos >= SEQ - 1
    if ok.any():
        Xw = np.stack([X[p - SEQ + 1: p + 1] for p in pos[ok]]).astype("float32")
        with torch.no_grad():
            pred = net(torch.tensor(Xw)).numpy()
        current = all_df.loc[rows, bundle["targets"]].values
        out[ok] = bundle["y_scaler"].inverse_transform(pred) + current[ok]
    return pd.DataFrame(out, index=rows, columns=bundle["targets"])