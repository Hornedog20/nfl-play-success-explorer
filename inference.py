"""NumPy inference for the fitted STAT6387E models. No training occurs here."""
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80)))


def scale(values, spec):
    return (np.asarray(values, dtype=np.float64) - np.asarray(spec['mean'])) / np.asarray(spec['scale'])


def current_vector(bundle, row):
    spec = bundle['current']
    numeric = scale([row[k] for k in spec['numeric']], spec)
    categorical = [float(row[k] == level) for k, levels in zip(spec['categorical'], spec['levels']) for level in levels]
    return np.concatenate([numeric, categorical])


def history_vector(bundle, previous):
    # Exact representation used by the notebook's one-play GRU.
    if previous is None:
        return np.zeros((1, 1, 7), dtype=np.float32)
    spec = bundle['history']
    values = scale([previous[k] for k in spec['numeric']], spec)
    vector = [previous['is_pass'], *values, previous['success'], 1.0]
    return np.asarray(vector, dtype=np.float32).reshape(1, 1, 7)


def linear(x, state, name):
    w = np.asarray(state[name + '.weight'], dtype=np.float32)
    b = np.asarray(state[name + '.bias'], dtype=np.float32)
    return x @ w.T + b


def mlp_probability(current, state):
    x = np.asarray(current, dtype=np.float32)
    x = np.maximum(linear(x, state, 'classifier.0'), 0)
    x = np.maximum(linear(x, state, 'classifier.2'), 0)
    return sigmoid(linear(x, state, 'classifier.4').reshape(-1))


def gru_probability(sequences, current, state):
    x = np.asarray(sequences, dtype=np.float32)
    current = np.asarray(current, dtype=np.float32)
    w_i = np.asarray(state['gru.weight_ih_l0'], dtype=np.float32)
    w_h = np.asarray(state['gru.weight_hh_l0'], dtype=np.float32)
    b_i = np.asarray(state['gru.bias_ih_l0'], dtype=np.float32)
    b_h = np.asarray(state['gru.bias_hh_l0'], dtype=np.float32)
    h = np.zeros((len(x), w_h.shape[1]), dtype=np.float32)
    # PyTorch GRU gate order: reset, update, new.
    # Process zero-padded positions too, as in the trained architecture.
    for t in range(x.shape[1]):
        i_r, i_z, i_n = np.split(x[:, t, :] @ w_i.T + b_i, 3, axis=1)
        h_r, h_z, h_n = np.split(h @ w_h.T + b_h, 3, axis=1)
        r = sigmoid(i_r + h_r)
        z = sigmoid(i_z + h_z)
        n = np.tanh(i_n + r * h_n)
        h = (1 - z) * n + z * h
    combined = np.concatenate([h, current], axis=1)
    hidden = np.maximum(linear(combined, state, 'classifier.0'), 0)
    return sigmoid(linear(hidden, state, 'classifier.2').reshape(-1))


def predict(bundle, current, strength, previous):
    x = current_vector(bundle, current)
    s = scale([strength[k] for k in bundle['strength']['features']], bundle['strength'])
    xs = np.concatenate([x, s]).astype(np.float32).reshape(1, -1)
    log = bundle['logistic']
    base = sigmoid(x @ np.asarray(log['coef']) + log['intercept'])
    seq = history_vector(bundle, previous)
    return {
        'Logistic regression': float(base),
        'MLP + team strength': float(mlp_probability(xs, bundle['mlp'])[0]),
        'GRU + team strength': float(gru_probability(seq, xs, bundle['gru'])[0]),
    }
