"""Verbatim class Fast and function state13 from frozen kjrs13_zero_shot.py. No top-level CLI executes."""
import numpy as np

class Fast:
    """Same network as sb3_safe.Policy, with the convolutions written as matrix products (float64)."""
    def __init__(self, sd):
        g = lambda k: np.asarray(sd[k], dtype=np.float64); p = 'features_extractor.'
        self.cw = [g(p + f'cnn.{i}.weight') for i in (0, 2, 4)]; self.cb = [g(p + f'cnn.{i}.bias') for i in (0, 2, 4)]
        self.cm = [w.reshape(w.shape[0], -1).T.copy() for w in self.cw]; self.st = (4, 2, 1)
        self.lw, self.lb = g(p + 'linear.0.weight'), g(p + 'linear.0.bias')
        self.pw = [g(f'mlp_extractor.policy_net.{i}.weight') for i in (0, 2)]; self.pb = [g(f'mlp_extractor.policy_net.{i}.bias') for i in (0, 2)]
        self.aw, self.ab = g('action_net.weight'), g('action_net.bias')
    def logits(self, obs):
        x = np.asarray(obs, dtype=np.float64)
        for w, m, b, s in zip(self.cw, self.cm, self.cb, self.st):
            k = w.shape[2]
            win = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(1, 2))[:, ::s, ::s]        # (C, H', W', k, k)
            hh, ww = win.shape[1], win.shape[2]
            cols = win.transpose(1, 2, 0, 3, 4).reshape(hh * ww, -1)                                     # (H'W', C k k)
            x = np.maximum(cols @ m + b, 0).T.reshape(w.shape[0], hh, ww)
        f = np.maximum(self.lw @ x.reshape(-1) + self.lb, 0)
        for w, b in zip(self.pw, self.pb): f = np.tanh(w @ f + b)
        return self.aw @ f + self.ab

def state13(wmap32, max_w, pos, visited, repeats):
    weight_layer = np.where(wmap32 > 0, wmap32 / max_w, 0.0)
    drone = np.zeros(wmap32.shape, dtype=np.float32); drone[pos] = 1.0
    rep = np.zeros(wmap32.shape, dtype=np.float32); rep[visited] = np.tanh(repeats / 20.0).astype(np.float32)
    return np.stack([drone, rep, weight_layer], axis=0).astype(np.float32)
