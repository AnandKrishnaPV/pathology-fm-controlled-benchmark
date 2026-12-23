"""Exact simulation of many attention heads at once (one per seed), used by qvit_repeat_runs.py.

The circuits are those of qsim.Circuit: same gates, same qubit order, same read-out. The trainable angles are shared by
all tokens, so the gates of a circuit are multiplied once per training step into one 2^q x 2^q matrix, which is applied
to all token states in a single matrix product. Circuits (Q, K, V, F) and seeds are batched.

  Sim   : constants for q qubits; run(w, a) -> <Z_k> for a batch of circuits
  Heads : M independent EncoderHeads (qvit.py), one per seed, with a leading model axis on every parameter
Checked against qsim.py and qvit.py in test_qvit_batched.py.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from qsim import Circuit
from qvit import QBlockFn


def _kron(G):
    """(..., k, 2, 2) -> (..., 2^k, 2^k), qubit 0 most significant."""
    out = G[..., 0, :, :]
    for j in range(1, G.shape[-3]):
        g, m = G[..., j, :, :], out.shape[-1]
        out = (out[..., :, None, :, None] * g[..., None, :, None, :]).reshape(*out.shape[:-2], 2 * m, 2 * m)
    return out


def _product(v):
    """(..., k, 2) -> (..., 2^k), qubit 0 most significant."""
    out = v[..., 0, :]
    for j in range(1, v.shape[-2]):
        out = (out[..., :, None] * v[..., j, None, :]).flatten(-2)
    return out


def _rot(theta, phi):
    """RZ(phi) RY(theta): RY acts first, as in qsim.py."""
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
    e = torch.polar(torch.ones_like(phi), phi / 2)
    return torch.stack([e.conj(), e], -1)[..., :, None] * R


class Sim:
    def __init__(self, q, device="cpu", dtype=torch.float32):
        ref = Circuit(q, 1)
        self.q, self.n, self.kl = q, 2 ** q, max(1, q // 2)
        self.nl, self.nr = 2 ** self.kl, 2 ** (q - self.kl)
        self.gather = ref.gather.to(device)
        self.zsign = ref.zsign.to(device, dtype)

    def _left(self, AB, U):
        """(A kron B) U for U: (C, n, n)."""
        C, n, m = U.shape
        X = torch.bmm(AB[0], U.reshape(C, self.nl, self.nr * m)).reshape(C, self.nl, self.nr, m)
        return torch.einsum("cjl,cilm->cijm", AB[1], X).reshape(C, n, m)

    def run(self, w, a):
        """w: trainable angles (C, L, q, 2); a: encoding angles (C, N, q). Returns <Z_k> as (C, N, q)."""
        C, L, q = w.shape[:3]
        v = torch.stack([torch.cos(a / 2), torch.sin(a / 2)], -1)                               # (C, N, q, 2)
        psi = _product(v[..., :self.kl, :])[..., :, None]
        psi = (psi * _product(v[..., self.kl:, :])[..., None, :]).flatten(-2) if q > self.kl else psi[..., 0]
        G, U = _rot(w[..., 0], w[..., 1]), None
        for l in range(L):
            AB = _kron(G[:, l, :self.kl]), _kron(G[:, l, self.kl:])
            U = torch.einsum("cik,cjl->cijkl", *AB).reshape(C, self.n, self.n) if U is None else self._left(AB, U)
            if q > 1:
                U = U[:, self.gather]                                                           # ring of CNOTs
        re, im = torch.bmm(psi, U.real.transpose(1, 2)), torch.bmm(psi, U.imag.transpose(1, 2))
        return (re ** 2 + im ** 2) @ self.zsign


class Heads(nn.Module):
    """M encoder heads trained side by side; model m is an EncoderHead (qvit.py) with its own seed.

    The projection and the classifier are drawn from `seed`, the four maps from `10000 + seed`, so that QViT and its two
    twins share their projection and classifier at a given seed.
    Input: tokens already layer-normalized without the affine map, (M, B, T, d).
    """

    def __init__(self, kind, d, seeds, q=8, L=2, n_classes=9, sim=None):
        super().__init__()
        self.kind, self.q, self.L, self.M = kind, q, L, len(seeds)
        W, b, O, o, core = [], [], [], [], []
        for s in seeds:
            torch.manual_seed(s)
            f, g = nn.Linear(d, q), nn.Linear(q, n_classes)
            W.append(f.weight.data); b.append(f.bias.data); O.append(g.weight.data); o.append(g.bias.data)
            torch.manual_seed(10000 + s)
            core.append([QBlockFn(q, L, kind) for _ in range(4)])
        P = lambda ts: nn.Parameter(torch.stack(ts))
        M = self.M
        self.front_W, self.front_b = P(W), P(b)
        self.ln_w, self.ln_b = nn.Parameter(torch.ones(M, d)), nn.Parameter(torch.zeros(M, d))
        self.tau = nn.Parameter(torch.ones(M))
        self.norm_w, self.norm_b = nn.Parameter(torch.ones(M, q)), nn.Parameter(torch.zeros(M, q))
        self.out_W, self.out_b = P(O), P(o)
        stack = lambda get: P([torch.stack([get(c) for c in cs]) for cs in core])               # (M, 4, ...)
        if kind == "quantum":
            self.w = stack(lambda c: c.c.w.data); self.core_names = ["w"]
        elif kind == "same":
            self.A, self.c = stack(lambda c: c.f.weight.data), stack(lambda c: c.f.bias.data); self.core_names = ["A", "c"]
        else:                                                                                   # "matched"
            self.A1, self.A2, self.c = (stack(lambda c: c.f[0].weight.data), stack(lambda c: c.f[1].weight.data),
                                        stack(lambda c: c.f[1].bias.data)); self.core_names = ["A1", "A2", "c"]
        self.sim, self.off = sim, ""                            # off: letters of the maps whose outputs are set to zero

    def maps(self, z, blocks):
        """Outputs of the maps in `blocks` (slice of Q, K, V, F) for tokens z (M, N, q): (M, nb, N, q)."""
        M, N, q = z.shape
        nb = len(range(4)[blocks])
        on = [c not in self.off for c in "QKVF"[blocks]]
        if not any(on):
            return z.new_zeros(M, nb, N, q)
        if self.kind == "quantum":
            a = math.pi * torch.tanh(z)[:, None].expand(-1, nb, -1, -1)
            y = self.sim.run(self.w[:, blocks].reshape(M * nb, self.L, q, 2), a.reshape(-1, N, q)).reshape(M, nb, N, q)
        elif self.kind == "same":
            y = torch.tanh(z[:, None] @ self.A[:, blocks].transpose(-1, -2) + self.c[:, blocks][:, :, None])
        else:
            h = z[:, None] @ self.A1[:, blocks].transpose(-1, -2) @ self.A2[:, blocks].transpose(-1, -2)
            y = torch.tanh(h + self.c[:, blocks][:, :, None])
        return y if all(on) else y * z.new_tensor(on)[None, :, None, None]

    def front(self, x):
        """Layer-norm scale and shift folded into the projection: W (ln_w * x + ln_b) + b."""
        M, B, T, d = x.shape
        W = self.front_W * self.ln_w[:, None]
        b = self.front_b + (self.front_W @ self.ln_b[..., None])[..., 0]
        return x.reshape(M, B * T, d) @ W.transpose(1, 2) + b[:, None]

    def forward(self, x):
        M, B, T, _ = x.shape
        q = self.q
        z = self.front(x)
        Q, K, V = self.maps(z, slice(0, 3)).reshape(M, 3, B, T, q).unbind(1)
        A = torch.softmax(Q @ K.transpose(-1, -2) * self.tau[:, None, None, None], -1)
        h = z.reshape(M, B, T, q) + A @ V
        h = h + self.maps(h.reshape(M, B * T, q), slice(3, 4)).reshape(M, B, T, q)
        h = F.layer_norm(h, (q,)) * self.norm_w[:, None, None] + self.norm_b[:, None, None]
        return h.mean(2) @ self.out_W.transpose(1, 2) + self.out_b[:, None]

    def core_params(self):
        return [getattr(self, n) for n in self.core_names]

    def load_single(self, sd, m=0):
        """Copy the parameters of an EncoderHead state dict (qvit.py) into model m."""
        with torch.no_grad():
            self.ln_w[m], self.ln_b[m] = sd["front.0.weight"], sd["front.0.bias"]
            self.front_W[m], self.front_b[m] = sd["front.1.weight"], sd["front.1.bias"]
            self.tau[m], self.norm_w[m], self.norm_b[m] = sd["tau"], sd["norm.weight"], sd["norm.bias"]
            self.out_W[m], self.out_b[m] = sd["out.weight"], sd["out.bias"]
            for i, n in enumerate("QKVF"):
                if self.kind == "quantum":
                    self.w[m, i] = sd[f"{n}.c.w"]
                elif self.kind == "same":
                    self.A[m, i], self.c[m, i] = sd[f"{n}.f.weight"], sd[f"{n}.f.bias"]
                else:
                    self.A1[m, i], self.A2[m, i], self.c[m, i] = sd[f"{n}.f.0.weight"], sd[f"{n}.f.1.weight"], sd[f"{n}.f.1.bias"]


def layer_norm_tokens(X):
    """Layer normalization without its affine map, applied once to the stored tokens."""
    return F.layer_norm(X.float(), (X.shape[-1],))
