"""Checks qvit_batched.py against qsim.py and qvit.py on random inputs: read-outs, logits, gradients, and maps switched off."""
import os
import sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qsim import Circuit
from qvit import EncoderHead
from qvit_batched import Heads, Sim, layer_norm_tokens

LIMIT = 1e-5                                            # single precision


def report(name, err):
    print(f"{'ok  ' if err < LIMIT else 'FAIL'} {name}: largest difference {err:.1e}")
    assert err < LIMIT, name


worst = 0.0
for q in (2, 3, 5, 8):
    for L in (1, 2, 3):
        torch.manual_seed(10 * q + L)
        cs, a = [Circuit(q, L) for _ in range(3)], torch.rand(3, 40, q) * 6 - 3
        y = Sim(q).run(torch.stack([c.w.data for c in cs]), a)
        worst = max(worst, max((c(a[i]) - y[i]).abs().max().item() for i, c in enumerate(cs)))
report("read-outs of the circuits", worst)


class Zero(torch.nn.Module):
    def forward(self, z, shots=None):
        return torch.zeros_like(z)


for kind in ("quantum", "matched", "same"):
    d, seeds = 48, (0, 1, 2)
    single = []
    for s in seeds:
        torch.manual_seed(100 + s); single.append(EncoderHead(d, 8, 2, kind))
    H = Heads(kind, d, seeds, sim=Sim(8))
    for m, h in enumerate(single):
        H.load_single(h.state_dict(), m)
    torch.manual_seed(7)
    X, G = torch.randn(3, 6, 17, d), torch.randn(3, 6, 9)
    out, ref = H(layer_norm_tokens(X)), torch.stack([h(X[m]) for m, h in enumerate(single)])
    (out * G).sum().backward(); (ref * G).sum().backward()
    report(f"{kind}: logits", (out - ref).abs().max().item())
    old = {"front_W": lambda h: h.front[1].weight.grad, "front_b": lambda h: h.front[1].bias.grad, "ln_w": lambda h: h.front[0].weight.grad,
           "ln_b": lambda h: h.front[0].bias.grad, "tau": lambda h: h.tau.grad, "norm_w": lambda h: h.norm.weight.grad,
           "norm_b": lambda h: h.norm.bias.grad, "out_W": lambda h: h.out.weight.grad, "out_b": lambda h: h.out.bias.grad}
    maps = lambda get: lambda h: torch.stack([get(getattr(h, n)) for n in "QKVF"])
    old.update({"quantum": {"w": maps(lambda f: f.c.w.grad)}, "same": {"A": maps(lambda f: f.f.weight.grad), "c": maps(lambda f: f.f.bias.grad)},
                "matched": {"A1": maps(lambda f: f.f[0].weight.grad), "A2": maps(lambda f: f.f[1].weight.grad), "c": maps(lambda f: f.f[1].bias.grad)}}[kind])
    assert set(old) == {n for n, _ in H.named_parameters()}
    err = 0.0
    for name, get in old.items():
        g = torch.stack([get(h) for h in single])
        err = max(err, ((getattr(H, name).grad - g).abs().max() / g.abs().max()).item())
    report(f"{kind}: gradients of all parameters (relative)", err)
    err = 0.0
    with torch.no_grad():
        for off in ("QKVF", "QK", "F"):
            H.off = off
            for m, h in enumerate(single):
                keep = {n: getattr(h, n) for n in off}
                for n in off:
                    setattr(h, n, Zero())
                err = max(err, (H(layer_norm_tokens(X))[m] - h(X[m])).abs().max().item())
                for n, k in keep.items():
                    setattr(h, n, k)
    report(f"{kind}: logits with maps switched off", err)
print("OK")
