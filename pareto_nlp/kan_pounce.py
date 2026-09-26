"""A Chebyshev-KAN surrogate embedded in pounce (non-GP, smooth, closed-form).

Why a KAN here: a spline (B-spline) KAN has knots -> piecewise -> nonsmooth, which
an interior-point NLP solver dislikes (you'd need SOS2/MILP). A *Chebyshev* KAN puts
a GLOBAL smooth univariate basis on each edge, so the whole forward pass is pure
smooth algebra (sums of Chebyshev polynomials + tanh), with analytic derivatives and
a small term count -- arguably easier to embed than a tanh-MLP. We train a tiny
2-layer Chebyshev-KAN on the same reaction, extract its weights, write the forward
pass into Pyomo, and map the front with pounce via epsilon-constraint.
"""
import os, json, numpy as np, torch, torch.nn as nn
import pyomo.environ as pyo
from surrogate import Y_true, S_true, solve_pounce, HERE, POUNCE
from paths import DATA, FIGS
torch.manual_seed(0)

P = 4            # Chebyshev degree per edge
H = 5           # hidden width

# ---- Chebyshev-KAN in torch -------------------------------------------------
def cheb(z, deg):                                  # z in [-1,1] -> [T0..Tdeg]
    Ts = [torch.ones_like(z), z]
    for p in range(2, deg + 1):
        Ts.append(2 * z * Ts[-1] - Ts[-2])
    return torch.stack(Ts, -1)                      # (..., deg+1)

class KANLayer(nn.Module):
    def __init__(self, din, dout, deg):
        super().__init__()
        self.deg = deg
        self.W = nn.Parameter(0.1 * torch.randn(dout, din, deg + 1))
    def forward(self, z):                            # z: (N, din) in [-1,1]
        T = cheb(z, self.deg)                        # (N, din, deg+1)
        return torch.einsum("odp,ndp->no", self.W, T)

class KAN(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = KANLayer(2, H, P)
        self.l2 = KANLayer(H, 2, P)
    def forward(self, x):                            # x in [0,1]^2 -> (S,Y)
        z = 2 * x - 1
        h = torch.tanh(self.l1(z))                   # keep in (-1,1) for layer 2
        return self.l2(h)

# ---- train on dense ground truth (accuracy, not data-efficiency, is the point)
Xd = torch.rand(600, 2)
Yd = torch.tensor(np.column_stack([S_true(Xd.numpy()), Y_true(Xd.numpy())]), dtype=torch.float32)
net = KAN(); opt = torch.optim.Adam(net.parameters(), lr=5e-3)
for it in range(4000):
    opt.zero_grad(); loss = ((net(Xd) - Yd) ** 2).mean(); loss.backward(); opt.step()
print(f"[train] final MSE={loss.item():.2e}")

# ---- extract weights; numpy forward for validation + Pyomo embedding --------
W1 = net.l1.W.detach().numpy(); W2 = net.l2.W.detach().numpy()
def cheb_np(z, deg):
    Ts = [np.ones_like(z), z]
    for p in range(2, deg + 1): Ts.append(2 * z * Ts[-1] - Ts[-2])
    return Ts
def kan_np(x):
    z = 2 * np.asarray(x) - 1
    T = cheb_np(z, P)                                    # list of (2,)
    h = np.tanh(np.array([sum(W1[o, j, p] * T[p][j] for j in range(2) for p in range(P + 1))
                          for o in range(H)]))
    Th = cheb_np(h, P)
    out = np.array([sum(W2[o, j, p] * Th[p][j] for j in range(H) for p in range(P + 1))
                    for o in range(2)])
    return out                                            # (S,Y)
err = np.max(np.abs([kan_np(x) for x in Xd.numpy()[:200]] - net(Xd[:200]).detach().numpy()))
assert err < 1e-4, err
print(f"[validate] numpy-vs-torch KAN max err={err:.1e}")

# ---- Pyomo embedding of the KAN forward pass --------------------------------
def cheb_pyo(z, deg):
    Ts = [1.0, z]
    for p in range(2, deg + 1): Ts.append(2 * z * Ts[-1] - Ts[-2])
    return Ts
def kan_expr(m):                                    # pounce 0.8.0 supports the tanh
    z = [2 * m.x1 - 1, 2 * m.x2 - 1]                # opcode natively (o37)
    T = [cheb_pyo(z[j], P) for j in range(2)]
    h = [pyo.tanh(sum(W1[o, j, p] * T[j][p] for j in range(2) for p in range(P + 1)))
         for o in range(H)]
    Th = [cheb_pyo(h[o], P) for o in range(H)]
    S = sum(W2[0, o, p] * Th[o][p] for o in range(H) for p in range(P + 1))
    Y = sum(W2[1, o, p] * Th[o][p] for o in range(H) for p in range(P + 1))
    return S, Y

# ---- epsilon-constraint front mapping through pounce ------------------------
def build(eps, x0):
    m = pyo.ConcreteModel()
    x0 = np.clip(x0, 1e-6, 1 - 1e-6)
    m.x1 = pyo.Var(bounds=(0, 1), initialize=float(x0[0]))
    m.x2 = pyo.Var(bounds=(0, 1), initialize=float(x0[1]))
    S, Y = kan_expr(m)
    m.obj = pyo.Objective(expr=Y, sense=pyo.maximize)
    m.con = pyo.Constraint(expr=S >= eps)
    # stash a python evaluator so solve_pounce's mu() isn't used here
    return m

front, x0 = [], np.array([0.5, 0.5])
for j, eps in enumerate(np.linspace(0.05, 0.9, 16)):
    m = build(eps, x0)
    stub = os.path.join(HERE, "runs", f"kan_{j:02d}")
    m.write(stub + ".nl", format="nl", io_options={"symbolic_solver_labels": True})
    import subprocess
    cols = [l.strip() for l in open(stub + ".col")]
    subprocess.run([POUNCE, stub + ".nl", stub + ".sol", "--json-output", stub + ".json",
                    "--json-detail", "summary", "tol=1e-8"], capture_output=True, text=True)
    sol = json.load(open(stub + ".json"))["solution"]
    if "x" not in sol:
        print(f"[kan ] eps={eps:.2f} infeasible (achievable-S limit)"); continue
    xm = dict(zip(cols, sol["x"])); x = np.array([xm["x1"], xm["x2"]])
    S, Y = kan_np(x); front.append((float(S), float(Y)))
    x0 = x
front = sorted(front)
print(f"[kan ] {len(front)} eps-constraint points via pounce on the KAN surrogate")
json.dump(dict(kan_front=front), open(os.path.join(DATA, "results_kan.json"), "w"), indent=2)

# ---- plot ---------------------------------------------------------------------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
gx = np.linspace(0, 1, 121); G = np.array([[a, b] for a in gx for b in gx])
KV = np.array([kan_np(x) for x in G]); pts = KV
nd = np.ones(len(pts), bool)
for i in range(len(pts)):
    nd[i] = not np.any(np.all(pts >= pts[i], 1) & np.any(pts > pts[i], 1))
tf = pts[nd]; tf = tf[np.argsort(tf[:, 0])]
fr = np.array(front)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(tf[:, 0], tf[:, 1], "-", color="0.75", lw=6, alpha=.6, label="KAN surrogate front")
ax.scatter(fr[:, 0], fr[:, 1], s=60, c="#e08214", ec="w", lw=.8, zorder=3,
           label=f"$\\epsilon$-constraint via pounce ({len(fr)} pts)")
ax.set_xlabel("selectivity $\\hat S$ (Chebyshev-KAN)")
ax.set_ylabel("yield $\\hat Y$ (Chebyshev-KAN)")
ax.set_title("Front mapping on a Chebyshev-KAN surrogate (pounce)")
ax.legend(frameon=False, fontsize=9); ax.grid(alpha=.25); fig.tight_layout()
fig.savefig(os.path.join(FIGS, "kan_front.png"), dpi=150)
print("wrote kan_front.png")
