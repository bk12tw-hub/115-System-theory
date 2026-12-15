"""Option B: RL with redispatch on bus36-MO-v0 (OUTSIDE the group's 208-topology-action rule).

Factored action = (topology t, redispatch r), played as A[t] + RDX(r):
  t in 0..208  : the 209 AsprinChina actions of b36 (0 = do nothing)
  r = 0        : no redispatch
  r = 1..len(RD): single-generator redispatch (sweep.RD: each dispatchable gen +-full / +-half ramp)
  r = NR-2, NR-1: rdopt (coordinated move of the 10 dispatchable gens, full / half ramp, built for A[t] at the current state)
Policy = one MLP (b36.mlp, 512x512) whose output is split into the two heads; log pi(a) = log pi(t) + log pi(r).
Control loop = sweep.py's (agent only when max rho >= THR; otherwise the saferec reconnect/revert heuristic).

Stepping stone: the redispatch expert (= sweep 'expert,saferec,redisp,rdopt' restricted to this factored space):
  simulate the 209 topologies; if the best keeps max rho < 1 play it (r = 0); otherwise also simulate every redispatch
  alone and on top of the 5 best topologies, play the argmin.

usage (run from ~/b36/sweep):
  python ppo_rd.py collect N_PROC                      -> results/rl/data.npz   (expert labels on the 460 train chronics)
  python ppo_rd.py bc SEED                             -> results/rl/bc_s{SEED}.pt
  python ppo_rd.py ppo SEED N_WORKERS TOTAL INIT       -> results/rl/ppo_s{SEED}/ckpt.pt, snap_<steps>.pt (resumable)
Evaluation goes through sweep.py with option rl=K:PATH (see sweep.py).
"""
import os, sys, json, time, zlib, warnings
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from multiprocessing import Pool

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sweep  # noqa: E402  (also imports b36)
b36 = sweep.b36

THR = float(os.environ.get("B36_THR", "0.85"))
SPEC = f"expert,thr={THR},saferec,recocand,redisp,rdopt"
NTRAIN = int(os.environ.get("B36_NTRAIN", "0")) or None   # bus118: use a fixed random subset of NTRAIN train chronics
def train_names():
    names = json.load(open(sweep.SPLIT))["train"]
    if NTRAIN and NTRAIN < len(names):                  # spread over the whole year, fixed rng
        names = [names[i] for i in sorted(np.random.default_rng(0).choice(len(names), NTRAIN, replace=False))]
    return names
OUT = os.path.join(HERE, "results", "rl")
GAMMA, LAM, CLIP, ENT = 0.99, 0.95, 0.2, 0.001
ROLL, EPOCHS, MB = 512, 4, 512
LR_A, LR_C = 3e-5, 3e-4
CRITIC_WARMUP, SNAP_EVERY, TARGET_KL = 50_000, 250_000, 0.02


def nT():
    return len(sweep.A)


def nR():
    return 1 + len(sweep.RD) + 2


def rdx(o, t, r):
    """Redispatch part of factored action (t, r) at observation o (an Action, or None for r = 0)."""
    if r == 0:
        return None
    if r <= len(sweep.RD):
        return sweep.RD[r - 1]
    opts = sweep.rd_opt(o, sweep.A[t])
    k = r - 1 - len(sweep.RD)
    return opts[k] if k < len(opts) else None


def play(o, t, r):
    x = rdx(o, t, r)
    return sweep.A[t] if x is None else sweep.A[t] + x


def expert(o):
    """Redispatch expert in the factored space. Returns (t, r, topo soft target over 209 or None)."""
    R = sweep.score(o, sweep.A)
    if not np.isfinite(R).any():
        return 0, 0, None
    tb = int(np.argmin(R)); br = float(R[tb])
    if br < 1.0:
        Rf = np.where(np.isfinite(R), R, 10.0)
        T = (Rf <= br + 0.01).astype(np.float32)
        return tb, 0, T / T.sum()
    top = [int(i) for i in np.argsort(R)[:5] if np.isfinite(R[i])]
    opts = sweep.rd_opt(o, sweep.A[tb])
    best = (br, tb, 0)
    for r in range(1, nR()):
        if r <= len(sweep.RD):
            x = sweep.RD[r - 1]
        else:
            k = r - 1 - len(sweep.RD)
            if k >= len(opts):
                continue
            x = opts[k]
        for t in [0] + top:
            a = x if t == 0 else sweep.A[t] + x
            so, _, sd, si = o.simulate(a)
            if sd or si.get("is_illegal") or si.get("exception"):
                continue
            v = float(so.rho.max())
            if v < best[0]:
                best = (v, t, r)
    return best[1], best[2], None


def heuristic(o, env, queue):
    """sweep's saferec reconnect/revert queue. Returns (action, queue)."""
    if not queue:
        queue = b36.reco_and_revert_actions(o, env)
    while queue:
        cand = queue.pop(0)
        so, _, sd, si = o.simulate(cand)
        if sd or si.get("is_illegal") or si.get("exception") or so.rho.max() >= THR:
            continue
        return cand, queue
    return env.action_space({}), queue


# ------------------------------------------------------------------------------------------------ collect (BC data)
def _winit():
    warnings.filterwarnings("ignore")
    sweep.init(SPEC)


def collect_one(name):
    sid = sweep.select(name); env = sweep.ENV
    env.set_id(sid); env.seed(zlib.crc32(name.encode()) % (2**31)); o = env.reset()
    X, Tt, Tr, Ts = [], [], [], []
    queue, done, steps = [], False, 0
    while not done:
        if o.rho.max() >= THR:
            queue = []
            t, r, soft = expert(o)
            X.append(b36.feat(o)); Tt.append(t); Tr.append(r)
            Ts.append(soft if soft is not None else np.eye(nT(), dtype=np.float32)[t])
            act = play(o, t, r)
        else:
            act, queue = heuristic(o, env, queue)
        o, _, done, _ = env.step(act); steps += int(not done)
    return name, steps / env.chronics_handler.max_timestep(), np.array(X, np.float32), np.array(Tt), np.array(Tr), np.array(Ts, np.float32)


def collect(n):
    os.makedirs(OUT, exist_ok=True)
    names = train_names()
    X, Tt, Tr, Ts, ch, surv = [], [], [], [], [], []
    with Pool(n, initializer=_winit) as p:
        for name, s, x, t, r, ts in p.imap_unordered(collect_one, names):
            X.append(x); Tt.append(t); Tr.append(r); Ts.append(ts); ch += [name] * len(x); surv.append(s)
            print(f"[collect] {name} surv={s:.3f} decisions={len(x)} redisp={int((r > 0).sum())}", flush=True)
    np.savez_compressed(f"{OUT}/data.npz", X=np.concatenate(X), Tt=np.concatenate(Tt), Tr=np.concatenate(Tr),
                        Ts=np.concatenate(Ts), ch=np.array(ch))
    print(json.dumps(dict(n=int(sum(len(x) for x in X)), train_expert_survival=float(np.mean(surv)))), flush=True)


# ---------------------------------------------------------------------------------------------------------- BC
def bc(seed):
    import torch as th, torch.nn.functional as F
    th.manual_seed(seed); th.set_num_threads(8)
    sweep.init(SPEC)
    d = np.load(f"{OUT}/data.npz")
    X, Tt, Tr, Ts, ch = d["X"], d["Tt"], d["Tr"], d["Ts"], d["ch"]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = np.clip((X - mu) / sd, -10, 10).astype(np.float32)
    rng = np.random.default_rng(seed)
    uch = np.unique(ch); va = np.isin(ch, rng.choice(uch, len(uch) // 5, replace=False)); tr = np.where(~va)[0]
    NT, NR = nT(), nR()
    net = b36.mlp(X.shape[1], NT + NR)
    o = th.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, Tst, Trt = th.tensor(Xn), th.tensor(Ts), th.tensor(Tr, dtype=th.long)
    w = th.tensor(np.bincount(Tr, minlength=NR) + 1.0, dtype=th.float32); w = (w.sum() / w) ** 0.5; w = w / w.mean()
    best = (-1, None, -1)
    for ep in range(60):
        net.train(); rng.shuffle(tr)
        for b in range(0, len(tr), 256):
            i = tr[b:b + 256]; z = net(Xt[i])
            loss = -(Tst[i] * F.log_softmax(z[:, :NT], 1)).sum(1).mean() + F.cross_entropy(z[:, NT:], Trt[i], weight=w)
            o.zero_grad(); loss.backward(); o.step()
        net.eval()
        with th.no_grad():
            z = net(Xt[va])
        t1 = float((Ts[va][np.arange(va.sum()), z[:, :NT].argmax(1).numpy()] > 0).mean())
        r1 = float((z[:, NT:].argmax(1).numpy() == Tr[va]).mean())
        m = t1 + r1
        print(json.dumps(dict(epoch=ep, topo_top1=round(t1, 3), rd_top1=round(r1, 3))), flush=True)
        if m > best[0]:
            best = (m, {k: v.clone() for k, v in net.state_dict().items()}, ep)
    net.load_state_dict(best[1])
    th.save(dict(state=net.state_dict(), mu=mu, sd=sd, nT=NT, nR=NR), f"{OUT}/bc_s{seed}.pt")
    print("saved", f"{OUT}/bc_s{seed}.pt", "best epoch", best[2], flush=True)


class RLNet:
    """Two-head policy for sweep.py (option rl=K:PATH)."""
    def __init__(self, path):
        import torch as th
        th.set_num_threads(1); self.th = th
        ck = th.load(path, weights_only=False)
        self.nT, self.nR = ck["nT"], ck["nR"]
        self.net = b36.mlp(len(ck["mu"]), self.nT + self.nR); self.net.load_state_dict(ck["state"]); self.net.eval()
        self.mu, self.sd = ck["mu"], ck["sd"]

    def logits(self, o):
        x = np.clip((b36.feat(o) - self.mu) / self.sd, -10, 10).astype(np.float32)
        with self.th.no_grad():
            z = self.net(self.th.tensor(x)[None])[0].numpy()
        return z[:self.nT], z[self.nT:]


# --------------------------------------------------------------------------------------------------------- PPO
W = {}


def critic(dim):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(dim, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1))


def pinit(seed, mu, sd):
    import torch as th
    th.set_num_threads(1)
    _winit()
    W.update(env=sweep.ENV, rng=np.random.default_rng(seed * 1000 + os.getpid()), mu=mu, sd=sd, obs=None, queue=[],
             names=train_names(), ep=0, actor=b36.mlp(len(mu), nT() + nR()))


def _x(o):
    return np.clip((b36.feat(o) - W["mu"]) / W["sd"], -10, 10).astype(np.float32)


def _advance(o, done):
    n = 0
    while not done and o.rho.max() < THR:
        act, W["queue"] = heuristic(o, W["env"], W["queue"])
        o, _, done, _ = W["env"].step(act); n += int(not done)
    return o, done, n


def _reset():
    rng = W["rng"]
    while True:
        name = str(rng.choice(W["names"]))
        sid = sweep.select(name); W["env"] = env = sweep.ENV
        env.set_id(sid); env.seed(int(rng.integers(2**31))); o = env.reset()
        start = int(rng.integers(0, 28)) * 288
        if start:
            try:
                env.fast_forward_chronics(start); o = env.get_obs()
            except Exception:
                continue
        W["queue"] = []; W["ep"] = 0
        o, done, n = _advance(o, False); W["ep"] += n
        if not done:
            return o


def rollout(state):
    import torch as th
    W["actor"].load_state_dict(state); actor, env, NT = W["actor"], W["env"], nT()
    X, AT, AR, LP, R, D, T, Xn, eps = [], [], [], [], [], [], [], [], []
    o = W["obs"] or _reset()
    for _ in range(ROLL):
        x = _x(o)
        with th.no_grad():
            z = actor(th.tensor(x)[None])[0]
        pt, pr = th.distributions.Categorical(logits=z[:NT]), th.distributions.Categorical(logits=z[NT:])
        t, r = int(pt.sample()), int(pr.sample())
        lp = float(pt.log_prob(th.tensor(t)) + pr.log_prob(th.tensor(r)))
        W["queue"] = []
        o, _, done, _ = env.step(play(o, t, r))
        n = int(not done)
        o, done, k = _advance(o, done); n += k; W["ep"] += n
        trunc = done and env.nb_time_step >= env.chronics_handler.max_timestep() - 1
        X.append(x); AT.append(t); AR.append(r); LP.append(lp); R.append(n / 100.0)
        D.append(bool(done and not trunc)); T.append(bool(trunc)); Xn.append(_x(o))
        if done:
            eps.append(W["ep"]); o = _reset()
    W["obs"] = o
    return dict(X=np.array(X), AT=np.array(AT), AR=np.array(AR), LP=np.array(LP, np.float32), R=np.array(R, np.float32),
                D=np.array(D), T=np.array(T), Xn=np.array(Xn), eps=eps)


def ppo(seed, nw, total, init):
    import torch as th, torch.nn.functional as F
    th.manual_seed(seed); th.set_num_threads(2)
    sweep.init(SPEC); NT = nT()
    d = f"{OUT}/ppo_s{seed}"; os.makedirs(d, exist_ok=True)
    bcck = th.load(f"{OUT}/{init}.pt", weights_only=False)
    mu, sd = bcck["mu"], bcck["sd"]
    actor, crit = b36.mlp(len(mu), NT + nR()), critic(len(mu))
    actor.load_state_dict(bcck["state"])
    oa = th.optim.Adam(actor.parameters(), lr=LR_A); oc = th.optim.Adam(crit.parameters(), lr=LR_C)
    step, it, log = 0, 0, []
    ck = f"{d}/ckpt.pt"
    if os.path.exists(ck):
        c = th.load(ck, weights_only=False)
        actor.load_state_dict(c["actor"]); crit.load_state_dict(c["critic"]); oa.load_state_dict(c["oa"]); oc.load_state_dict(c["oc"])
        step, it, log = c["step"], c["it"], c["log"]; print(f"resumed at {step}", flush=True)
    t0, s0 = time.time(), step
    with Pool(nw, initializer=pinit, initargs=(seed, mu, sd)) as pool:
        while step < total:
            st = {k: v.clone() for k, v in actor.state_dict().items()}
            parts = pool.map(rollout, [st] * nw)
            Xs, ATs, ARs, LPs, ADV, RET = [], [], [], [], [], []
            for p in parts:
                with th.no_grad():
                    v = crit(th.tensor(p["X"]))[:, 0].numpy(); vn = crit(th.tensor(p["Xn"]))[:, 0].numpy()
                adv = np.zeros(len(v), np.float32); g = 0.0
                for i in reversed(range(len(v))):
                    end = p["D"][i] or p["T"][i]
                    delta = p["R"][i] + GAMMA * (0.0 if p["D"][i] else vn[i]) - v[i]
                    g = delta + GAMMA * LAM * (0.0 if end else g); adv[i] = g
                Xs.append(p["X"]); ATs.append(p["AT"]); ARs.append(p["AR"]); LPs.append(p["LP"]); ADV.append(adv); RET.append(adv + v)
            X = th.tensor(np.concatenate(Xs)); At = th.tensor(np.concatenate(ATs)); Ar = th.tensor(np.concatenate(ARs))
            LP0 = th.tensor(np.concatenate(LPs)); adv = np.concatenate(ADV); ret = th.tensor(np.concatenate(RET))
            advn = th.tensor((adv - adv.mean()) / (adv.std() + 1e-8))
            n = len(X); warm = step < CRITIC_WARMUP; kls = []
            for _ in range(EPOCHS):
                perm = np.random.permutation(n)
                for b in range(0, n, MB):
                    i = perm[b:b + MB]
                    vl = F.mse_loss(crit(X[i])[:, 0], ret[i])
                    oc.zero_grad(); vl.backward(); th.nn.utils.clip_grad_norm_(crit.parameters(), 1.0); oc.step()
                    if warm:
                        continue
                    z = actor(X[i])
                    dt, dr = th.distributions.Categorical(logits=z[:, :NT]), th.distributions.Categorical(logits=z[:, NT:])
                    lp = dt.log_prob(At[i]) + dr.log_prob(Ar[i]); ratio = th.exp(lp - LP0[i])
                    pl = -th.min(ratio * advn[i], th.clamp(ratio, 1 - CLIP, 1 + CLIP) * advn[i]).mean() \
                         - ENT * (dt.entropy() + dr.entropy()).mean()
                    oa.zero_grad(); pl.backward(); th.nn.utils.clip_grad_norm_(actor.parameters(), 0.5); oa.step()
                    kls.append(float((LP0[i] - lp).mean()))
                if kls and np.mean(kls[-max(1, n // MB):]) > TARGET_KL:
                    break
            prev = step; step += n; it += 1
            eps = [e for p in parts for e in p["eps"]]
            ar = np.concatenate(ARs)
            rec = dict(step=step, it=it, warm=warm, vloss=float(vl), kl=float(np.mean(kls)) if kls else 0.0,
                       ep_len=float(np.mean(eps)) if eps else None, n_eps=len(eps),
                       mean_r=float(np.concatenate([p["R"] for p in parts]).mean()), rd_frac=float((ar > 0).mean()),
                       sps=round((step - s0) / (time.time() - t0), 1))
            log.append(rec); print(json.dumps(rec), flush=True)
            save = dict(actor=actor.state_dict(), critic=crit.state_dict(), oa=oa.state_dict(), oc=oc.state_dict(),
                        step=step, it=it, log=log)
            th.save(save, ck + ".tmp"); os.replace(ck + ".tmp", ck)
            if step // SNAP_EVERY > prev // SNAP_EVERY or step >= total:
                th.save(dict(state=actor.state_dict(), mu=mu, sd=sd, nT=NT, nR=nR()),
                        f"{d}/snap_{step // SNAP_EVERY * SNAP_EVERY}.pt")
    json.dump(log, open(f"{d}/log.json", "w"))
    print("done", step, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "collect":
        collect(int(sys.argv[2]))
    elif cmd == "bc":
        bc(int(sys.argv[2]))
    elif cmd == "ppo":
        ppo(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
