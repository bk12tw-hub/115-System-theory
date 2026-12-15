"""bus36-MO-v0 (l2rpn_neurips_2020_track1_small): our bus14 Hybrid (BC/DAgger top-k + simulate + greedy fallback) under
the group's rules (REPORT.md Sec. 21).

Group rules (jcjhang/system-theory final/baseline.md):
  split   : splits/bus36-MO-v0.json (460 train / 58 val / 58 test), opponent seeded per chronic with crc32(name)
  env     : LightSimBackend, MAX_LINE_STATUS_CHANGED = MAX_SUB_CHANGED = 1, built-in WeightedRandomOpponent
  actions : AsprinChina 62 + 146 = 208 change_bus actions (+ do-nothing at index 0 -> 209), rebuilt from
            github.com/Aspirin96/L2RPN_NIPS_2020_a_PPO_Solution submission/actions{62,146}.npy (only the change_bus slice);
            the rebuild reproduces the group's Greedy-208 test run step for step on all 58 chronics
  control : RL2Grid control loop as the group's evaluate.py: max rho >= thr -> agent acts; otherwise the 'reconnect'
            heuristic (reconnect lines, revert substations to bus 1) played as a queue (reco_and_revert_actions copied
            from the group's scripts/evaluate.py)
Agents (agent acts only at max rho >= thr):
  expert      : simulate all 209 actions, play argmin max rho (= the group's 'Expert', gen_bc_data.py)
  bc          : policy argmax, no simulate
  hyb_k       : simulate the policy's top-k, play the best; if its max rho >= FB_RHO (1.0) simulate the rest (fallback)
Commands:
  python b36.py expert THR SUBSET N_PROC             expert eval (validation of the setup)
  python b36.py collect THR N_PROC [ITER]             expert labels on the 460 train chronics (ITER>0: DAgger, the
                                                      states are visited by the iteration-(ITER-1) hybrid, k=1)
  python b36.py train ITER SEED                       BC on data iterations 0..ITER -> results/b36/bc_itITER_sSEED.pt
  python b36.py eval THR SUBSET N_PROC MODEL MODE K   -> results/b36/eval.jsonl (resumable)
  python b36.py summary
"""
import os, sys, json, time, glob, zlib, warnings
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from multiprocessing import Pool

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results/b36")
SPLIT = os.environ.get("B36_SPLIT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "bus36-MO-v0.json"))
ACTFILE = os.environ.get("B36_ACTIONS", os.path.join(HERE, "data", "bus36_asprin208_rl.npy"))
FB_RHO = 1.0
ENV = A = None


def make_env(name):
    import grid2op
    from lightsim2grid import LightSimBackend
    env = grid2op.make(name, backend=LightSimBackend())
    p = env.parameters
    p.MAX_LINE_STATUS_CHANGED = 1
    p.MAX_SUB_CHANGED = 1
    env.change_parameters(p)
    return env


def init():
    global ENV, A
    warnings.filterwarnings("ignore")
    ENV = make_env(json.load(open(SPLIT))["env"])
    A = [ENV.action_space.from_vect(v) for v in np.load(ACTFILE)]


def reco_and_revert_actions(obs, env):
    """Copied from the group's scripts/evaluate.py (RL2Grid's GridOpRecoAndRevertBus, heuristic 'reconnect')."""
    actions = [env.action_space({"set_line_status": [(int(i), 1)]})
               for i in np.where(~obs.line_status & (obs.time_before_cooldown_line == 0))[0]]
    changed = np.array([np.count_nonzero(b > 1) for b in np.split(obs.topo_vect, np.cumsum(obs.sub_info[:-1]))])
    revertable = changed[(obs.time_before_cooldown_sub == 0) & (changed > 0)]
    if revertable.size > 0:
        unique_subs, counts = np.unique(revertable, return_counts=True)
        order = dict(zip(unique_subs, np.argsort(counts)[::-1]))
        idxs = np.where(np.isin(changed, unique_subs))[0]
        idxs = idxs[np.argsort([order[c] for c in changed[idxs]])]
        actions += [env.action_space({"set_bus": {"substations_id": [(int(s), np.ones(obs.sub_info[s], dtype=int))]}})
                    for s in idxs]
    return actions


def feat(o):
    h = o.hour_of_day + o.minute_of_hour / 60
    return np.concatenate([o.rho, o.line_status, o.topo_vect == 2, o.topo_vect == -1, o.load_p / 100, o.gen_p / 100,
                           o.time_before_cooldown_line > 0, o.time_before_cooldown_sub > 0, o.timestep_overflow,
                           [np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), o.day_of_week / 6]]).astype(np.float32)


def sim_all(o, idx):
    R = np.full(len(idx), np.inf)
    for j, i in enumerate(idx):
        so, _, sd, si = o.simulate(A[i])
        if not (sd or si.get("is_illegal") or si.get("exception")):
            R[j] = float(so.rho.max())
    return R


class Net:
    def __init__(self, path):
        import torch as th
        th.set_num_threads(1)
        self.th = th
        ck = th.load(path, weights_only=False)
        self.net = mlp(len(ck["mu"]), len(A)); self.net.load_state_dict(ck["state"]); self.net.eval()
        self.mu, self.sd = ck["mu"], ck["sd"]

    def order(self, o):
        x = np.clip((feat(o) - self.mu) / self.sd, -10, 10).astype(np.float32)
        with self.th.no_grad():
            return np.argsort(-self.net(self.th.tensor(x)[None])[0].numpy())


def mlp(d, n):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, n))


def run(name, thr, mode, k=1, net=None, label=False):
    """One chronic in the group's control loop. label=True: also simulate all actions at each decision (expert labels)."""
    env = ENV
    env.set_id(name)
    env.seed(zlib.crc32(name.encode()) % (2**31))
    obs = env.reset()
    max_steps = env.chronics_handler.max_timestep()
    noop = env.action_space({})
    queue, X, R = [], [], []
    steps = dec = n_act = n_sim = fb = 0
    t0 = time.perf_counter()
    done = False
    while not done:
        act = noop
        if obs.rho.max() >= thr:
            queue = []; dec += 1
            full = None
            if mode == "expert" or label:
                full = sim_all(obs, range(len(A))); n_sim += len(A) if mode == "expert" else 0
                if label:
                    X.append(feat(obs)); R.append(full)
            if mode == "expert":
                a = int(np.argmin(full)) if np.isfinite(full).any() else 0
            else:
                od = net.order(obs)
                if mode == "bc":
                    a = int(od[0])
                else:
                    r = sim_all(obs, od[:k]); n_sim += k
                    a, br = int(od[int(np.argmin(r))]), float(r.min())
                    if br >= FB_RHO:
                        fb += 1
                        rr = sim_all(obs, od[k:]); n_sim += len(od) - k
                        if rr.min() < br:
                            a = int(od[k + int(np.argmin(rr))])
            act = A[a]; n_act += int(a != 0)
        elif True:
            if not queue:
                queue = reco_and_revert_actions(obs, env)
            if queue:
                act = queue.pop(0)
        obs, _, done, _ = env.step(act)
        if not done:
            steps += 1
    ep = dict(chronic=name, steps=steps, max_steps=max_steps, survival=steps / max_steps, decisions=dec, n_actions=n_act,
              n_sim=n_sim, fallbacks=fb, seconds=round(time.perf_counter() - t0, 1))
    return ep, (np.array(X, np.float32).reshape(-1, len(feat(obs))), np.array(R, np.float32).reshape(-1, len(A)))


# ---------------------------------------------------------------------------------------------------- workers
_NET = {}


def job(args):
    name, thr, mode, k, model, label = args
    net = None
    if model:
        if model not in _NET:
            _NET[model] = Net(model)
        net = _NET[model]
    ep, (X, R) = run(name, thr, mode, k, net, label)
    ep.update(thr=thr, mode=mode, k=k, model=os.path.basename(model) if model else "")
    print(f"[{mode} k={k} thr={thr} {ep['model']}] {name} surv={ep['survival']:.3f} sims/dec={ep['n_sim'] / max(ep['decisions'], 1):.1f}"
          f" fb={ep['fallbacks']} {ep['seconds']:.0f}s", flush=True)
    return ep, X, R


def chronics(subset):
    return json.load(open(SPLIT))[subset]


def soft_target(R, tol=0.01):
    R = np.where(np.isfinite(R), R, 10.0)
    T = (R <= R.min(1, keepdims=True) + tol).astype(np.float32)
    return T / T.sum(1, keepdims=True)


def train(it, seed):
    import torch as th, torch.nn.functional as F
    th.manual_seed(seed); th.set_num_threads(8)
    parts = [np.load(f"{OUT}/data_it{i}.npz") for i in range(it + 1)]
    X = np.concatenate([p["X"] for p in parts]); R = np.concatenate([p["R"] for p in parts])
    ch = np.concatenate([p["ch"] for p in parts])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = np.clip((X - mu) / sd, -10, 10).astype(np.float32); T = soft_target(R)
    Rf = np.where(np.isfinite(R), R, 10.0); opt = Rf <= Rf.min(1, keepdims=True) + 0.01
    rng = np.random.default_rng(seed)
    uch = np.unique(ch); va = np.isin(ch, rng.choice(uch, len(uch) // 5, replace=False)); tr = np.where(~va)[0]
    net = mlp(X.shape[1], R.shape[1])
    o = th.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, Tt = th.tensor(Xn), th.tensor(T)
    best, hist = (-1, None, -1), []
    for ep in range(60):
        net.train(); rng.shuffle(tr)
        for b in range(0, len(tr), 256):
            i = tr[b:b + 256]
            loss = -(Tt[i] * F.log_softmax(net(Xt[i]), 1)).sum(1).mean()
            o.zero_grad(); loss.backward(); o.step()
        net.eval()
        with th.no_grad():
            od = np.argsort(-net(Xt[va]).numpy(), 1)
        m = {f"top{k}": float(np.take_along_axis(opt[va], od[:, :k], 1).any(1).mean()) for k in (1, 5)}
        m["safe@1"] = float((np.take_along_axis(Rf[va], od[:, :1], 1)[:, 0] < FB_RHO).mean())
        hist.append(dict(epoch=ep, **m))
        if m["top1"] > best[0]:
            best = (m["top1"], {k: v.clone() for k, v in net.state_dict().items()}, ep)
    net.load_state_dict(best[1])
    path = f"{OUT}/bc_it{it}_s{seed}.pt"
    th.save(dict(state=net.state_dict(), mu=mu, sd=sd), path)
    info = dict(n=int(len(X)), n_val=int(va.sum()), best_epoch=best[2], val=hist[best[2]],
                expert_safe=float((Rf[va].min(1) < FB_RHO).mean()), history=hist)
    json.dump(info, open(path.replace(".pt", ".json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "history"}))


def load_eval():
    f = f"{OUT}/eval.jsonl"
    out = []
    if os.path.exists(f):
        for line in open(f):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def key(d):
    return (d["chronic"], d["thr"], d["mode"], d["k"], d["model"])


def evaluate(thr, subset, n, model, mode, k):
    done = {key(d) for d in load_eval()}
    m = os.path.basename(model) if model else ""
    jobs = [(c, thr, mode, k, model, False) for c in chronics(subset) if (c, thr, mode, k, m) not in done]
    with Pool(n, initializer=init) as p, open(f"{OUT}/eval.jsonl", "a") as f:
        for ep, _, _ in p.imap_unordered(job, jobs):
            ep["subset"] = subset
            f.write(json.dumps(ep) + "\n"); f.flush()


def summary():
    D = load_eval()
    groups = {}
    for d in D:
        groups.setdefault((d["subset"], d["mode"], d["k"], d["thr"], d["model"]), []).append(d)
    print("| subset | agent | k | thr | model | n | survival [95% CI] | completed | sims/decision | fallback rate |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for g in sorted(groups):
        L = groups[g]; s = np.array([d["survival"] for d in L])
        rng = np.random.default_rng(0); bs = [rng.choice(s, len(s)).mean() for _ in range(2000)]
        dec = sum(d["decisions"] for d in L)
        print(f"| {g[0]} | {g[1]} | {g[2]} | {g[3]} | {g[4]} | {len(L)} | {s.mean():.3f} [{np.percentile(bs, 2.5):.3f}, "
              f"{np.percentile(bs, 97.5):.3f}] | {(s >= 0.999).mean():.0%} | {sum(d['n_sim'] for d in L) / max(dec, 1):.1f} | "
              f"{sum(d['fallbacks'] for d in L) / max(dec, 1):.2f} |")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "expert":
        thr, subset, n = float(sys.argv[2]), sys.argv[3], int(sys.argv[4])
        evaluate(thr, subset, n, "", "expert", 0)
    elif cmd == "collect":
        thr, n = float(sys.argv[2]), int(sys.argv[3]); it = int(sys.argv[4]) if len(sys.argv) > 4 else 0
        model = f"{OUT}/bc_it{it - 1}_s0.pt" if it else ""
        mode = "hyb" if it else "expert"
        jobs = [(c, thr, mode, 1, model, True) for c in chronics("train")]
        with Pool(n, initializer=init) as p:
            res = p.map(job, jobs, chunksize=1)
        X = np.concatenate([r[1] for r in res]); R = np.concatenate([r[2] for r in res])
        ch = np.concatenate([[r[0]["chronic"]] * len(r[1]) for r in res])
        np.savez(f"{OUT}/data_it{it}.npz", X=X, R=R, ch=ch)
        json.dump([r[0] for r in res], open(f"{OUT}/collect_it{it}.json", "w"))
        print("samples", len(X), "train survival", np.mean([r[0]["survival"] for r in res]))
    elif cmd == "train":
        init(); train(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "eval":
        thr, subset, n, model, mode, k = float(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6], int(sys.argv[7])
        evaluate(thr, subset, n, os.path.join(OUT, model), mode, k)
    elif cmd == "summary":
        summary()
