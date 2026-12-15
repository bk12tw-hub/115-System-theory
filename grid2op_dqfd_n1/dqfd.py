"""DQfD on bus36-MO-v0 in option B's factored action space (topology t x redispatch r; see ppo_rd.py).

Q(s, t, r) = Qt(s)[t] + Qr(s)[r]  (one MLP b36.mlp(d, 209 + 43), output split in two heads; max over (t, r) is separable).
Transition = one agent decision, reward = env steps survived until the next decision / 100 (same as ppo_rd.py),
terminal = game over, end of chronic = truncation (bootstrap).
DQfD (Hester et al. 2018): replay = permanent demonstration part (redispatch expert on the 460 train chronics) + agent part;
loss = double-DQN 1-step TD + lambda_E * large-margin supervised loss on demo transitions (per head) + L2 (weight decay);
pre-training on demos only, then epsilon-greedy actors (worker pool) + learner. Target network synced every TGT updates.
Snapshots are saved in the RLNet format so sweep.py can evaluate them with rl=K:dqfd_s{seed}/snap_<steps>.pt.

usage (from ~/b36/sweep):
  python dqfd.py demos N_PROC                  -> results/rl/demos.npz
  python dqfd.py train SEED N_WORKERS TOTAL    -> results/rl/dqfd_s{SEED}/ (resumable)
"""
import os, sys, json, time, zlib, warnings
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from multiprocessing import Pool

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ppo_rd  # noqa: E402
sweep, b36 = ppo_rd.sweep, ppo_rd.b36
OUT, THR = ppo_rd.OUT, ppo_rd.THR

GAMMA, LR, BATCH, MARGIN, LAMBDA_E = 0.99, 1e-4, 256, 0.8, 1.0
PRETRAIN, TGT, ROLL, UPD_PER_ROLL = 20_000, 2_000, 256, 256
BUF, DEMO_FRAC = 300_000, 0.25
EPS0, EPS1, EPS_STEPS = 0.2, 0.02, 1_000_000
SNAP_EVERY = 250_000
NSTEP = int(os.environ.get("DQFD_NSTEP", "1"))   # >1: add the n-step TD loss of Hester et al. (2018), lambda_n = 1
LAMBDA_N = 1.0


def nstep(R, D, T, S2, n=None):
    """n-step returns over one contiguous stream (episode ends at D or T, the stream end also cuts).
    Returns RN (discounted sum), GN (discount to apply to the bootstrap, 0 if terminal), SN (bootstrap state)."""
    n = n or NSTEP; L = len(R)
    RN = np.zeros(L, np.float32); GN = np.zeros(L, np.float32); SN = np.empty_like(S2)
    for i in range(L):
        g, j, k = 0.0, i, 0
        while True:
            g += GAMMA ** k * R[j]
            if D[j]:
                RN[i], GN[i], SN[i] = g, 0.0, S2[j]; break
            if T[j] or j == L - 1 or k == n - 1:
                RN[i], GN[i], SN[i] = g, GAMMA ** (k + 1), S2[j]; break
            j += 1; k += 1
    return RN, GN, SN


# ----------------------------------------------------------------------------------------- demonstrations
def demo_one(name):
    sid = sweep.select(name); env = sweep.ENV
    env.set_id(sid); env.seed(zlib.crc32(name.encode()) % (2**31)); o = env.reset()
    S, AT, AR, R, D, T, S2 = [], [], [], [], [], [], []
    queue, done, cur = [], False, None
    while not done:
        if o.rho.max() >= THR:
            x = b36.feat(o)
            if cur is not None:                       # close the previous decision
                S2.append(x); R.append(cur[3] / 100.0); D.append(False); T.append(False)
                S.append(cur[0]); AT.append(cur[1]); AR.append(cur[2])
            queue = []
            t, r, _ = ppo_rd.expert(o)
            cur = [x, t, r, 0]
            act = ppo_rd.play(o, t, r)
        else:
            act, queue = ppo_rd.heuristic(o, env, queue)
        o, _, done, _ = env.step(act)
        if cur is not None and not done:
            cur[3] += 1
    if cur is not None:
        trunc = env.nb_time_step >= env.chronics_handler.max_timestep() - 1
        S.append(cur[0]); AT.append(cur[1]); AR.append(cur[2]); R.append(cur[3] / 100.0)
        D.append(not trunc); T.append(trunc); S2.append(b36.feat(o))
    return name, dict(S=np.array(S, np.float32).reshape(-1, len(b36.feat(o))), AT=np.array(AT, np.int64),
                      AR=np.array(AR, np.int64), R=np.array(R, np.float32), D=np.array(D), T=np.array(T),
                      S2=np.array(S2, np.float32).reshape(-1, len(b36.feat(o))))


def demos(n):
    """Resumable: one file per chronic in results/rl/demos_parts/, merged at the end (a crashed worker only loses its chronic)."""
    names = ppo_rd.train_names()
    pd = f"{OUT}/demos_parts"; os.makedirs(pd, exist_ok=True)
    todo = [c for c in names if not os.path.exists(f"{pd}/{c.replace('/', '__')}.npz")]
    if todo:
        with Pool(n, initializer=ppo_rd._winit, maxtasksperchild=20) as p:
            for name, d in p.imap_unordered(demo_one, todo):
                np.savez(f"{pd}/{name.replace('/', '__')}.npz", **d); print(f"[demos] {name} transitions={len(d['R'])}", flush=True)
    miss = [c for c in names if not os.path.exists(f"{pd}/{c.replace('/', '__')}.npz")]
    if miss:
        raise SystemExit(f"missing demos: {miss}")
    parts = [dict(np.load(f"{pd}/{c.replace('/', '__')}.npz")) for c in names]
    np.savez_compressed(f"{OUT}/demos.npz", **{k: np.concatenate([d[k] for d in parts]) for k in parts[0]})
    print("saved", sum(len(d["R"]) for d in parts), flush=True)


# ---------------------------------------------------------------------------------------------- actors
W = {}


def winit(seed, mu, sd):
    import torch as th
    th.set_num_threads(1)
    ppo_rd._winit()
    ppo_rd.W.update(env=sweep.ENV, rng=np.random.default_rng(seed * 1000 + os.getpid()), mu=mu, sd=sd, obs=None,
                    queue=[], names=ppo_rd.train_names(), ep=0)
    W.update(q=b36.mlp(len(mu), ppo_rd.nT() + ppo_rd.nR()), mu=mu, sd=sd, rng=np.random.default_rng(seed + os.getpid()))


def act_rollout(args):
    import torch as th
    state, eps = args
    W["q"].load_state_dict(state); q, env, NT = W["q"], ppo_rd.W["env"], ppo_rd.nT()
    S, AT, AR, R, D, T, S2, lens = [], [], [], [], [], [], [], []
    o = ppo_rd.W["obs"] or ppo_rd._reset()
    for _ in range(ROLL):
        x = b36.feat(o)
        if W["rng"].random() < eps:
            t, r = int(W["rng"].integers(NT)), int(W["rng"].integers(ppo_rd.nR()))
        else:
            with th.no_grad():
                z = q(th.tensor(np.clip((x - W["mu"]) / W["sd"], -10, 10).astype(np.float32))[None])[0].numpy()
            t, r = int(z[:NT].argmax()), int(z[NT:].argmax())
        ppo_rd.W["queue"] = []
        env = ppo_rd.W["env"]                         # may change mix after a reset
        o, _, done, _ = env.step(ppo_rd.play(o, t, r))
        n = int(not done)
        o, done, k = ppo_rd._advance(o, done); n += k; ppo_rd.W["ep"] += n
        trunc = done and env.nb_time_step >= env.chronics_handler.max_timestep() - 1
        S.append(x); AT.append(t); AR.append(r); R.append(n / 100.0); D.append(bool(done and not trunc)); T.append(bool(trunc))
        S2.append(b36.feat(o))
        if done:
            lens.append(ppo_rd.W["ep"]); o = ppo_rd._reset()
    ppo_rd.W["obs"] = o
    return dict(S=np.array(S, np.float32), AT=np.array(AT), AR=np.array(AR), R=np.array(R, np.float32), D=np.array(D),
                T=np.array(T), S2=np.array(S2, np.float32), lens=lens)


# ---------------------------------------------------------------------------------------------- learner
def train(seed, nw, total):
    import torch as th, torch.nn.functional as F
    th.manual_seed(seed); th.set_num_threads(2); rng = np.random.default_rng(seed)
    sweep.init(ppo_rd.SPEC); NT, NR = ppo_rd.nT(), ppo_rd.nR()
    dm = dict(np.load(f"{OUT}/demos.npz"))
    if NSTEP > 1:
        dm["RN"], dm["GN"], dm["SN"] = nstep(dm["R"], dm["D"], dm["T"], dm["S2"])
    mu, sd = dm["S"].mean(0), dm["S"].std(0) + 1e-6
    nrm = lambda s: th.tensor(np.clip((s - mu) / sd, -10, 10).astype(np.float32))
    q, qt = b36.mlp(len(mu), NT + NR), b36.mlp(len(mu), NT + NR)
    opt = th.optim.Adam(q.parameters(), lr=LR, weight_decay=1e-5)
    d = f"{OUT}/dqfd{'_n%d' % NSTEP if NSTEP > 1 else ''}_s{seed}"; os.makedirs(d, exist_ok=True); ck = f"{d}/ckpt.pt"
    KEYS = ("S", "AT", "AR", "R", "D", "T", "S2") + (("RN", "GN", "SN") if NSTEP > 1 else ())
    buf = {k: [] for k in KEYS}
    step, upd, log = 0, 0, []
    if os.path.exists(ck):
        c = th.load(ck, weights_only=False)
        q.load_state_dict(c["q"]); opt.load_state_dict(c["opt"]); step, upd, log = c["step"], c["upd"], c["log"]
        buf = c["buf"]; print(f"resumed at {step}", flush=True)
    qt.load_state_dict(q.state_dict())
    nd = len(dm["R"])

    BK = ("S", "AT", "AR", "R", "D", "S2") + (("RN", "GN", "SN") if NSTEP > 1 else ())

    def batch(src, idx):
        return [src[k][idx] for k in BK]

    def qtarget(S2):
        z2 = q(S2); z2t = qt(S2)
        a2t, a2r = z2[:, :NT].argmax(1), z2[:, NT:].argmax(1)          # double DQN
        return z2t[:, :NT].gather(1, a2t[:, None])[:, 0] + z2t[:, NT:].gather(1, a2r[:, None])[:, 0]

    def loss_fn(S, AT, AR, R, D, S2, demo, RN=None, GN=None, SN=None):
        S, S2 = nrm(S), nrm(S2)
        AT, AR = th.tensor(AT, dtype=th.long), th.tensor(AR, dtype=th.long)
        z = q(S); zt, zr = z[:, :NT], z[:, NT:]
        qsa = zt.gather(1, AT[:, None])[:, 0] + zr.gather(1, AR[:, None])[:, 0]
        with th.no_grad():
            z2 = q(S2); z2t = qt(S2)
            a2t, a2r = z2[:, :NT].argmax(1), z2[:, NT:].argmax(1)          # double DQN
            q2 = z2t[:, :NT].gather(1, a2t[:, None])[:, 0] + z2t[:, NT:].gather(1, a2r[:, None])[:, 0]
            y = th.tensor(R) + GAMMA * (1 - th.tensor(D, dtype=th.float32)) * q2
            if NSTEP > 1:
                yn = th.tensor(RN) + th.tensor(GN) * qtarget(nrm(SN))
        td = F.smooth_l1_loss(qsa, y)
        if NSTEP > 1:
            td = td + LAMBDA_N * F.smooth_l1_loss(qsa, yn)
        if not demo.any():
            return td, td, th.tensor(0.0)
        m = th.tensor(demo)
        mt = zt + MARGIN; mt = mt.scatter(1, AT[:, None], zt.gather(1, AT[:, None]))
        mr = zr + MARGIN; mr = mr.scatter(1, AR[:, None], zr.gather(1, AR[:, None]))
        je = (mt.max(1).values - zt.gather(1, AT[:, None])[:, 0]) + (mr.max(1).values - zr.gather(1, AR[:, None])[:, 0])
        je = (je * m).sum() / m.sum()
        return td + LAMBDA_E * je, td, je

    def update(A=None):
        nonlocal upd
        na = 0 if A is None else len(A["R"])
        kd = BATCH if na == 0 else int(BATCH * DEMO_FRAC)
        idd = rng.integers(nd, size=kd); parts = [batch(dm, idd)]; demo = [np.ones(kd, bool)]
        if na and BATCH - kd:
            ia = rng.integers(len(A["R"]), size=BATCH - kd); parts.append(batch(A, ia)); demo.append(np.zeros(BATCH - kd, bool))
        cols = [np.concatenate(x) for x in zip(*parts)]
        l, td, je = loss_fn(*cols[:6], np.concatenate(demo), *cols[6:])
        opt.zero_grad(); l.backward(); th.nn.utils.clip_grad_norm_(q.parameters(), 10.0); opt.step(); upd += 1
        if upd % TGT == 0:
            qt.load_state_dict(q.state_dict())
        return float(td), float(je)

    if upd < PRETRAIN:
        for i in range(upd, PRETRAIN):
            td, je = update()
            if i % 2000 == 0:
                print(json.dumps(dict(pretrain=i, td=round(td, 4), je=round(je, 4))), flush=True)
        th.save(dict(state=q.state_dict(), mu=mu, sd=sd, nT=NT, nR=NR), f"{d}/snap_0.pt")
    t0, s0 = time.time(), step
    with Pool(nw, initializer=winit, initargs=(seed, mu, sd)) as pool:
        while step < total:
            eps = max(EPS1, EPS0 - (EPS0 - EPS1) * step / EPS_STEPS)
            st = {k: v.clone() for k, v in q.state_dict().items()}
            parts = pool.map(act_rollout, [(st, eps)] * nw)
            for p in parts:
                if NSTEP > 1:                              # each rollout is one contiguous stream of one worker
                    p["RN"], p["GN"], p["SN"] = nstep(p["R"], p["D"], p["T"], p["S2"])
                for k in buf:
                    buf[k].append(p[k])
            while sum(len(x) for x in buf["R"]) > BUF:
                for k in buf:
                    buf[k].pop(0)
            prev = step; step += ROLL * nw
            A = {k: np.concatenate(v) for k, v in buf.items()}
            tds = [update(A) for _ in range(UPD_PER_ROLL)]
            lens = [e for p in parts for e in p["lens"]]
            rec = dict(step=step, upd=upd, eps=round(eps, 3), td=float(np.mean([a for a, _ in tds])),
                       je=float(np.mean([b for _, b in tds])), ep_len=float(np.mean(lens)) if lens else None,
                       rd_frac=float(np.mean(np.concatenate([p["AR"] for p in parts]) > 0)),
                       sps=round((step - s0) / (time.time() - t0), 1))
            log.append(rec); print(json.dumps(rec), flush=True)
            if step // SNAP_EVERY > prev // SNAP_EVERY or step >= total:
                th.save(dict(state=q.state_dict(), mu=mu, sd=sd, nT=NT, nR=NR), f"{d}/snap_{step // SNAP_EVERY * SNAP_EVERY}.pt")
                th.save(dict(q=q.state_dict(), opt=opt.state_dict(), step=step, upd=upd, log=log, buf=buf), ck + ".tmp")
                os.replace(ck + ".tmp", ck)
    json.dump(log, open(f"{d}/log.json", "w"))
    print("done", step, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "demos":
        demos(int(sys.argv[2]))
    elif sys.argv[1] == "train":
        train(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
