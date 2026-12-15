"""bus36 sweep: rule-based / simulation agents under the group's fixed evaluation protocol.

Protocol (unchanged from the group's scripts/baselines.py and rl2grid_repro/b36.py):
  env l2rpn_neurips_2020_track1_small, LightSimBackend, MAX_LINE_STATUS_CHANGED = MAX_SUB_CHANGED = 1,
  split ~/b36/group/splits/bus36-MO-v0.json (val 58 / test 58), opponent seeded per chronic with crc32(name) % 2**31,
  survival = steps survived / max_steps per chronic, reported as the mean over all chronics of the subset.

Agent = control loop of b36.py: when max rho >= thr the agent picks an action from candidates scored by obs.simulate;
otherwise the 'reconnect' heuristic queue (reconnect lines, revert substations to bus 1).

Options (comma-separated in the method spec, e.g. "expert,thr=0.85,saferec,n1=10"):
  noop          never act (do-nothing)
  reco          only the heuristic queue, never the agent
  expert        simulate the 209 AsprinChina actions (index 0 = do nothing), play argmin max rho
  thr=X         activation threshold
  saferec       simulate each heuristic (reconnect/revert) action first; skip it if the result is game over or has max rho >= thr
  recocand      also put the reconnect/revert actions among the agent's candidates
  redisp        if the best topology action still leaves max rho >= 1, also try redispatch actions (alone and on top of the
                5 best topology actions)  -- NOTE: widens the action space beyond the 208 topology actions
  n1=M          N-1 aware choice: among the M best candidates with max rho < 1, play the one with the lowest worst-case max rho
                over losing each connected line the opponent can attack
  big           fallback: if the best candidate still leaves max rho >= fb (default 1.0), also simulate BIG = AsprinChina 1255
                + every unitary topology of every substation except 16 (deduplicated) -- NOTE: wider than the 208-action list
  fb=X          fallback trigger for big
  rdtrig=X      redisp trigger (default 1.0): try redispatch when the best topology result is still >= X
  rd2           redisp: also pairs (generator i up by its max ramp, generator j down by its max ramp)
  rdopt         redisp: also a coordinated move of all 10 dispatchable generators, built from simulated sensitivities of
                the most loaded line (each generator moves by its full / half ramp against that line's flow)
  prev=P        preventive N-1: every P safe steps (no heuristic action to play), if losing one attackable line would
                overload (>= 1) or split the grid, pre-screen the candidates (max rho now < thr), evaluate the worst case of the
                20 best and play the best one if it lowers the worst case by > 0.05
  look2         two-step lookahead when the best single action still leaves max rho >= 1: for the 10 best first actions,
                chain the Simulator with the 30 best second actions on other substations; play the first action whose best
                two-step max rho is lowest
  mpc=H:K       ORACLE upper bound (clairvoyant, NOT a legal agent): when the best one-step result is >= mpctrig (default 1),
                roll out the K best candidates (and K best redispatch extras) on a copy of the real env (true future loads
                and opponent) for H steps with the heuristic; play the one that survives longest
  rl=K:PATH     option-B RL policy (ppo_rd.py, results/rl/PATH): simulate its K best topologies x 3 best redispatch choices;
                if none keeps max rho < 1, fall back to the full expert path (with the other options, e.g. redisp,rdopt)
  dyn=LO:HI     dynamic threshold: HI normally, LO in "high alert"; alert starts on a new line disconnection (and on a rho
                jump if slope is set), lasts at least dynk steps (default 6) and ends only once all lines are connected and
                max rho < hyst exit level for hyst count consecutive steps (default hyst=0.70:3)
  slope=R0:DR   also trigger the alert when max rho > R0 and it rose by more than DR in one step
  atkrd=K:T     for K steps after a new line disconnection, a decision only stops at the topology/RL stage if max rho < T;
                otherwise redispatch (single moves, top-5 x redispatch, rdopt) is also searched (normally only when >= 1)
  ovf           overflow-aware scoring: a candidate whose simulated max rho >= 1 is penalised by +1 per line that has
                already been overloaded NB_TIMESTEP_OVERFLOW_ALLOWED steps (it trips at the next step)
  stop=X        with rl=K: first-safe selection, go through the K x 3 candidates in Q order and play the first with
                simulated max rho < X (else the lowest one if < 1, else full expert fallback)
  rlt           with rl=K: topology-only ranking -- the K best topologies without redispatch (K x 1 candidates);
                redispatch only comes from the expert fallback path (redisp, rdopt), as in the redispatch expert
  lodfest=KIND  with lodf: contingency estimator p (original), i (current LODF), irho, drho, noop (see lodf_est)
  n1c=TOL       with n1p: cost-aware choice; among candidates whose N-1 worst case is within TOL of the best, play the one
                with the lowest resulting redispatch cost rate (sum_g |actual_dispatch_g| * price_g after the action)
  unw=X         dispatch unwind: when nothing else is played, max rho < X and some |target_dispatch| > 0.5 MW, try moving
                every redispatchable generator back toward its scheduled output (by up to its ramp); play it if the
                simulated max rho stays < X
  unwf=F        unwind step fraction (default 1 = all the way back, ramp-capped);  unwn1: unwind only if then N-1 safe
  scopf=T       with n1p: when do-nothing is N-1 unsafe and no candidate improves it, DC-SCOPF preventive redispatch
                (LP: least-cost redispatch keeping every base / post-contingency current <= T x thermal limit, verified
                by the true AC N-1 worst case) -- NOTE: redispatch, outside the group's 208-topology rule
  rl2=PATH      with rl=K: also add the top-K x top-3 candidates of a second model (union, e.g. PPO + DQfD)
  isl           topology-risk hard constraint: reject any candidate (decision or saferec) whose simulated result has
                more energised islands or more disconnected loads/gens than the current state
  stexit        state-based alert exit (no fixed dynk): attack over, no islanding, max rho < hyst level for hyst steps,
                and the next pending revert/reconnect passes a simulate safety check (or nothing is left to restore)
  norev         during the alert the heuristic only reconnects lines (no substation reverts)
  hyb=K:MODEL   rank actions with the BC network MODEL (results/b36/MODEL in rl2grid_repro) and simulate only its top-K
                (fallback to all when the best is >= 1), as in b36.py
Usage: python sweep.py METHOD SUBSET N_PROC [TAG]   -> results/TAG_SUBSET.jsonl (resumable, one row per chronic)
       python sweep.py summary
"""
import os, sys, json, time, zlib, warnings
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from multiprocessing import Pool

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
REPRO = os.environ.get("B36_REPRO", HERE)   # folder that holds b36.py (this folder in the release)
sys.path.insert(0, REPRO)
import b36  # noqa: E402  (make_env, reco_and_revert_actions, feat, Net, mlp)

OUT = os.path.join(HERE, "results")
SPLIT = os.environ.get("B36_SPLIT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "bus36-MO-v0.json"))
ENV = A = ATT = RD = BIG = RD2 = None
RDG = RAMP = None
CFG = {}


def parse(spec):
    c = dict(base=None, thr=0.85, saferec=False, recocand=False, redisp=False, n1=0, hyb=0, model="", big=False, fb=1.0, prev=0, look2=False, rdtrig=1.0, rd2=False, rdopt=False, mpc=0, mpck=0, mpctrig=1.0, rl=0, dyn=None, dynk=6, hyst=(0.70, 3), slope=None, norev=False, isl=False, stexit=False, rl2="", stop=0.0, ovf=False, atkrd=None, n1p=0.0, lodf=0, rlt=False, lodfest="p", scopf=0.0, n1c=-1.0, unw=0.0, unwf=1.0, unwn1=False)
    for tok in spec.split(","):
        if tok in ("noop", "reco", "expert"):
            c["base"] = tok
        elif tok.startswith("thr="):
            c["thr"] = float(tok[4:])
        elif tok.startswith("rdtrig="):
            c["rdtrig"] = float(tok[7:])
        elif tok.startswith("mpc="):
            h, k = tok[4:].split(":"); c["mpc"], c["mpck"] = int(h), int(k)
        elif tok.startswith("mpctrig="):
            c["mpctrig"] = float(tok[8:])
        elif tok.startswith("dyn="):
            lo, hi = tok[4:].split(":"); c["dyn"] = (float(lo), float(hi))
        elif tok.startswith("dynk="):
            c["dynk"] = int(tok[5:])
        elif tok.startswith("hyst="):
            e, n = tok[5:].split(":"); c["hyst"] = (float(e), int(n))
        elif tok.startswith("slope="):
            r0, dr = tok[6:].split(":"); c["slope"] = (float(r0), float(dr))
        elif tok in ("norev", "isl", "stexit", "ovf", "rlt"):
            c[tok] = True
        elif tok.startswith("prev="):
            c["prev"] = int(tok[5:])
        elif tok.startswith("fb="):
            c["fb"] = float(tok[3:])
        elif tok.startswith("n1="):
            c["n1"] = int(tok[3:])
        elif tok.startswith("rl="):
            k, m = tok[3:].split(":", 1); c["rl"], c["model"], c["base"] = int(k), m, "expert"
        elif tok.startswith("lodf="):          # LODF screening for n1p: verify top-C candidates x top-K contingencies ("C:K")
            cc, kk = tok[5:].split(":"); c["lodf"] = (int(cc), int(kk))
        elif tok.startswith("lodfest="):       # LODF estimator: p (original), i, irho, drho, noop
            c["lodfest"] = tok[8:]; assert c["lodfest"] in LODF_KINDS, tok
        elif tok.startswith("n1c="):           # cost-aware N-1 choice, tolerance on the N-1 worst case
            c["n1c"] = float(tok[4:])
        elif tok.startswith("unw="):           # dispatch unwind below this max rho
            c["unw"] = float(tok[4:])
        elif tok.startswith("unwf="):          # unwind step: this fraction of the remaining target dispatch (ramp-capped)
            c["unwf"] = float(tok[5:])
        elif tok == "unwn1":                   # unwind only if the unwound state is N-1 safe (worst case < 1)
            c["unwn1"] = True
        elif tok.startswith("scopf="):         # with n1p: DC-SCOPF preventive redispatch, target post-contingency rho
            c["scopf"] = float(tok[6:])
        elif tok.startswith("n1p="):
            c["n1p"] = float(tok[4:])
        elif tok.startswith("atkrd="):
            k, t = tok[6:].split(":"); c["atkrd"] = (int(k), float(t))
        elif tok.startswith("stop="):
            c["stop"] = float(tok[5:])
        elif tok.startswith("rl2="):
            c["rl2"] = tok[4:]
        elif tok.startswith("hyb="):
            k, m = tok[4:].split(":", 1); c["hyb"], c["model"], c["base"] = int(k), m, "expert"
        elif tok in ("saferec", "recocand", "redisp", "big", "look2", "rd2", "rdopt"):
            c[tok] = True
        else:
            raise ValueError(tok)
    assert c["base"], spec
    return c


ATK = [0]         # atkrd: steps left of the post-attack window (redispatch considered unless max rho < target)
MIX = {}          # MultiMix split ("mixes": {mix: env path}, chronic names "mix/Scenario"): per-mix env bundles
CUR = [None]


def _bundle():
    global ATT, RD, RD2, RDG, RAMP
    names = (ENV.get_kwargs().get("kwargs_opponent") or {}).get("lines_attacked", [])
    ATT = [int(np.flatnonzero(ENV.name_line == n)[0]) for n in names]
    RD = []
    for g in np.flatnonzero(ENV.gen_redispatchable):
        for frac in (1.0, 0.5):
            for sgn in (1, -1):
                d = sgn * frac * float(ENV.gen_max_ramp_up[g] if sgn > 0 else ENV.gen_max_ramp_down[g])
                if abs(d) > 1e-3:
                    RD.append(ENV.action_space({"redispatch": [(int(g), d)]}))
    RDG = np.flatnonzero(ENV.gen_redispatchable)
    RAMP = np.minimum(ENV.gen_max_ramp_up[RDG], ENV.gen_max_ramp_down[RDG]).astype(float)
    RD2 = [ENV.action_space({"redispatch": [(int(gi), float(ri)), (int(gj), -float(rj))]})
           for gi, ri in zip(RDG, RAMP) for gj, rj in zip(RDG, RAMP) if gi != gj]
    return dict(ENV=ENV, A=A, ATT=ATT, RD=RD, RD2=RD2, RDG=RDG, RAMP=RAMP)


def select(name):
    """Switch the module globals to the mix of `name` (no-op for single-env splits); returns the env chronic id."""
    if "/" not in name or not MIX:
        return name
    m, sid = name.split("/", 1)
    if CUR[0] != m:
        globals().update(MIX[m]); CUR[0] = m
    return sid


def init(spec):
    global ENV, A, CFG, BIG
    warnings.filterwarnings("ignore")
    CFG = parse(spec)
    sp = json.load(open(SPLIT))
    if "mixes" in sp:
        for m, path in sp["mixes"].items():
            ENV = b36.make_env(path)
            A = [ENV.action_space.from_vect(v) for v in np.load(b36.ACTFILE)]
            MIX[m] = _bundle()
        globals().update(MIX[next(iter(MIX))]); CUR[0] = next(iter(MIX))
    else:
        b36.init()  # builds b36.ENV and b36.A exactly as b36.py does
        ENV, A = b36.ENV, b36.A
        _bundle()
    if CFG["big"]:
        asp = ENV.action_space
        vecs = [r[236:413].astype(bool) for r in np.load(os.path.expanduser("~/aspirin_dl/actions1255.npy"))]
        cand = [asp({"change_bus": v}) for v in vecs]
        for s in range(ENV.n_sub):
            if s != 16:
                cand += list(asp.get_all_unitary_topologies_set(asp, sub_id=s))
        seen, BIG = {a.to_vect().tobytes() for a in A}, []
        for a in cand:
            k = a.to_vect().tobytes()
            if k not in seen:
                seen.add(k); BIG.append(a)
    if CFG["rl"]:
        import ppo_rd
        ppo_rd.sweep = sys.modules[__name__]          # share this module's globals (ENV, A, RD) when run as __main__
        CFG["rlmod"] = ppo_rd
        CFG["net"] = ppo_rd.RLNet(os.path.join(HERE, "results", "rl", CFG["model"]))
        if CFG["rl2"]:                                # second policy: union of both models' candidates
            CFG["net2"] = ppo_rd.RLNet(os.path.join(HERE, "results", "rl", CFG["rl2"]))
    elif CFG["model"].startswith("sweep/"):  # architectures from bcarch.py
        import bcarch
        CFG["net"] = bcarch.Net(os.path.join(HERE, "models", CFG["model"][6:]))
    elif CFG["model"]:
        CFG["net"] = b36.Net(os.path.join(REPRO, "results/b36", CFG["model"]))


def islands(o):
    """(#connected components that carry a load or gen, #loads+gens disconnected) of the bus graph."""
    ns = o.n_sub
    par = list(range(2 * ns))
    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    ob, eb = o.line_or_bus, o.line_ex_bus
    for l in np.flatnonzero(o.line_status):
        if ob[l] > 0 and eb[l] > 0:
            a = f(int(o.line_or_to_subid[l]) + ns * (int(ob[l]) - 1)); b = f(int(o.line_ex_to_subid[l]) + ns * (int(eb[l]) - 1))
            par[a] = b
    roots, lost = set(), 0
    for sub, bus in ((o.load_to_subid, o.load_bus), (o.gen_to_subid, o.gen_bus)):
        for s_, b_ in zip(sub, bus):
            if b_ > 0:
                roots.add(f(int(s_) + ns * (int(b_) - 1)))
            else:
                lost += 1
    return len(roots), lost


def isl_bad(o, so):
    """True if the simulated state so is topologically worse (new island / newly disconnected injections) than o."""
    k0, l0 = islands(o); k1, l1 = islands(so)
    return k1 > k0 or l1 > l0


def score(o, acts):
    R = np.full(len(acts), np.inf); Rraw = R.copy()
    for j, a in enumerate(acts):
        so, _, sd, si = o.simulate(a)
        if not (sd or si.get("is_illegal") or si.get("exception")):
            Rraw[j] = float(so.rho.max())
            if CFG["ovf"] and Rraw[j] >= 1.0:          # overflow-aware: + number of lines that trip at the next step
                lim = ENV.parameters.NB_TIMESTEP_OVERFLOW_ALLOWED
                Rraw[j] += float(np.sum((so.rho > 1.0) & (so.timestep_overflow >= lim)))
            if not (CFG["isl"] and isl_bad(o, so)):
                R[j] = Rraw[j]
    return R if np.isfinite(R).any() else Rraw     # hard constraint, unless every candidate violates it


def worst_case(o, a):
    so, _, sd, si = o.simulate(a)
    if sd or si.get("is_illegal") or si.get("exception"):
        return np.inf, 1
    w, n = float(so.rho.max()), 1
    for ln in ATT:
        if not o.line_status[ln]:
            continue
        co, _, cd, ci = o.simulate(a + ENV.action_space({"set_line_status": [(ln, -1)]}))
        n += 1
        if ci.get("is_illegal"):
            continue
        w = max(w, 10.0 if cd else float(co.rho.max()))
    return w, n


def disp_cost(so):
    """Redispatch cost rate after an action ($/h): sum_g |actual_dispatch_g| * gen_cost_per_MW_g."""
    return float((np.abs(so.actual_dispatch) * np.asarray(ENV.gen_cost_per_MW, dtype=float)).sum())


def unwind(o, lim):
    """Move every redispatchable generator's target dispatch back toward 0 by up to its ramp; play if max rho stays < lim."""
    td = np.asarray(o.target_dispatch, dtype=float)
    if np.abs(td).max() <= 0.5:
        return None, 0
    d = np.zeros_like(td)
    d[RDG] = np.clip(-CFG["unwf"] * td[RDG], -np.asarray(o.gen_max_ramp_down)[RDG], np.asarray(o.gen_max_ramp_up)[RDG])
    d[np.abs(d) < 0.05] = 0.0
    if not d.any():
        return None, 0
    a = ENV.action_space({"redispatch": [(int(g), float(d[g])) for g in np.flatnonzero(d)]})
    so, _, sd, si = o.simulate(a)
    if sd or si.get("is_illegal") or si.get("exception") or so.rho.max() >= lim:
        return None, 1
    if CFG["unwn1"]:
        w, k = worst_case(o, a)
        if w >= 1.0:
            return None, 1 + k
        return a, 1 + k
    return a, 1


def rtop(zr):
    """Redispatch choices paired with each RL topology: top-3 of the redispatch head, or only r = 0 (none) with rlt."""
    return [0] if CFG["rlt"] else np.argsort(-zr)[:3]


def n1_worst(o, a):
    """Worst max rho after `a` and then losing any one connected attackable line (game over = 10)."""
    return worst_case(o, a)


def n1_prevent(o):
    """Preventive N-1 step for rl configs: called when n1p <= max rho < thr and nothing else is played.
    If losing some attackable line after do-nothing overloads the grid, play the candidate (RL top-K x top-3) with the
    lowest N-1 worst case, provided its plain max rho stays < thr and it improves on do-nothing's worst case."""
    c = CFG; noop = ENV.action_space({})
    if c["lodf"]:
        return n1_prevent_lodf(o)
    w0, k0 = n1_worst(o, noop)
    if w0 < 1.0:
        return None, k0
    best, n = None, k0
    if c["rl"]:
        zt, zr = c["net"].logits(o)
        cands = [c["rlmod"].play(o, int(t), int(r)) for t in np.argsort(-zt)[:c["rl"]] for r in rtop(zr)]
    else:                                                # expert ablation: the 15 topology actions with lowest max rho
        R = []
        for a in A[1:]:
            so, _, sd, si = o.simulate(a); n += 1
            R.append(np.inf if (sd or si.get("is_illegal") or si.get("exception")) else float(so.rho.max()))
        cands = [A[1 + i] for i in np.argsort(R)[:15] if np.isfinite(R[i])]
    ok = []
    for a in cands:
        if True:
            so, _, sd, si = o.simulate(a); n += 1
            if sd or si.get("is_illegal") or si.get("exception") or so.rho.max() >= c["thr"]:
                continue
            w, k = n1_worst(o, a); n += k
            ok.append((w, float(so.rho.max()), disp_cost(so), a))
            if best is None or (w, float(so.rho.max())) < best[0]:
                best = ((w, float(so.rho.max())), a)
    if best is not None and best[0][0] < w0 - 0.02:
        if c["n1c"] >= 0:                                # cost-aware: cheapest among the near-best (and still improving)
            lim = min(best[0][0] + c["n1c"], w0 - 0.02)
            near = [x for x in ok if x[0] <= lim]
            if near:
                return min(near, key=lambda x: (x[2], x[0], x[1]))[3], n
        return best[1], n
    if c["scopf"]:                                       # no topology candidate helps: DC-SCOPF preventive redispatch
        a, k = scopf_prevent(o, w0); n += k
        if a is not None:
            SCOPF_N[0] += 1
            return a, n
    return None, n


SCOPF_N = [0]
UNW_N = [0]


def scopf_prevent(o, w0):
    """DC-SCOPF preventive redispatch (linear programme, scipy HiGHS).
    Sensitivities are empirical: signed line currents after +d MW on each redispatchable generator (grid2op compensates
    the imbalance itself, so the columns include that), and post-contingency columns via the current-LODF of the
    do-nothing contingency simulations. Minimise sum cost_g |delta_g| + M * t subject to, for the base case and every
    attackable contingency, s_m (I_m + S_m delta) <= (scopf + t) * thermal_m on every line m loaded >= 0.8, with
    0 <= up_g <= min(ramp up, pmax - p), 0 <= down_g <= min(ramp down, p - pmin). The redispatch is played only if its
    TRUE AC N-1 worst case beats do-nothing's by > 0.02 and its plain max rho stays < thr (same rule as n1_prevent)."""
    from scipy.optimize import linprog
    c = CFG
    so0, w0n, cont, _, n = n1_noop(o)
    if so0 is None or not cont:
        return None, n
    th = np.asarray(ENV.get_thermal_limit(), float); i0 = _signed_i(so0)
    gp = o.gen_p.astype(float)
    up = np.clip(np.minimum(ENV.gen_max_ramp_up[RDG], ENV.gen_pmax[RDG] - gp[RDG]), 0, None)
    dn = np.clip(np.minimum(ENV.gen_max_ramp_down[RDG], gp[RDG] - ENV.gen_pmin[RDG]), 0, None)
    S = np.zeros((len(i0), len(RDG)))
    for j, g in enumerate(RDG):
        d = up[j] if up[j] >= 0.5 else (-dn[j] if dn[j] >= 0.5 else 0.0)
        if d == 0.0:
            continue
        sg, _, sd, si = o.simulate(ENV.action_space({"redispatch": [(int(g), float(d))]})); n += 1
        if sd or si.get("exception"):
            up[j] = dn[j] = 0.0; continue
        S[:, j] = (_signed_i(sg) - i0) / d
    cases = [(i0, S)]
    for ln, co in cont.items():
        if abs(i0[ln]) <= 1.0:
            continue
        col = (_signed_i(co) - i0) / i0[ln]
        Sc = S + np.outer(col, S[ln]); Sc[ln] = 0.0
        cases.append((_signed_i(co), Sc))
    G = len(RDG); rows, rhs = [], []
    for I, Sc in cases:
        for m in np.flatnonzero(np.abs(I) / th >= 0.8):
            sgn = 1.0 if I[m] >= 0 else -1.0
            rows.append(np.concatenate([sgn * Sc[m], -sgn * Sc[m], [-th[m]]])); rhs.append(c["scopf"] * th[m] - sgn * I[m])
    if not rows:
        return None, n
    cost = np.concatenate([ENV.gen_cost_per_MW[RDG], ENV.gen_cost_per_MW[RDG], [1e5]]).astype(float)
    bounds = [(0, u) for u in up] + [(0, d) for d in dn] + [(0, None)]
    r = linprog(cost, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=bounds, method="highs")
    if r.status != 0:
        return None, n
    delta = r.x[:G] - r.x[G:2 * G]
    rd = [(int(g), float(round(v, 2))) for g, v in zip(RDG, delta) if abs(v) >= 0.05]
    if not rd:
        return None, n
    a = ENV.action_space({"redispatch": rd})
    w, k = worst_case(o, a); n += k
    so, _, sd, si = o.simulate(a); n += 1
    if sd or si.get("exception") or so.rho.max() >= c["thr"] or not (w < w0 - 0.02):
        return None, n
    return a, n



LODF_KINDS = ("p", "i", "irho", "drho", "noop")


def n1_noop(o):
    """Do-nothing N-1 simulations shared by the LODF estimators.
    Returns (so0, w0, cont, go, n): cont = {line: post-contingency obs} for the connected attackable lines whose loss
    is neither illegal nor a game over; go = lines whose loss is a game over under do-nothing (sets w0 = 10; no
    sensitivity exists for them, so screening must always AC-verify them); so0 is None if do-nothing itself fails."""
    noop = ENV.action_space({})
    so0, _, sd0, si0 = o.simulate(noop); n = 1
    if sd0 or si0.get("exception"):
        return None, None, None, [], n
    w0 = float(so0.rho.max()); cont = {}; go = []
    for ln in ATT:
        if not o.line_status[ln]:
            continue
        co, _, cd, ci = o.simulate(ENV.action_space({"set_line_status": [(ln, -1)]})); n += 1
        if ci.get("is_illegal"):
            continue
        if cd or ci.get("exception"):
            w0 = 10.0; go.append(ln); continue
        w0 = max(w0, float(co.rho.max())); cont[ln] = co
    return so0, w0, cont, go, n


def _signed_i(x):
    return x.a_or.astype(float) * np.where(x.p_or >= 0, 1.0, -1.0)


def lodf_est(kind, so, so0, cont):
    """Estimated max rho after the candidate state `so` loses each line of `cont` -> {line: estimate}.
    p    : empirical LODF on active power, mapped to rho with the candidate's rho/|P| ratio (original lodf=C:K)
    i    : empirical LODF on signed current (A), divided by the thermal limit
    irho : rho change of the do-nothing contingency, scaled by the candidate/do-nothing current on the lost line
    drho : rho change of the do-nothing contingency, unscaled
    noop : do-nothing post-contingency max rho (ignores the candidate; ranks contingencies only)"""
    out = {}
    if kind == "p":
        p0 = so0.p_or.astype(float); p = so.p_or.astype(float)
        ratio = np.where(np.abs(p) > 1e-3, so.rho / np.maximum(np.abs(p), 1e-3), 0.0)
        for ln, co in cont.items():
            if not so.line_status[ln] or abs(p0[ln]) <= 1e-3:
                continue
            col = (co.p_or.astype(float) - p0) / p0[ln]
            pe = p + col * p[ln]; pe[ln] = 0.0
            out[ln] = float(np.max(np.abs(pe) * ratio))
        return out
    i0, i = _signed_i(so0), _signed_i(so)
    th = np.asarray(ENV.get_thermal_limit(), float)
    for ln, co in cont.items():
        if not so.line_status[ln]:
            continue
        if kind == "i":
            if abs(i0[ln]) <= 1.0:
                continue
            ie = i + (_signed_i(co) - i0) / i0[ln] * i[ln]; ie[ln] = 0.0
            out[ln] = float(np.max(np.abs(ie) / th))
        elif kind == "irho":
            s = abs(i[ln]) / abs(i0[ln]) if abs(i0[ln]) > 1.0 else 1.0
            out[ln] = float(np.max(so.rho + (co.rho - so0.rho) * s))
        elif kind == "drho":
            out[ln] = float(np.max(so.rho + (co.rho - so0.rho)))
        elif kind == "noop":
            out[ln] = float(co.rho.max())
    return out


def n1_prevent_lodf(o):
    """Same decision rule as n1_prevent, but contingencies are screened with an estimator (lodfest=KIND, default p).
    The do-nothing contingency simulations (needed anyway for w0) give the sensitivities; each candidate is simulated
    once, its post-contingency max rho estimated, and only the top-C candidates are AC-verified on their top-K
    estimated contingencies (plus the plain state)."""
    c = CFG; C, K = c["lodf"]
    so0, w0, cont, go, n = n1_noop(o)
    if so0 is None or w0 < 1.0:
        return None, n
    gov = c["lodfest"] != "p"                            # v2 estimators: always verify do-nothing game-over lines
    zt, zr = c["net"].logits(o)
    cands = [c["rlmod"].play(o, int(t), int(r)) for t in np.argsort(-zt)[:c["rl"]] for r in rtop(zr)]
    est = []
    for a in cands:
        so, _, sd, si = o.simulate(a); n += 1
        if sd or si.get("is_illegal") or si.get("exception") or so.rho.max() >= c["thr"]:
            continue
        e = lodf_est(c["lodfest"], so, so0, cont)
        lns = sorted(e, key=lambda k: -e[k])[:K] + ([ln for ln in go if so.line_status[ln]] if gov else [])
        est.append((max([float(so.rho.max())] + list(e.values())), float(so.rho.max()), a, lns))
    est.sort(key=lambda e: (e[0], e[1]))
    best = None
    for _, r, a, lns in est[:C]:
        w = r
        for ln in lns:
            co, _, cd, ci = o.simulate(a + ENV.action_space({"set_line_status": [(ln, -1)]})); n += 1
            if ci.get("is_illegal"):
                continue
            w = max(w, 10.0 if cd else float(co.rho.max()))
        if best is None or (w, r) < best[0]:
            best = ((w, r), a)
    if best is not None and best[0][0] < w0 - 0.02:
        return best[1], n
    return None, n

def rd_opt(o, base):
    """Coordinated redispatch against the most loaded line after `base` (sensitivities by simulation)."""
    so, _, sd, _ = o.simulate(base)
    if sd:
        return []
    ln = int(np.argmax(so.rho)); f0 = abs(float(so.a_or[ln]))
    sens = np.zeros(len(RDG))
    for k, (g, r) in enumerate(zip(RDG, RAMP)):
        s1, _, d1, _ = o.simulate(base + ENV.action_space({"redispatch": [(int(g), float(r))]}))
        sens[k] = 0.0 if d1 else (abs(float(s1.a_or[ln])) - f0) / r
    out = []
    for frac in (1.0, 0.5):
        mv = [(int(g), float(-np.sign(sk) * frac * r)) for g, r, sk in zip(RDG, RAMP, sens) if abs(sk) > 1e-6]
        if mv:
            out.append(ENV.action_space({"redispatch": mv}))
    return out


def preventive(o):
    """Preventive N-1 move against the attackable lines (see option prev). Returns (action or None, n_sim)."""
    noop = ENV.action_space({})
    base, n = worst_case(o, noop)
    if base < 1.0:
        return None, n
    cands = list(A[1:]) + (b36.reco_and_revert_actions(o, ENV) if CFG["recocand"] else [])
    R = score(o, cands); n += len(cands)
    ok = [i for i in np.argsort(R) if R[i] < CFG["thr"]][:20]
    best, bw = None, base - 0.05
    for i in ok:
        w, k = worst_case(o, cands[i]); n += k
        if w < bw:
            best, bw = cands[i], w
    return best, n


def rollout_value(a, H):
    """ORACLE (clairvoyant): play `a` on a copy of the real env (true future loads and opponent RNG), then the
    heuristic queue for H steps. Returns (steps survived, max rho at the end)."""
    e = ENV.copy()
    try:
        ob, _, d, _ = e.step(a)
        q, t = [], 0
        while not d and t < H:
            if not q:
                q = b36.reco_and_revert_actions(ob, e)
            ob, _, d, _ = e.step(q.pop(0) if q else e.action_space({}))
            t += 1
        return (t if not d else t - H - 1), (float(ob.rho.max()) if not d else 9.0)
    finally:
        e.close()


def decide(o):
    """Return (action, is_non_noop, n_sim, fell_back)."""
    c, n_sim, fb = CFG, 0, 0
    if c["rl"]:                                         # option B policy: simulate its top-K topologies x top-3 redispatch
        zt, zr = c["net"].logits(o)
        pairs = [(int(t), int(r)) for t in np.argsort(-zt)[:c["rl"]] for r in rtop(zr)]
        if c["rl2"]:
            zt2, zr2 = c["net2"].logits(o)
            pairs += [p for p in ((int(t), int(r)) for t in np.argsort(-zt2)[:c["rl"]] for r in rtop(zr2)) if p not in pairs]
        if c["stop"]:                                   # first-safe: Q order (Qt+Qr), play the first one with max rho < stop
            pairs.sort(key=lambda p: -(zt[p[0]] + zr[p[1]]))
            best = None
            for t, r in pairs:
                a = c["rlmod"].play(o, t, r); n_sim += 1 + (len(RDG) + 1 if r > len(RD) else 0)
                so, _, sd, si = o.simulate(a)
                if sd or si.get("is_illegal") or si.get("exception"):
                    continue
                v = float(so.rho.max())
                if v < c["stop"]:
                    return a, a != ENV.action_space({}), n_sim, 0
                if best is None or v < best[0]:
                    best = (v, a)
            if best is not None and best[0] < 1.0:
                return best[1], best[1] != ENV.action_space({}), n_sim, 0
            pairs = []                                   # nothing safe: fall back to the full expert below
        acts = [c["rlmod"].play(o, t, r) for t, r in pairs]
        Rr = score(o, acts); n_sim += len(acts) + sum(1 for _, r in pairs if r > len(RD)) * (len(RDG) + 1)
        if np.isfinite(Rr).any() and Rr.min() < (c["atkrd"][1] if ATK[0] else 1.0):
            a = acts[int(np.argmin(Rr))]
            return a, a != ENV.action_space({}), n_sim, 0
        fb = 1
    cands = list(A)
    if c["recocand"]:
        cands += b36.reco_and_revert_actions(o, ENV)
    if c["hyb"]:
        od = c["net"].order(o)
        top = [int(i) for i in od[:c["hyb"]]]
        R = np.full(len(cands), np.inf); R[top] = score(o, [cands[i] for i in top]); n_sim += len(top)
        if R.min() >= 1.0:
            fb = 1
            rest = [i for i in range(len(cands)) if i not in top]
            R[rest] = score(o, [cands[i] for i in rest]); n_sim += len(rest)
    else:
        R = score(o, cands); n_sim += len(cands)
    best = int(np.argmin(R)); act, br = cands[best], float(R[best])
    if c["big"] and br >= c["fb"]:
        fb = 1
        Rb = score(o, BIG); n_sim += len(BIG)
        if Rb.min() < br:
            act, br = BIG[int(np.argmin(Rb))], float(Rb.min())
    if c["look2"] and br >= 1.0:
        fb = 1
        gp, _, lp, lq = o.get_forecasted_inj(time_step=1)
        inj = dict(new_gen_p=gp, new_load_p=lp, new_load_q=lq)
        sim = o.get_simulator()
        rank = [i for i in np.argsort(R) if np.isfinite(R[i])]
        subs = lambda a: set(np.flatnonzero(a.get_topological_impact()[1]).tolist())
        best2 = None
        for i in rank[:10]:
            a1 = cands[i]; s1 = sim.predict(a1, **inj); n_sim += 1
            if not s1.converged:
                continue
            sb = subs(a1); r2 = float(s1.current_obs.rho.max())
            for j in rank[:30]:
                a2 = cands[j]
                if j == i or (subs(a2) & sb):
                    continue
                s2 = s1.predict(a2, **inj); n_sim += 1
                if s2.converged:
                    r2 = min(r2, float(s2.current_obs.rho.max()))
            if best2 is None or r2 < best2[0]:
                best2 = (r2, a1)
        if best2 is not None:
            act = best2[1]
    rd_won = False; Rx = np.array([np.inf]); extra = []
    if c["redisp"] and br >= (c["atkrd"][1] if ATK[0] else c["rdtrig"]):
        fb = 1
        top5 = [cands[i] for i in np.argsort(R)[:5] if np.isfinite(R[i])]
        rds = list(RD) + (list(RD2) if c["rd2"] else [])
        if c["rdopt"]:
            rds += rd_opt(o, act); n_sim += len(RDG) + 1
        extra = rds + [t + r for t in top5 for r in rds]
        Rx = score(o, extra); n_sim += len(extra)
        if np.isfinite(Rx).any() and Rx.min() < br:
            act, br, rd_won = extra[int(np.argmin(Rx))], float(Rx.min()), True
    if c["mpc"] and br >= c["mpctrig"]:
        fb = 1
        pool = [(float(R[i]), cands[i]) for i in np.argsort(R)[:c["mpck"]] if np.isfinite(R[i])]
        if c["redisp"] and np.isfinite(Rx).any():
            pool += [(float(Rx[i]), extra[i]) for i in np.argsort(Rx)[:c["mpck"]] if np.isfinite(Rx[i])]
        pool.append((br, act))
        bestv = None
        for r, a in pool:
            sv, rend = rollout_value(a, c["mpc"]); n_sim += c["mpc"]
            key = (-sv, rend, r)
            if bestv is None or key < bestv:
                bestv, act = key, a
    if c["n1"] and br < 1.0 and not rd_won:
        order = [i for i in np.argsort(R)[:c["n1"]] if R[i] < 1.0]
        best_w = None
        for i in order:
            w, k = worst_case(o, cands[i]); n_sim += k
            key = (w, float(R[i]))
            if best_w is None or key < best_w:
                best_w, act = key, cands[i]
    noop = ENV.action_space({})
    return act, act != noop, n_sim, fb


WEEK, WEEK_STARTS = 2016, (0, 2016, 4032, 6045)   # weekly windows "<chronic>#w<k>" (subset testweek), as in week36.py


def run(name):
    base, wk = (name.split("#w") + [None])[:2]
    sid = select(base)
    env, c = ENV, CFG
    env.set_id(sid)
    env.seed(zlib.crc32(name.encode()) % (2**31))
    obs = env.reset()
    max_steps = env.chronics_handler.max_timestep()
    if wk is not None:                                   # weekly window: fast-forward, stop after WEEK steps
        if WEEK_STARTS[int(wk)]:
            env.fast_forward_chronics(WEEK_STARTS[int(wk)]); obs = env.get_obs()
        max_steps = WEEK
    noop = env.action_space({})
    queue = []
    steps = dec = n_act = n_sim = fb = skipped = n_prev = 0; SCOPF_N[0] = 0; UNW_N[0] = 0
    t0 = time.perf_counter()
    # redispatch cost as in the group's evaluate.py (L2RPN-style): sum_g |actual_dispatch_g| * gen_cost_per_MW_g * dt[h]
    hours, price = env.delta_time_seconds / 3600, np.asarray(env.gen_cost_per_MW, dtype=float)
    rd_mwh = rd_cost = 0.0; n_rd_act = 0
    from grid2op.Reward import L2RPNSandBoxScore     # official L2RPN 2020 operational cost (losses + redispatch) per step
    sbx = L2RPNSandBoxScore(); sbx.initialize(env); op_cost = 0.0
    done, info, attacked = False, {}, 0
    alert, alert_left, calm, n_alert, n_trig = False, 0, 0, 0, 0
    ATK[0] = 0
    while not done and not (wk is not None and steps >= WEEK):
        act = noop
        thr = (c["dyn"][0] if alert else c["dyn"][1]) if c["dyn"] else c["thr"]
        n_alert += int(alert)
        if c["base"] == "expert" and obs.rho.max() >= thr:
            queue = []; dec += 1
            act, nz, k, f = decide(obs); n_act += int(nz); n_sim += k; fb += f
        elif c["base"] in ("expert", "reco"):
            if not queue:
                queue = b36.reco_and_revert_actions(obs, env)
                if alert and c["norev"]:                      # high alert: only reconnect lines, keep the agent's topology
                    queue = [a for a in queue if a.get_topological_impact()[1].sum() == 0]
            while queue:
                cand = queue.pop(0)
                if c["saferec"]:
                    so, _, sd, si = obs.simulate(cand); n_sim += 1
                    if sd or si.get("is_illegal") or si.get("exception") or so.rho.max() >= thr or (c["isl"] and isl_bad(obs, so)):
                        skipped += 1
                        continue
                act = cand
                break
        if c["prev"] and c["base"] == "expert" and act == noop and obs.rho.max() < c["thr"] and steps % c["prev"] == 0:
            pa, k = preventive(obs); n_sim += k
            if pa is not None:
                act = pa; n_prev += 1
        if c["n1p"] and (c["rl"] or c["base"] == "expert") and act == noop and c["n1p"] <= obs.rho.max() < thr:
            pa, k = n1_prevent(obs); n_sim += k
            if pa is not None:
                act = pa; n_prev += 1
        if c["unw"] and act == noop and obs.rho.max() < c["unw"]:
            ua, k = unwind(obs, c["unw"]); n_sim += k
            if ua is not None:
                act = ua; UNW_N[0] += 1
        prev_rho = float(obs.rho.max()); prev_status = obs.line_status.copy()
        n_rd_act += int(np.any(act.redispatch != 0))
        obs, _, done, info = env.step(act)
        if not done:
            disp = np.abs(obs.actual_dispatch)
            rd_mwh += float(disp.sum()) * hours; rd_cost += float((disp * price).sum()) * hours
            op_cost += float(sbx(act, env, False, False, False, False))
        if c["atkrd"] and not done:
            ATK[0] = c["atkrd"][0] if (prev_status & ~obs.line_status).any() else max(0, ATK[0] - 1)
        if c["dyn"] and not done:                               # state detection + hysteresis (fully observable signals)
            r = float(obs.rho.max())
            trig = bool((prev_status & ~obs.line_status).any())          # new, unexpected line disconnection
            if c["slope"] and r > c["slope"][0] and r - prev_rho > c["slope"][1]:
                trig = True
            if trig:
                alert, alert_left, calm = True, c["dynk"], 0; n_trig += 1
            elif alert and c["stexit"]:                     # exit decided by grid state, not a fixed duration
                ok = info.get("opponent_attack_line") is None and islands(obs) == (1, 0) and r < c["hyst"][0]
                calm = calm + 1 if ok else 0
                if calm >= c["hyst"][1]:
                    pend = b36.reco_and_revert_actions(obs, env)
                    safe = True
                    if pend:
                        so, _, sd, si = obs.simulate(pend[0]); n_sim += 1
                        safe = not (sd or si.get("is_illegal") or si.get("exception") or so.rho.max() >= c["dyn"][1]
                                    or isl_bad(obs, so))
                    if safe:
                        alert = False
            elif alert:
                alert_left = max(0, alert_left - 1)
                calm = calm + 1 if (obs.line_status.all() and r < c["hyst"][0]) else 0
                if alert_left == 0 and calm >= c["hyst"][1]:
                    alert = False
        attacked += int(info.get("opponent_attack_line") is not None)
        if not done:
            steps += 1
    exc = info.get("exception") or []
    reason = type(exc[0]).__name__ + ": " + str(exc[0])[:160] if exc else ("end of chronic" if steps + 1 >= max_steps or (wk is not None and steps >= WEEK) else "?")
    return dict(chronic=name, steps=steps, max_steps=max_steps, survival=steps / max_steps, decisions=dec, n_actions=n_act,
                n_sim=n_sim, fallbacks=fb, saferec_skipped=skipped, preventive=n_prev, scopf_actions=SCOPF_N[0], unwind_actions=UNW_N[0], redispatch_actions=n_rd_act,
                redispatch_mwh=round(float(rd_mwh), 2), redispatch_cost=round(float(rd_cost), 1),
                redispatch_cost_per_day=round(float(rd_cost) / max(steps / 288, 1e-9), 1), op_cost=round(op_cost, 1), attack_steps=attacked, alert_steps=n_alert, alert_triggers=n_trig,
                last_rho_before=round(prev_rho, 3), last_action_nonnoop=bool(act != noop),
                attack_at_end=info.get("opponent_attack_line") is not None, reason=reason,
                seconds=round(time.perf_counter() - t0, 1))


def main():
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "summary":
        return summary()
    spec, subset, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    tag = sys.argv[4] if len(sys.argv) > 4 else spec.replace(",", "_").replace("=", "").replace(":", "-").replace("/", "-").replace(".pt", "")
    limit = 0
    if ":" in subset:  # smoke test, e.g. val:3 -> first 3 chronics, written to smoke/
        subset, limit = subset.split(":")[0], int(subset.split(":")[1])
    out = os.path.join(HERE, "smoke") if limit else OUT
    os.makedirs(out, exist_ok=True)
    f = f"{out}/{tag}_{subset}.jsonl"
    done = set()
    if os.path.exists(f):
        done = {json.loads(l)["chronic"] for l in open(f) if l.strip()}
    sp = json.load(open(SPLIT))
    allnames = [f"{c}#w{k}" for c in sp["test"] for k in range(len(WEEK_STARTS))] if subset == "testweek" else sp[subset]
    names = [c for c in allnames[: limit or None] if c not in done]
    parse(spec)
    with Pool(n, initializer=init, initargs=(spec,)) as p, open(f, "a") as fh:
        for ep in p.imap_unordered(run, names):
            ep.update(method=spec, subset=subset)
            fh.write(json.dumps(ep) + "\n"); fh.flush()
            print(f"[{tag}] {ep['chronic']} surv={ep['survival']:.3f} {ep['seconds']}s {ep['reason'][:60]}", flush=True)


def summary():
    import glob
    print("| file | method | n | mean survival [bootstrap 95% CI] | completed | sims/decision |")
    print("|---|---|---|---|---|---|")
    for f in sorted(glob.glob(f"{OUT}/*.jsonl")):
        L = [json.loads(l) for l in open(f) if l.strip()]
        if not L:
            continue
        s = np.array([d["survival"] for d in L])
        rng = np.random.default_rng(0); bs = [rng.choice(s, len(s)).mean() for _ in range(2000)]
        dec = sum(d["decisions"] for d in L)
        print(f"| {os.path.basename(f)} | {L[0]['method']} | {len(L)} | {s.mean():.3f} [{np.percentile(bs, 2.5):.3f}, "
              f"{np.percentile(bs, 97.5):.3f}] | {(s >= 0.999).mean():.0%} | {sum(d['n_sim'] for d in L) / max(dec, 1):.1f} |")


if __name__ == "__main__":
    main()
