"""Official ScoreL2RPN2020 formula on the bus36 test split, with our per-chronic opponent seeding (crc32(name)).
  python score36.py ref N             -> do-nothing and reco-powerline(no overflow disconnection) references per test chronic
  python score36.py score f1.jsonl .. -> official per-chronic score (grid2op ScoreL2RPN2020._compute_episode_score,
                                         with the upstream load_p/prod_p typo fixed) for sweep outputs with op_cost
"""
import os, sys, json, zlib, warnings, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); REF = os.path.join(HERE, "results", "score_ref")
MIN_LOSSES_RATIO = 0.7          # ScoreL2RPN2020 default


def one(name):
    out = f"{REF}/{name}.json"
    if os.path.exists(out):
        return
    import sweep
    from grid2op.Reward import L2RPNSandBoxScore
    from grid2op.Agent import RecoPowerlineAgent
    warnings.filterwarnings("ignore")
    if sweep.ENV is None:
        sweep.init("reco")
    env = sweep.ENV; res = {}
    for mode in ("dn", "rp"):
        p = env.parameters; p.NO_OVERFLOW_DISCONNECTION = (mode == "rp"); env.change_parameters(p)
        env.set_id(name); env.seed(zlib.crc32(name.encode()) % (2**31)); obs = env.reset()
        sbx = L2RPNSandBoxScore(); sbx.initialize(env); agent = RecoPowerlineAgent(env.action_space)
        cost, load, prod, done, steps = [], [], [], False, 0
        while not done:
            act = agent.act(obs, 0, False) if mode == "rp" else env.action_space({})
            obs, _, done, info = env.step(act)
            if not done:
                steps += 1; cost.append(float(sbx(act, env, False, False, False, False)))
                load.append(float(obs.load_p.sum())); prod.append(float(obs.gen_p.sum()))
        res[mode] = dict(steps=steps, cost=cost, load=load, prod=prod, max_steps=int(env.chronics_handler.max_timestep()))
    p = env.parameters; p.NO_OVERFLOW_DISCONNECTION = False; env.change_parameters(p)
    json.dump(res, open(out, "w")); print(name, res["dn"]["steps"], res["rp"]["steps"], flush=True)


def ep_score(r, ref, marginal):
    """Official interpolation; ep_loads / ep_losses from the no-overflow reco-powerline run (full horizon)."""
    rp, dn = ref["rp"], ref["dn"]
    loads = np.array(rp["load"]); losses = np.array(rp["prod"]) - loads
    n_played, dn_played = int(r["steps"]), dn["steps"]
    dn_cost = sum(dn["cost"]) + loads[dn_played:].sum() * marginal
    nodisc = sum(rp["cost"])
    cost = r["op_cost"] + loads[n_played:].sum() * marginal
    worst, best = loads.sum() * marginal, losses.sum() * MIN_LOSSES_RATIO
    if dn_played < rp["steps"]:
        return float(np.interp(cost, [best, nodisc, dn_cost, worst], [100.0, 80.0, 0.0, -100.0]))
    return float(np.interp(cost, [best, dn_cost, worst], [100.0, 0.0, -100.0]))


def main():
    os.makedirs(REF, exist_ok=True)
    if sys.argv[1] == "ref":
        sp = json.load(open(os.environ.get("B36_SPLIT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "bus36-MO-v0.json"))))
        with Pool(int(sys.argv[2])) as p:
            p.map(one, sp["test"], chunksize=1)
        return
    import sweep; sweep.init("reco"); marginal = float(np.max(sweep.ENV.gen_cost_per_MW))
    for f in sys.argv[2:]:
        d = {}
        for l in open(f):
            r = json.loads(l); d[r["chronic"]] = r
        sc = [ep_score(r, json.load(open(f"{REF}/{c}.json")), marginal) for c, r in sorted(d.items())
              if "op_cost" in r and os.path.exists(f"{REF}/{c}.json")]
        print(f"{os.path.basename(f)} | n={len(sc)} | score {np.mean(sc):.2f} | survival {np.mean([r['survival'] for r in d.values()]):.3f}")


if __name__ == "__main__":
    main()
