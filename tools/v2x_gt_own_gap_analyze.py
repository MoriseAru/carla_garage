"""Analysis of the shard pickles written by v2x_gt_own_gap_probe.py (HANDOVER 14774, E0-E4).

Offline open-loop numbers only; nothing here ranks models.
- merges the shard pickles of one frame set (glob),
- rebuilds the frame -> (route, frame number) map exactly as the probe did and reads each frame's GT boxes to flag
  frames with a moving GT car (> 1 m/s) within 32 m of ego,
- route-cluster bootstrap (2000 resamples) 95% intervals for per-model differences between conditions and for the
  BridgeDrive - TF++ difference of those differences,
- prints the tables and writes <out>.json.
"""
import argparse, glob, gzip, json, math, os, pickle, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--pkl", required=True, help="glob of shard pickles of one frame set")
ap.add_argument("--root", default="/work/gn21/n21001/carla_garage_data_root")
ap.add_argument("--heldout", type=int, default=0)
ap.add_argument("--nboot", type=int, default=2000)
ap.add_argument("--out", required=True)
a = ap.parse_args()

files = sorted(glob.glob(a.pkl)); parts = [pickle.load(open(f, "rb")) for f in files]
print(f"{len(files)} shards: {files}", flush=True)
MODELS = list(parts[0]["models"]); CONDS = parts[0]["conds"]


def cat(key):
    out = {}
    for m in MODELS:
        out[m] = {}
        for c in CONDS:
            d = {}
            for k in ("l2", "serr", "spd", "col", "colk"): d[k] = np.concatenate([np.asarray(p["R"][m][c][k], np.float64) for p in parts])
            d["path"] = np.concatenate([np.concatenate(p["R"][m][c]["path"]).astype(np.float32) for p in parts])
            out[m][c] = d
    return out


R = cat("R")
FR = {k: np.concatenate([np.asarray(p["FR"][k]) for p in parts]) for k in ("hidden_n", "valid_n", "has_fut", "partner", "lab", "col_exp", "colk_exp")}
ROUTE = sum([list(p["FR"]["route"]) for p in parts], [])
N = len(ROUTE); assert all(len(R[m][c]["l2"]) == N for m in MODELS for c in CONDS)
E1A = {m: {k: np.concatenate([np.asarray(p["E1A"][m][k]) for p in parts]) for k in ("dspd", "dlat")} for m in MODELS}
E4 = {m: {c: {k: np.concatenate([np.asarray(p["E4"][m][c][k]) for p in parts]) for k in ("ck_tok", "ts_tok")} for c in ("gt", "own")} for m in MODELS}
E4d = {m: {k: np.concatenate([np.asarray(p["E4d"][m][k]) for p in parts]) for k in ("ck", "ts")} for m in MODELS}
OWN = {}
for m in MODELS:
    O = {}
    for k in parts[0]["OWN"][m]:
        v = [p["OWN"][m][k] for p in parts]
        O[k] = np.concatenate([np.asarray(x) for x in v]) if isinstance(v[0], list) else sum(v)
    OWN[m] = O

# ---- frame numbers: rebuild the probe's dataset index (same root / filter bypass) ----
sys.path.insert(0, "/work/gn21/n21001/carla_garage/team_code")
import config as cfgmod, data as datamod  # noqa: E402
cfg = cfgmod.GlobalConfig(); cfg.initialize(root_dir=[a.root], setting="all", use_v2x=1, use_v2x_bev=0)
_uj = datamod.ujson
if a.heldout:
    class _PassFilter:
        @staticmethod
        def load(f):
            d = _uj.load(f)
            if isinstance(d, dict) and "scores" in d and "infractions" in d:
                d = dict(d, scores=dict(d["scores"], score_composed=100.0), status="Completed")
            return d
    datamod.ujson = _PassFilter
ds = datamod.CARLA_Data(root=cfg.data_roots, config=cfg, estimate_class_distributions=False, estimate_sem_distribution=False, shared_dict=None, rank=0)
datamod.ujson = _uj
box_path = [str(b[0], encoding="utf-8") for b in ds.boxes]; starts = np.asarray(ds.sample_start)
by_route = {}
for i, p in enumerate(box_path): by_route.setdefault(os.path.dirname(os.path.dirname(p)), []).append(int(starts[i]))
FRAME = []; pos = {}
for r in ROUTE:
    k = pos.get(r, 0); FRAME.append(sorted(by_route[r])[k]); pos[r] = k + 1
assert all(pos[r] == len(by_route[r]) for r in pos), "frame count per route differs from the probe's selection"


def jload(p):
    with gzip.open(p, "rt", encoding="utf-8") as f: return json.load(f)


MOV = np.zeros(N, bool); EGOV = np.zeros(N)
for i, (r, f) in enumerate(zip(ROUTE, FRAME)):
    bx = jload(os.path.join(r, "boxes", f"{f:04}.json.gz"))
    ego = [b for b in bx if b.get("class") == "ego_car"]
    if not ego: continue
    ep = np.asarray(ego[0]["matrix"])[:3, 3] if "matrix" in ego[0] else np.zeros(3); EGOV[i] = float(ego[0].get("speed", 0.0))
    for b in bx:
        if b.get("class") == "car" and "matrix" in b and float(b.get("speed", 0.0)) > 1.0:
            if "matrix" in ego[0]:
                d = np.linalg.norm(np.asarray(b["matrix"])[:3, 3][:2] - ep[:2])
            else:
                d = math.hypot(*b["position"][:2])
            if d <= 32.0: MOV[i] = True; break
print(f"frames {N}, routes {len(set(ROUTE))}; moving GT car within 32 m in {MOV.sum()} frames ({100*MOV.mean():.1f}%); "
      f">=1 hidden GT token in {(FR['hidden_n'] > 0).sum()} frames; expert target speed 0 in {100*np.mean(FR['lab'] < 0.1):.1f}%", flush=True)

# ---- route-cluster bootstrap ----
uroutes = sorted(set(ROUTE)); rid = np.array([uroutes.index(r) for r in ROUTE]); NR = len(uroutes)
rng = np.random.default_rng(0); BOOT = [rng.integers(0, NR, NR) for _ in range(a.nboot)]


def rmean(x, sel):
    """per-route sums / counts of x over the frames in sel (nan excluded)"""
    ok = sel & ~np.isnan(x); s = np.bincount(rid[ok], x[ok], NR); n = np.bincount(rid[ok], minlength=NR).astype(float); return s, n


def est(x, sel):
    s, n = rmean(x, sel); pt = s.sum() / max(n.sum(), 1)
    bs = np.array([s[b].sum() / max(n[b].sum(), 1) for b in BOOT]); return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5), int(n.sum())


def fmt(t, scale=1.0, d=3):
    return f"{scale*t[0]:+.{d}f} [{scale*t[1]:+.{d}f}, {scale*t[2]:+.{d}f}]"


def dpath(m, c, ref):
    return np.linalg.norm(R[m][c]["path"] - R[m][ref]["path"], axis=-1).mean(1).astype(np.float64)


def dlat(m, c, ref):
    return (np.abs(R[m][c]["path"][..., 1] - R[m][ref]["path"][..., 1]).max(1) > 0.5).astype(np.float64)


SUBS = {"all": np.ones(N, bool), "moving32": MOV, "hidden>=1": FR["hidden_n"] > 0}
MET = [("l2", 1.0, "path L2 [m]"), ("serr", 1.0, "|speed - label| [m/s]"), ("col", 100.0, "collision proxy, const. speed [%]"), ("colk", 100.0, "collision proxy, kinematic [%]")]
res = {"frames": N, "routes": NR, "moving32_frames": int(MOV.sum()), "hidden_frames": int((FR["hidden_n"] > 0).sum()), "E0": {}, "E2": {}, "E1b": {}, "E3": {}, "E1a": {}, "E4": {}, "own": {}}

print("\n=== E0 / E2: condition means, and differences (route-cluster bootstrap 95%) ===")
for sname, sel in SUBS.items():
    res["E0"][sname] = {}
    print(f"\n-- subset {sname}: {int(sel.sum())} frames --")
    for mk, scale, lab in MET:
        res["E0"][sname][mk] = {}
        line = f"  {lab:34s}"
        for m in MODELS:
            mm = {c: est(R[m][c][mk], sel) for c in ("gt", "gtvis", "own", "none")}
            dg = est(R[m]["own"][mk] - R[m]["gt"][mk], sel); dv = est(R[m]["gtvis"][mk] - R[m]["gt"][mk], sel)
            dn = est(R[m]["none"][mk] - R[m]["own"][mk], sel)
            res["E0"][sname][mk][m] = dict(means={c: v[0] * scale for c, v in mm.items()}, own_minus_gt=[v * scale for v in dg[:3]], gtvis_minus_gt=[v * scale for v in dv[:3]],
                                           none_minus_own=[v * scale for v in dn[:3]], n=dg[3])
            line += f" | {m}: gt {scale*mm['gt'][0]:.3f} vis {scale*mm['gtvis'][0]:.3f} own {scale*mm['own'][0]:.3f} none {scale*mm['none'][0]:.3f}; own-gt {fmt(dg, scale)}; vis-gt {fmt(dv, scale)}; none-own {fmt(dn, scale)}"
        if len(MODELS) == 2:
            mt, mb = MODELS
            dd = est((R[mb]["own"][mk] - R[mb]["gt"][mk]) - (R[mt]["own"][mk] - R[mt]["gt"][mk]), sel)
            dv2 = est((R[mb]["gtvis"][mk] - R[mb]["gt"][mk]) - (R[mt]["gtvis"][mk] - R[mt]["gt"][mk]), sel)
            res["E0"][sname][mk]["bd_minus_tfpp_of_own_minus_gt"] = [v * scale for v in dd[:3]]
            res["E0"][sname][mk]["bd_minus_tfpp_of_gtvis_minus_gt"] = [v * scale for v in dv2[:3]]
            line += f" | {mb}-{mt} of (own-gt) {fmt(dd, scale)}; of (vis-gt) {fmt(dv2, scale)}"
        print(line)
    if sname == "all" or True:
        for m in MODELS:   # output change own vs gt (no label needed)
            dp = est(dpath(m, "own", "gt"), sel); dsp = est(np.abs(R[m]["own"]["spd"] - R[m]["gt"]["spd"]), sel)
            dpv = est(dpath(m, "gtvis", "gt"), sel); dsv = est(np.abs(R[m]["gtvis"]["spd"] - R[m]["gt"]["spd"]), sel)
            res["E2"].setdefault(sname, {})[m] = dict(dpath_own_gt=dp[:3], dspd_own_gt=dsp[:3], dpath_vis_gt=dpv[:3], dspd_vis_gt=dsv[:3])
            print(f"  {m}: output change vs gt: own dPath {fmt(dp)} m, |dSpd| {fmt(dsp)} m/s; gtvis dPath {fmt(dpv)} m, |dSpd| {fmt(dsv)} m/s")

print("\n=== E1b: input swap (partner = same route, 8 frames earlier), output change vs gt; frames with a partner only ===")
HPm = FR["partner"].astype(bool)
for c in ("sw_tok", "sw_sens", "sw_tp"):
    for m in MODELS:
        dp = est(dpath(m, c, "gt"), HPm); dsp = est(np.abs(R[m][c]["spd"] - R[m]["gt"]["spd"]), HPm)
        ds2 = est((np.abs(R[m][c]["spd"] - R[m]["gt"]["spd"]) > 2.0).astype(float), HPm); dl = est(dlat(m, c, "gt"), HPm)
        res["E1b"].setdefault(c, {})[m] = dict(dpath=dp[:3], dspd=dsp[:3], dspd_gt2=ds2[:3], lat05=dl[:3], n=dp[3])
        print(f"  {c:8s} {m:5s} n={dp[3]}: dPath {fmt(dp)} m, |dSpd| {fmt(dsp)} m/s, |dSpd|>2 {fmt(ds2, 100, 1)}%, lateral>0.5 m {fmt(dl, 100, 2)}%")

print("\n=== E3: noise dose (noise applied to the visible GT set), change vs gtvis ===")
NC = [c for c in CONDS if c.startswith("n_")]
for m in MODELS:
    res["E3"][m] = {}
    for c in NC:
        dsp = est(np.abs(R[m][c]["spd"] - R[m]["gtvis"]["spd"]), SUBS["all"]); dp = est(dpath(m, c, "gtvis"), SUBS["all"])
        de = est(R[m][c]["serr"] - R[m]["gtvis"]["serr"], SUBS["all"]); dk = est(R[m][c]["colk"] - R[m]["gtvis"]["colk"], SUBS["all"])
        res["E3"][m][c] = dict(dspd=dsp[:3], dpath=dp[:3], dserr=de[:3], dcolk=[v * 100 for v in dk[:3]])
        print(f"  {m:5s} {c:11s}: |dSpd| {fmt(dsp)} m/s, dPath {fmt(dp)} m, d|spd err| {fmt(de)} m/s, d colk {fmt(dk, 100, 2)} pp")
    dsp = est(np.abs(R[m]["own"]["spd"] - R[m]["gtvis"]["spd"]), SUBS["all"]); de = est(R[m]["own"]["serr"] - R[m]["gtvis"]["serr"], SUBS["all"])
    res["E3"][m]["own"] = dict(dspd=dsp[:3], dserr=de[:3])
    print(f"  {m:5s} {'own':11s}: |dSpd| {fmt(dsp)} m/s, d|spd err| {fmt(de)} m/s   (own vs gtvis)")

print("\n=== own-token error (4 Hz tracker) ===")
for m in MODELS:
    O = OWN[m]; pc = lambda v, q: float(np.percentile(v, q)) if len(v) else float("nan")
    own = dict(tokens_per_frame=float(np.mean(O["ntok"])), precision=O["matched"] / max(O["tokens"], 1), pos_med=pc(O["pos"], 50), pos_p90=pc(O["pos"], 90),
               spd_abs_med=pc(np.abs(O["spd"]), 50), spd_abs_p90=pc(np.abs(O["spd"]), 90), flip=O["flip"] / max(O["matched"], 1),
               recall_vis=O["vis_hit"] / max(O["vis_gt"], 1), recall_hid=O["hid_hit"] / max(O["hid_gt"], 1), n_vis=int(O["vis_gt"]), n_hid=int(O["hid_gt"]), matched=int(O["matched"]))
    res["own"][m] = own
    print(f"  {m}: {own}")

print("\n=== E1a single-slot removal and E4 attention ===")
for m in MODELS:
    d, l = E1A[m]["dspd"], E1A[m]["dlat"]
    res["E1a"][m] = dict(n=len(d), dspd_gt05=float(np.mean(d > 0.5)), dspd_gt2=float(np.mean(d > 2)), dlat_gt05=float(np.mean(l > 0.5)), dlat_p99=float(np.percentile(l, 99)))
    res["E4"][m] = {c: {k: float(np.nanmean(v)) for k, v in E4[m][c].items()} for c in ("gt", "own")}
    res["E4"][m]["dq_rel"] = {k: float(np.nanmean(v)) for k, v in E4d[m].items()}
    print(f"  {m}: E1a {res['E1a'][m]}; E4 {res['E4'][m]}")

res["expert_col"] = float(np.nanmean(FR["col_exp"])); res["expert_colk"] = float(np.nanmean(FR["colk_exp"]))
print(f"\nexpert collision proxy: const {100*res['expert_col']:.2f}%, kinematic {100*res['expert_colk']:.2f}%")
json.dump(res, open(a.out + ".json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
print(f"wrote {a.out}.json\nGAP_ANALYZE_DONE")
