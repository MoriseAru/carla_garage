"""Read-only offline probe (LOCAL HANDOVER 14774): why does BridgeDrive gain more than TF++ from GT tokens over own tokens?
  python tools/v2x_gt_own_gap_probe.py --root /work/gn21/n21001/carla_garage_data_root --routes 60 [--out tmp/gap_probe]
Frames: every frame (in time order) of --routes routes drawn with a seeded permutation (seed 0) from the TF++ dataset
(setting 'all', augmentation off: the closed-loop distribution; these routes are also training routes -- there is no
held-out split of PDM-Lite data on miyabi). Both models see exactly the same frames and, per condition, the same tokens.
Models: tfpp = tfpp_v2x_000 (TF++ token model), bd = tfpp_bdv2x_000 (BridgeDrive token model, zero_last_y=1 as in closed
loop, BD_ZERO_LAST_Y=1). The bridge head samples noise once; every forward of a batch uses the same torch seed, so a
difference between conditions is caused by the tokens, not by the sampling.
Token conditions (K = 16 nearest, v2x_radius 64 m, built like the agent):
  gt      = simulator tokens of all vehicles within 64 m (closed-loop V2X_RATE=1.0)
  gtvis   = gt restricted to vehicles with > v2x_hidden_pts ego-lidar points (closed-loop V2X_TOKENS=visible)
  own     = the model's OWN detections (its detection head + the agent's NMS), tracked by v2x_features.SelfTokenTracker
            over the route's frames (closed-loop V2X_RATE=0 V2X_SELF=1). Data frames are 4 Hz (data_save_freq 5 at 20 fps),
            the agent runs at 20 Hz, so the tracker's frame-count parameters are converted to the same TIME constants:
            dt 0.25 s, window 3 frames (0.75 s; closed loop 10 x 0.05 = 0.5 s, 2 frames would give no least-squares
            fit), min_pts 2, min_hits 2 (0.5 s; closed loop 5 x 0.05 = 0.25 s), max_miss 1 (0.25 s; closed loop 0.1 s),
            gate 2.5 m. Detections of frame t are added before the tokens of t are read (latency 0; closed loop 0.05 s;
            a 1-frame latency here would be 0.25 s). The measured own-token error is reported next to the closed-loop
            replay numbers so the reader can judge how close this is.
  none    = all slots null (rate 0, no self-tokens)
  E3 noise on gtvis (each alone): pos N(0, s) s = 0.25/0.5/1.0 m; speed N(0, s) s = 0.5/1/2 m/s (clipped at 0);
            heading flip (+180 deg) with p = 2/5/10 %; miss (drop) p = 5/10/20 %; false positive: with p = 5/10 % per
            frame one extra car token at a uniform position in +-32 m, uniform heading, speed U(0, 8) m/s. Noise rng seed 0.
  E1a     = gt with one valid slot nulled at a time (all valid slots of every frame)
  E1b     = input swap with the same route's frame 8 earlier (2 s; a route's first 8 frames are left out): tokens (gt of the other frame),
            sensors (rgb + lidar of the other frame; tokens and the rest kept), target point (+ next target point).
Outputs per frame, model and condition: 10 checkpoints (path) and the decoded target speed (closed-loop rule: 0 if
P(stop) > brake_uncertainty_threshold, else the expectation). Metrics:
  path L2 = mean over the 10 checkpoints of || pred - expert route ||; speed err = | decoded - expert two-hot speed |;
  collision proxy = the ego box (ego_extent) rolled along the predicted path at the decoded speed overlaps (oriented-box
  SAT) a GT car box of the future frames at +2.0 / +2.5 / +3.0 s (frames +8 / +10 / +12; the car's real future pose,
  i.e. non-reactive); frames whose +3 s frame does not exist are left out of this metric.
  lateral shift (E1a) = max over the 10 checkpoints of | dy | between the two conditions; speed change = | d decoded |.
E4 (trunk read-out): forward hooks on net.join (the 6-layer decoder of the 11 queries = 10 checkpoint + 1 speed query);
  attention share of each query group on the valid token keys (heads and layers averaged), for gt and own; and the
  relative change of the join output || q_gt - q_own || / || q_own || per query group.
Writes <out>_raw.npz (per-frame arrays) and <out>.json + a printed table. Offline numbers are mechanism descriptions; whether
they explain the closed-loop gap is judged by E0 (see the HANDOVER section).
"""
import argparse, gzip, json, math, os, sys, time
import numpy as np, torch, ujson, jsonpickle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "team_code"))
import config as cfgmod, data as datamod, model as modmod, v2x_features as V, transfuser_utils as t_u  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="/work/gn21/n21001/carla_garage_data_root")
ap.add_argument("--tfpp", default="/work/gn21/n21001/carla_garage_runs/tfpp_v2x_000")
ap.add_argument("--bd", default="/work/gn21/n21001/carla_garage_runs/tfpp_bdv2x_000")
ap.add_argument("--routes", type=int, default=60); ap.add_argument("--route_offset", type=int, default=0)
ap.add_argument("--bs", type=int, default=16); ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--max_frames", type=int, default=0, help="smoke: stop after this many frames (0 = all)")
ap.add_argument("--skip_e1a", type=int, default=0)
ap.add_argument("--heldout", type=int, default=0, help="1: --root holds only the 286 routes the expert-quality filter drops (data.py:101-117), never "
                "trained on by either model; the filter is bypassed while the index is built (as v2x_token_path_speed_probe --heldout)")
ap.add_argument("--merge", default="", help="glob of shard .pkl files: merge them and summarise (no model, no GPU)")
ap.add_argument("--out", default="/work/gn21/n21001/V2XState_Real/tmp/gap_probe")
a = ap.parse_args(); dev = "cuda"; t0 = time.time()
if a.merge: CONDS = None  # set from the pickles


def load(run_dir):
    cfg = cfgmod.GlobalConfig(); saved = jsonpickle.decode(open(os.path.join(run_dir, "config.json")).read()); cfg.__dict__.update(saved.__dict__)
    net = modmod.LidarCenterNet(cfg); ck = sorted(f for f in os.listdir(run_dir) if f.startswith("model_") and f.endswith(".pth"))[-1]
    net.load_state_dict(torch.load(os.path.join(run_dir, ck), map_location="cpu"), strict=True); net.to(dev).eval()
    print(f"loaded {run_dir}/{ck} (strict)", flush=True); return cfg, net


def summary():
    nanm = lambda v: float(np.nanmean(v)) if len(v) else float("nan")
    pct = lambda v, q: float(np.percentile(v, q)) if len(v) else float("nan")
    res = {"frames": n, "routes": NROUTES, "det_feat_maxdiff_tfpp_vs_bd": det_diff, "elapsed_s": ELAPSED, "models": {}}
    print(f"\nframes {n}, routes {NROUTES}; frames with the +3 s future frame (collision proxy) {int(np.sum(FR['has_fut']))}; "
          f"valid gt tokens/frame {np.mean(FR['valid_n']):.2f}, of them hidden {np.mean(FR['hidden_n']):.2f}")
    print(f"collision proxy of the EXPERT (label route at the label speed): constant {100*nanm(FR['col_exp']):.2f}%, from current speed {100*nanm(FR['colk_exp']):.2f}%")
    res["col_expert"] = nanm(FR["col_exp"]); res["colk_expert"] = nanm(FR["colk_exp"])
    print(f"detection features, max |tfpp - bd| = {det_diff:.3e} ({'same detector' if det_diff == 0 else 'detectors DIFFER'})")
    for m in MODELS:
        rm = {}
        for c in CONDS:
            Rm = R[m][c]; rm[c] = dict(l2=nanm(Rm["l2"]), serr=nanm(Rm["serr"]), spd=nanm(Rm["spd"]), col=nanm(Rm["col"]), colk=nanm(Rm["colk"]), n_col=int(np.sum(~np.isnan(Rm["col"]))))
        P = {c: np.concatenate(R[m][c]["path"]).astype(np.float32) for c in CONDS}; SP = {c: np.array(R[m][c]["spd"]) for c in CONDS}
        HP_ = np.array(FR["partner"], dtype=bool)
        for c in CONDS:   # output deviation from gtvis (E3) and from gt (E1b / E2); swap rows only on frames that have a partner
            sl = HP_ if c.startswith("sw_") else np.ones_like(HP_)
            if c.startswith("sw_"):
                for k_ in ("l2", "serr", "spd", "col", "colk"): rm[c][k_] = nanm(np.array(R[m][c][k_])[sl])
                rm[c]["n"] = int(sl.sum())
            for ref in ("gtvis", "gt"):
                rm[c][f"dpath_{ref}"] = float(np.linalg.norm(P[c][sl] - P[ref][sl], axis=-1).mean()); rm[c][f"dspd_{ref}"] = float(np.abs(SP[c][sl] - SP[ref][sl]).mean())
                rm[c][f"lat05_{ref}"] = float((np.abs(P[c][sl][..., 1] - P[ref][sl][..., 1]).max(1) > 0.5).mean())
        O = OWN[m]
        own = dict(tokens_per_frame=float(np.mean(O["ntok"])), precision=O["matched"] / max(O["tokens"], 1), pos_med=pct(O["pos"], 50), pos_p90=pct(O["pos"], 90),
                   spd_abs_med=pct(np.abs(O["spd"]), 50), spd_abs_p90=pct(np.abs(O["spd"]), 90), flip_rate=O["flip"] / max(O["matched"], 1),
                   recall_vis=O["vis_hit"] / max(O["vis_gt"], 1), recall_hid=O["hid_hit"] / max(O["hid_gt"], 1), n_vis=O["vis_gt"], n_hid=O["hid_gt"])
        e1a = dict(n=len(E1A[m]["dspd"]), dspd_gt05=float(np.mean(np.array(E1A[m]["dspd"]) > 0.5)) if E1A[m]["dspd"] else None,
                   dspd_gt2=float(np.mean(np.array(E1A[m]["dspd"]) > 2.0)) if E1A[m]["dspd"] else None,
                   dlat_gt05=float(np.mean(np.array(E1A[m]["dlat"]) > 0.5)) if E1A[m]["dlat"] else None)
        e4 = {c: {k: nanm(v) for k, v in E4[m][c].items()} for c in ("gt", "own")}; e4["dq_rel"] = {k: nanm(v) for k, v in E4d[m].items()}
        res["models"][m] = dict(cond=rm, own=own, e1a=e1a, e4=e4)
        print(f"\n===== {m} =====")
        print(f"  own tokens: {own['tokens_per_frame']:.2f}/frame, precision {own['precision']:.3f}, pos err median {own['pos_med']:.2f} p90 {own['pos_p90']:.2f} m, "
              f"|speed err| median {own['spd_abs_med']:.2f} p90 {own['spd_abs_p90']:.2f} m/s, flips {100*own['flip_rate']:.1f}%, recall visible {own['recall_vis']:.3f} (n={own['n_vis']}) hidden {own['recall_hid']:.3f} (n={own['n_hid']})")
        print(f"  {'cond':12s} {'pathL2':>7s} {'spdErr':>7s} {'spd':>6s} {'col%':>6s} {'colk%':>6s} {'dPath(gtvis)':>12s} {'dSpd(gtvis)':>11s} {'dPath(gt)':>9s} {'dSpd(gt)':>8s} {'lat>0.5(gt)%':>12s}")
        for c in CONDS:
            v = rm[c]
            print(f"  {c:12s} {v['l2']:7.3f} {v['serr']:7.3f} {v['spd']:6.2f} {100*v['col']:6.2f} {100*v['colk']:6.2f} {v['dpath_gtvis']:12.3f} {v['dspd_gtvis']:11.3f} {v['dpath_gt']:9.3f} {v['dspd_gt']:8.3f} {100*v['lat05_gt']:12.2f}")
        print(f"  E1a single-slot removal (n={e1a['n']} frame-slots): |dSpeed| > 0.5 {e1a['dspd_gt05']}, > 2 {e1a['dspd_gt2']}; lateral shift > 0.5 m {e1a['dlat_gt05']}")
        print(f"  E4 attention share on valid tokens: gt ck {e4['gt']['ck_tok']:.3f} ts {e4['gt']['ts_tok']:.3f}; own ck {e4['own']['ck_tok']:.3f} ts {e4['own']['ts_tok']:.3f}; "
              f"||q_gt - q_own||/||q_own|| ck {e4['dq_rel']['ck']:.3f} ts {e4['dq_rel']['ts']:.3f}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    print(f"\nwrote {a.out}.json; {ELAPSED:.0f} s\nGAP_PROBE_DONE")


if a.merge:   # combine the shard pickles of one frame set (--out <prefix>_s*) and print / write the merged tables
    import glob, pickle
    parts = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(a.merge))]
    print(f"merging {len(parts)} shards: {sorted(glob.glob(a.merge))}", flush=True)
    st = parts[0]
    def _cat(x, y):
        if isinstance(x, dict): return {k: _cat(x[k], y[k]) for k in x}
        if isinstance(x, list): return x + y
        return x + y   # int counters
    for q in parts[1:]:
        for k in ("R", "E1A", "E4", "E4d", "OWN", "FR"): st[k] = _cat(st[k], q[k])
    R, E1A, E4, E4d, OWN, FR = (st[k] for k in ("R", "E1A", "E4", "E4d", "OWN", "FR"))
    n = sum(q["n"] for q in parts); NROUTES = sum(q["nroutes"] for q in parts); det_diff = max(q["det_diff"] for q in parts)
    ELAPSED = sum(q["elapsed"] for q in parts); CONDS = st["conds"]; MODELS = {m: None for m in st["models"]}
    summary(); sys.exit(0)


cfg_t, net_t = load(a.tfpp); cfg_b, net_b = load(a.bd)
assert getattr(cfg_b, "use_bridgedrive", 0) and cfg_t.use_v2x and cfg_b.use_v2x
net_b.bridgedrive_head.zero_last_y = True
MODELS = {"tfpp": (cfg_t, net_t), "bd": (cfg_b, net_b)}
cfg_t.initialize(root_dir=[a.root], setting="all", use_v2x=1, use_v2x_bev=0)
cfg_t.augment_percentage = 0.0; cfg_t.use_color_aug = 0; cfg_t.lidar_aug_prob = 0.0
_ujson = datamod.ujson
if a.heldout:
    class _PassFilter:   # results.json reports a perfect expert so data.py keeps the route; every other json is untouched
        @staticmethod
        def load(f):
            d = _ujson.load(f)
            if isinstance(d, dict) and "scores" in d and "infractions" in d:
                d = dict(d, scores=dict(d["scores"], score_composed=100.0), status="Completed")
            return d
    datamod.ujson = _PassFilter
ds = datamod.CARLA_Data(root=cfg_t.data_roots, config=cfg_t, estimate_class_distributions=False, estimate_sem_distribution=False, shared_dict=None, rank=0)
datamod.ujson = _ujson
K, L = cfg_t.v2x_k, cfg_t.predict_checkpoint_len; HALF = float(cfg_t.max_x); HP = int(cfg_t.v2x_hidden_pts); RAD = float(cfg_t.v2x_radius)
TS = torch.tensor(cfg_t.target_speeds, dtype=torch.float32); BRK = float(cfg_t.brake_uncertainty_threshold)
EX, EY = float(cfg_t.ego_extent_x), float(cfg_t.ego_extent_y)

# ---- frames: all frames of the selected routes, in time order ----
box_path = [str(b[0], encoding="utf-8") for b in ds.boxes]; starts = np.asarray(ds.sample_start)
route_of = [os.path.dirname(os.path.dirname(p)) for p in box_path]
routes = sorted(set(route_of)); g = torch.Generator().manual_seed(0); perm = torch.randperm(len(routes), generator=g).tolist()
sel = [routes[i] for i in perm[a.route_offset: a.route_offset + a.routes]]; sel_set = set(sel)
by_route = {r: [] for r in sel}
for i, r in enumerate(route_of):
    if r in sel_set: by_route[r].append(i)
order = []
for r in sel: order += sorted(by_route[r], key=lambda i: starts[i])
if a.max_frames: order = order[: a.max_frames]
pos_in = {i: k for k, i in enumerate(order)}
print(f"dataset {len(ds)} frames / {len(routes)} routes; selected {len(sel)} routes, {len(order)} frames", flush=True)
# swap partner: same route, 8 frames later (or earlier)
partner = {}
for r in sel:
    ids = [i for i in sorted(by_route[r], key=lambda i: starts[i]) if i in pos_in]
    for k, i in enumerate(ids):
        partner[i] = ids[k - 8] if k >= 8 else None   # 8 frames EARLIER (already loaded in this single pass); none for a route's first 8 frames
dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, order), batch_size=a.bs, shuffle=False, num_workers=a.workers)


def jload(p):
    with gzip.open(p, "rt", encoding="utf-8") as f: return ujson.load(f)


def ego_pose(i):
    m = jload(os.path.join(route_of[i], "measurements", f"{starts[i]:04}.json.gz"))
    em = np.asarray(m["ego_matrix"], dtype=np.float64); return em, math.atan2(em[1, 0], em[0, 0])


def future_cars(i, em):
    """GT car boxes of frames +8/+10/+12 in the CURRENT ego frame: list per horizon of (x, y, yaw, ex, ey); None if missing."""
    out = []
    for dk in (8, 10, 12):
        p = os.path.join(route_of[i], "boxes", f"{starts[i] + dk:04}.json.gz")
        if not os.path.exists(p): return None
        cars = []
        for b in jload(p):
            if b.get("class") != "car" or "matrix" not in b: continue
            mw = np.asarray(b["matrix"], dtype=np.float64)
            r = em[:3, :3].T @ (mw[:3, 3] - em[:3, 3]); yaw = math.atan2(mw[1, 0], mw[0, 0]) - math.atan2(em[1, 0], em[0, 0])
            cars.append((r[0], r[1], V.wrap_angle(yaw), b["extent"][0], b["extent"][1]))
        out.append(cars)
    return out


def corners(x, y, yaw, ex, ey):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[x + c * dx - s * dy, y + s * dx + c * dy] for dx, dy in ((ex, ey), (ex, -ey), (-ex, -ey), (-ex, ey))])


def overlap(A, B):
    for P in (A, B):
        for k in range(4):
            e = P[(k + 1) % 4] - P[k]; n = np.array([-e[1], e[0]])
            pa, pb = A @ n, B @ n
            if pa.max() < pb.min() or pb.max() < pa.min(): return False
    return True


def travel(v0, vt, t, acc=3.0, dec=6.0):
    """Distance after t s starting at v0 and moving towards vt with |a| <= acc (speeding up) / dec (slowing down)."""
    a_ = acc if vt >= v0 else -dec; tr = min(t, abs(vt - v0) / abs(a_)) if a_ != 0 else 0.0
    return v0 * tr + 0.5 * a_ * tr * tr + vt * (t - tr)


def rollout(path, s):
    """Ego pose after travelling s m along the polyline origin -> path (extrapolated linearly past the last point)."""
    pts = np.vstack([[0.0, 0.0], path])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    for k, ln in enumerate(seg):
        if s <= ln or k == len(seg) - 1:
            d = (pts[k + 1] - pts[k]) / max(ln, 1e-6); p = pts[k] + d * s
            return p[0], p[1], math.atan2(d[1], d[0])
        s -= ln


def collides(path, v, fut, v0=None):
    """v0 None: constant speed v from t = 0; else start at the ego's current speed v0 and approach v (travel())."""
    if fut is None: return np.nan
    for t, cars in zip((2.0, 2.5, 3.0), fut):
        x, y, h = rollout(path, v * t if v0 is None else travel(v0, v, t)); E = corners(x, y, h, EX, EY)
        for c in cars:
            if math.hypot(c[0] - x, c[1] - y) > 8.0: continue
            if overlap(E, corners(*c)): return 1.0
    return 0.0


def build(rows):
    """rows of (x, y, yaw, speed, length) in the ego frame -> nearest-K (K, 7) states + mask, radius v2x_radius."""
    cands = sorted(((math.hypot(r[0], r[1]), V._state(r[0], r[1], r[2], max(0.0, r[3]), r[4])) for r in rows if math.hypot(r[0], r[1]) <= RAD), key=lambda t: t[0])
    s = np.zeros((K, V.STATE_DIM), np.float32); m = np.zeros((K,), np.float32)
    for j, (_, v) in enumerate(cands[:K]): s[j], m[j] = v, 1.0
    return s, m


def gt_rows(st, mk, hid=None, vis_only=False):
    out = []
    for j in range(K):
        if mk[j] < 0.5: continue
        if vis_only and hid[j] > 0.5: continue
        r = st[j]; out.append((float(r[0]) * 32, float(r[1]) * 32, math.atan2(float(r[5]), float(r[4])), math.hypot(float(r[2]), float(r[3])) * 10, float(r[6]) * 5))
    return out


def decode_speed(logits):
    pr = torch.softmax(logits.float().cpu(), 1)
    return torch.where(pr[:, 0] > BRK, torch.zeros(pr.shape[0]), (pr * TS).sum(1))


def decode_dets(net, cfg, feats, i):
    boxes = net.convert_features_to_bb_metric(tuple(None if f is None else f[i:i + 1] for f in feats))
    boxes = t_u.non_maximum_suppression([boxes], cfg.iou_treshold_nms)
    return [b for b in boxes if int(round(float(b[7]))) in (0, 4)]


def hook_join(net):
    store = {"attn": [], "out": None}
    for layer in net.join.layers:
        orig = layer.multihead_attn.forward
        def wrapped(*args, _orig=orig, **kw):
            kw["need_weights"] = True; kw["average_attn_weights"] = True; o = _orig(*args, **kw); store["attn"].append(o[1].detach()); return o
        layer.multihead_attn.forward = wrapped
    net.join.register_forward_hook(lambda m, inp, o: store.__setitem__("out", o.detach()))
    return store


STORES = {k: hook_join(net) for k, (_, net) in MODELS.items()}
NOISE = [("pos", s) for s in (0.25, 0.5, 1.0)] + [("spd", s) for s in (0.5, 1.0, 2.0)] + [("flip", p) for p in (0.02, 0.05, 0.10)] + \
        [("miss", p) for p in (0.05, 0.10, 0.20)] + [("fp", p) for p in (0.05, 0.10)]
NCONDS = [f"n_{k}{v:g}" for k, v in NOISE]
CONDS = ["gt", "gtvis", "own", "none"] + NCONDS + ["sw_tok", "sw_sens", "sw_tp"]
rng = np.random.default_rng(0)


def noisy(rows, kind, v):
    out = []
    for (x, y, yaw, spd, ln) in rows:
        if kind == "pos": x, y = x + rng.normal(0, v), y + rng.normal(0, v)
        elif kind == "spd": spd = max(0.0, spd + rng.normal(0, v))
        elif kind == "flip" and rng.random() < v: yaw = V.wrap_angle(yaw + math.pi)
        elif kind == "miss" and rng.random() < v: continue
        out.append((x, y, yaw, spd, ln))
    if kind == "fp" and rng.random() < v:
        out.append((rng.uniform(-HALF, HALF), rng.uniform(-HALF, HALF), rng.uniform(-math.pi, math.pi), rng.uniform(0, 8), 4.5))
    return out


# ---- per-frame records ----
R = {m: {c: {"l2": [], "spd": [], "serr": [], "col": [], "colk": [], "path": []} for c in CONDS} for m in MODELS}
E1A = {m: {"dspd": [], "dlat": []} for m in MODELS}          # one entry per (frame, removed valid slot)
E4 = {m: {c: {"ck_tok": [], "ts_tok": []} for c in ("gt", "own")} for m in MODELS}
E4d = {m: {"ck": [], "ts": []} for m in MODELS}
OWN = {m: {"pos": [], "spd": [], "flip": 0, "matched": 0, "tokens": 0, "vis_gt": 0, "vis_hit": 0, "hid_gt": 0, "hid_hit": 0, "ntok": []} for m in MODELS}
FR = {"hidden_n": [], "valid_n": [], "has_fut": [], "partner": [], "lab": [], "col_exp": [], "colk_exp": []}
trackers = {m: None for m in MODELS}; trk_route = {m: None for m in MODELS}; step = 0; det_diff = 0.0; n = 0
cache = {}   # dataset index -> (rgb, lidar, tp, tpn, gt states, gt mask) of frames, for the swap partners (kept for 9 frames)

with torch.no_grad():
    for bi, data in enumerate(dl):
        idxs = order[bi * a.bs: bi * a.bs + data["rgb"].shape[0]]; bs = len(idxs)
        rgb = data["rgb"].to(dev, dtype=torch.float32); lidar = data["lidar"].to(dev, dtype=torch.float32)
        tp = data["target_point"].to(dev, dtype=torch.float32); tpn = data["target_point_next"].to(dev, dtype=torch.float32) if cfg_t.two_tp_input else None
        vel = data["speed"].to(dev, dtype=torch.float32).unsqueeze(1); cmd = data["command"].to(dev, dtype=torch.float32)
        route = data["route"][:, :L].float(); lab = (data["target_speed_twohot"].float() * TS[None]).sum(1)
        st = data["coop_states"].float(); mk = data["coop_mask"].float(); hid = data["coop_hidden"].float()
        for k_, i in enumerate(idxs): cache[i] = (data["rgb"][k_], data["lidar"][k_], data["target_point"][k_], data["target_point_next"][k_] if cfg_t.two_tp_input else None, st[k_], mk[k_])
        poses = [ego_pose(i) for i in idxs]; futs = [future_cars(i, poses[k_][0]) for k_, i in enumerate(idxs)]
        v0s = data["speed"].float().tolist()
        FR["col_exp"] += [collides(route[k_].numpy(), float(lab[k_]), futs[k_]) for k_ in range(bs)]
        FR["colk_exp"] += [collides(route[k_].numpy(), float(lab[k_]), futs[k_], v0s[k_]) for k_ in range(bs)]
        FR["lab"] += lab.tolist(); FR["partner"] += [partner.get(i) is not None for i in idxs]; FR["hidden_n"] += (mk * hid).sum(1).tolist(); FR["valid_n"] += mk.sum(1).tolist(); FR["has_fut"] += [f is not None for f in futs]
        kw = dict(rgb=rgb, lidar_bev=lidar, target_point=tp, ego_vel=vel, command=cmd, target_point_next=tpn)
        # token sets shared by both models (own is per model)
        S = {c: np.zeros((bs, K, V.STATE_DIM), np.float32) for c in CONDS}; M = {c: np.zeros((bs, K), np.float32) for c in CONDS}
        for k_ in range(bs):
            S["gt"][k_], M["gt"][k_] = st[k_].numpy(), mk[k_].numpy()
            vis = gt_rows(st[k_].numpy(), mk[k_].numpy(), hid[k_].numpy(), vis_only=True)
            S["gtvis"][k_], M["gtvis"][k_] = build(vis)
            for (kind, v), c in zip(NOISE, NCONDS): S[c][k_], M[c][k_] = build(noisy(vis, kind, v))
            p = partner.get(idxs[k_])
            if p is not None: S["sw_tok"][k_], M["sw_tok"][k_] = cache[p][4].numpy(), cache[p][5].numpy()
            else: S["sw_tok"][k_], M["sw_tok"][k_] = st[k_].numpy(), mk[k_].numpy()   # no partner: excluded from the swap rows
        seed = 12345 + bi
        for mname, (cfg, net) in MODELS.items():
            store = STORES[mname]
            def fwd(c=None, states=None, mask=None, **over):
                kk = dict(kw); kk.update(over); torch.manual_seed(seed); store["attn"].clear()
                if c is not None: states, mask = torch.from_numpy(S[c]), torch.from_numpy(M[c])
                o = net(**kk, coop_states=states.to(dev), coop_mask=mask.to(dev))
                W = torch.stack(store["attn"], 0).mean(0) if store["attn"] else None
                return o, W, store["out"]
            o_none, _, _ = fwd("none")
            feats = o_none[6]
            if mname == "bd":
                ft = OUT_T_FEATS
                det_diff = max(det_diff, max(float((x.float() - y.float()).abs().max()) for x, y in zip(feats, ft) if x is not None))
            else:
                OUT_T_FEATS = feats
            # own tokens: route-sequential tracker on this model's detections
            for k_, i in enumerate(idxs):
                r = route_of[i]
                if r != trk_route[mname]:
                    trackers[mname] = V.SelfTokenTracker(dt=0.25, gate=2.5, max_miss=1, window=3, min_pts=2, min_hits=2); trk_route[mname] = r
                stp = int(starts[i]); em, ey = poses[k_]
                trackers[mname].update(decode_dets(net, cfg, feats, k_), em, ey, stp)
                toks = trackers[mname].tokens(em, ey, stp)
                rows = [(t[0], t[1], t[2], t[3], t[4]) for t in toks]
                S["own"][k_], M["own"][k_] = build(rows)
                # own-token error vs GT (all GT vehicles in the token set, matched within 2.5 m)
                gts = gt_rows(st[k_].numpy(), mk[k_].numpy()); hk = [j for j in range(K) if mk[k_, j] > 0.5]
                O = OWN[mname]; O["ntok"].append(len(rows))
                for t in rows:
                    O["tokens"] += 1
                    d = [(math.hypot(gg[0] - t[0], gg[1] - t[1]), gi) for gi, gg in enumerate(gts)]
                    if d and min(d)[0] <= 2.5:
                        dm, gi = min(d); gg = gts[gi]; O["matched"] += 1; O["pos"].append(dm); O["spd"].append(t[3] - gg[3])
                        O["flip"] += int(abs(V.wrap_angle(t[2] - gg[2])) > math.pi / 2)
                for gi, gg in enumerate(gts):
                    if abs(gg[0]) < HALF and abs(gg[1]) < HALF:
                        key = "hid" if hid[k_, hk[gi]] > 0.5 else "vis"
                        O[key + "_gt"] += 1; O[key + "_hit"] += int(any(math.hypot(t[0] - gg[0], t[1] - gg[1]) <= 2.5 for t in rows))
            outs = {"none": o_none}; attn = {}; jo = {}
            for c in CONDS:
                if c in ("none",): continue
                if c == "sw_sens":
                    p_rgb = torch.stack([cache[partner[i]][0] if partner.get(i) in cache else data["rgb"][k_] for k_, i in enumerate(idxs)]).to(dev, dtype=torch.float32)
                    p_lid = torch.stack([cache[partner[i]][1] if partner.get(i) in cache else data["lidar"][k_] for k_, i in enumerate(idxs)]).to(dev, dtype=torch.float32)
                    o, W, J = fwd("gt", rgb=p_rgb, lidar_bev=p_lid)
                elif c == "sw_tp":
                    p_tp = torch.stack([cache[partner[i]][2] if partner.get(i) in cache else data["target_point"][k_] for k_, i in enumerate(idxs)]).to(dev, dtype=torch.float32)
                    over = dict(target_point=p_tp)
                    if cfg_t.two_tp_input: over["target_point_next"] = torch.stack([cache[partner[i]][3] if partner.get(i) in cache else data["target_point_next"][k_] for k_, i in enumerate(idxs)]).to(dev, dtype=torch.float32)
                    o, W, J = fwd("gt", **over)
                else:
                    o, W, J = fwd(c)
                outs[c] = o
                if c in ("gt", "own"): attn[c] = W; jo[c] = J
            for c, o in outs.items():
                ck = o[2].float().cpu(); sp = decode_speed(o[1]); Rm = R[mname][c]
                Rm["l2"] += torch.linalg.norm(ck - route, dim=-1).mean(1).tolist(); Rm["spd"] += sp.tolist(); Rm["serr"] += (sp - lab).abs().tolist()
                Rm["path"].append(ck.numpy().astype(np.float16))
                Rm["col"] += [collides(ck[k_].numpy(), float(sp[k_]), futs[k_]) for k_ in range(bs)]
                Rm["colk"] += [collides(ck[k_].numpy(), float(sp[k_]), futs[k_], v0s[k_]) for k_ in range(bs)]
            # E4: attention share on valid token keys (last K memory positions), per query group; join-output change
            for c in ("gt", "own"):
                W = attn[c]; valid = torch.from_numpy(M[c]).to(dev) > 0.5; Wc = W[:, :, -K:] * valid[:, None, :].float()
                E4[mname][c]["ck_tok"] += Wc[:, :L].sum(-1).mean(1).tolist(); E4[mname][c]["ts_tok"] += Wc[:, L].sum(-1).tolist()
            dq = (jo["gt"] - jo["own"]).norm(dim=-1) / jo["own"].norm(dim=-1).clamp(min=1e-6)
            E4d[mname]["ck"] += dq[:, :L].mean(1).tolist(); E4d[mname]["ts"] += dq[:, L].tolist()
            # E1a: null one valid gt slot at a time
            if not a.skip_e1a:
                base_ck = outs["gt"][2].float().cpu(); base_sp = decode_speed(outs["gt"][1])
                mk_np = M["gt"]
                for j in range(K):
                    if not (mk_np[:, j] > 0.5).any(): continue
                    m2 = mk_np.copy(); m2[:, j] = 0.0
                    o, _, _ = fwd(states=torch.from_numpy(S["gt"]), mask=torch.from_numpy(m2))
                    dsp = (decode_speed(o[1]) - base_sp).abs(); dlat = (o[2].float().cpu()[..., 1] - base_ck[..., 1]).abs().max(1).values
                    for k_ in range(bs):
                        if mk_np[k_, j] > 0.5: E1A[mname]["dspd"].append(float(dsp[k_])); E1A[mname]["dlat"].append(float(dlat[k_]))
        for i in list(cache):
            if pos_in[i] < pos_in[idxs[0]] - 9: del cache[i]
        n += bs
        if bi % 20 == 0: print(f"  {n}/{len(order)} frames, {time.time() - t0:.0f} s", flush=True)

import pickle
NROUTES = len(sel); ELAPSED = time.time() - t0
os.makedirs(os.path.dirname(a.out), exist_ok=True)
pickle.dump(dict(R=R, E1A=E1A, E4=E4, E4d=E4d, OWN=OWN, FR=dict(FR, route=[route_of[i] for i in order]), n=n, nroutes=NROUTES, det_diff=det_diff, elapsed=ELAPSED,
                 conds=CONDS, models=list(MODELS)), open(a.out + ".pkl", "wb"))
summary()
