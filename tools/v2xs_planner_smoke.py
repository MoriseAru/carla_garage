"""Smoke checks for the V2XState planner v2 on TF++ perception (HANDOVER 15041), one GPU (debug-g), real data.
  python tools/v2xs_planner_smoke.py --root <data root> --base /work/gn21/n21001/carla_garage_runs/tfpp_base_000 --out <dir>
Checks (HANDOVER 15041 "冒烟检查"):
  1) base (use_v2x=0) and token (use_v2x=1) planners build; the TF++ base checkpoint loads non-strict with ONLY
     v2xs_planner.* missing; after loading, every perception tensor is identical in the two models (symmetric init);
     a save -> strict reload round trip of each model is exact.
  2) initial losses near theory: target-speed CE vs ln(8) (uniform logits), checkpoint L1 vs mean |label| (output ~ 0).
  3) lambda = 0: token model outputs with the splat switched off are elementwise identical; with lambda = 1 they differ.
  4) splat coordinates: A_v (alpha forced to 1) drawn over the lidar histogram with the token centres; numeric check that
     the A_v peak of every inside token sits on the token's metric position (column = x forward, row = y right) and
     that the lidar histogram is occupied there for visible cars. PNG written to --out.
  5) tokens outside the grid: inside flag False, A_v unchanged when such a token is removed, decoder output changes when
     its state changes (it is in K/V).
  6) overfit one batch: 300 AdamW steps (lr 3e-4) on the planner losses bring them below 25 % of the start.
"""
import argparse, copy, math, os, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "team_code"))
import jsonpickle, jsonpickle.ext.numpy as jsonpickle_numpy; jsonpickle_numpy.register_handlers()
import config as cfgmod, model as modmod, data as datamod

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--base", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--bs", type=int, default=8); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda"; torch.manual_seed(0); np.random.seed(0)
FAILED = []


def ok(c, m):
  print(("PASS " if c else "FAIL ") + m, flush=True)
  if not c:
    FAILED.append(m)


def load_cfg(run_dir):
  cfg = cfgmod.GlobalConfig(); saved = jsonpickle.decode(open(os.path.join(run_dir, "config.json")).read()); cfg.__dict__.update(saved.__dict__)
  return cfg


cfg = load_cfg(a.base); cfg.initialize(root_dir=[a.root], setting="all")
cfg.use_v2xs_planner = 1; cfg.v2xs_splat_sigma = 2.0
for k, v in dict(use_v2xstate_head=0, use_bridgedrive=0, use_v2x_adapter=0, v2x_dual_head=0, use_v2x_aux=0, use_v2x_aux_reg=0,
                 use_v2x_bev=0, use_obj_query_tokens=0, v2xstate_num_basis=4, v2xstate_temperature=0.5, v2x_k=16, v2x_state_dim=7).items():
  if not hasattr(cfg, k):
    setattr(cfg, k, v)
cfg_b = copy.deepcopy(cfg); cfg_b.use_v2x = 0
cfg_t = copy.deepcopy(cfg); cfg_t.use_v2x = 1
cfg_ds = copy.deepcopy(cfg_t); cfg_ds.augment_percentage = 0.0; cfg_ds.use_color_aug = 0; cfg_ds.lidar_aug_prob = 0.0
ds = datamod.CARLA_Data(root=cfg_ds.data_roots, config=cfg_ds, estimate_class_distributions=False, estimate_sem_distribution=False, shared_dict=None, rank=0)
g = torch.Generator().manual_seed(0); idx = torch.randperm(len(ds), generator=g)[: a.bs].tolist()
data = next(iter(torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=a.bs, shuffle=False, num_workers=4)))
rgb = data["rgb"].to(dev, dtype=torch.float32); lidar = data["lidar"].to(dev, dtype=torch.float32)
tp = data["target_point"].to(dev, dtype=torch.float32)
vel = data["speed"].to(dev, dtype=torch.float32).unsqueeze(1); cmd = data["command"].to(dev, dtype=torch.float32)
route = data["route"][:, : cfg.predict_checkpoint_len].to(dev, dtype=torch.float32)
ts2 = data["target_speed_twohot"].to(dev, dtype=torch.float32)
cs = data["coop_states"].to(dev, dtype=torch.float32); cm = data["coop_mask"].to(dev, dtype=torch.float32)
print(f"batch {rgb.shape[0]}, valid tokens {int(cm.sum())}", flush=True)

# 1) build + load + symmetric init + strict round trip
sd_base = torch.load(os.path.join(a.base, "model_0030.pth"), map_location=dev)
models = {}
for name, c in (("base", cfg_b), ("token", cfg_t)):
  torch.manual_seed(0)
  m = modmod.LidarCenterNet(c).to(dev)
  res = m.load_state_dict(sd_base, strict=False)
  miss_other = [k for k in res.missing_keys if not k.startswith("v2xs_planner.")]
  ok(not miss_other, f"[{name}] missing keys outside v2xs_planner: {miss_other[:6]} (missing {len(res.missing_keys)}, unexpected {len(res.unexpected_keys)})")
  print(f"[{name}] unexpected (trunk planner, dropped): {sorted({k.split('.')[0] for k in res.unexpected_keys})}", flush=True)
  npl = sum(p.numel() for n, p in m.named_parameters() if n.startswith("v2xs_planner."))
  print(f"[{name}] planner params {npl:,}; total {sum(p.numel() for p in m.parameters()):,}", flush=True)
  sd = {k: v.clone() for k, v in m.state_dict().items()}
  m2 = modmod.LidarCenterNet(c).to(dev); m2.load_state_dict(sd, strict=True)
  ok(all(torch.equal(sd[k], v) for k, v in m2.state_dict().items()), f"[{name}] save -> strict reload exact")
  models[name] = m
pb = {k: v for k, v in models["base"].state_dict().items() if not k.startswith("v2xs_planner.")}
pt = {k: v for k, v in models["token"].state_dict().items() if not k.startswith("v2xs_planner.")}
ok(pb.keys() == pt.keys() and all(torch.equal(pb[k], pt[k]) for k in pb), f"perception identical in base and token ({len(pb)} tensors)")
tok_only = sorted({k.split('.')[1] for k in models["token"].state_dict() if k.startswith("v2xs_planner.")} -
                  {k.split('.')[1] for k in models["base"].state_dict() if k.startswith("v2xs_planner.")})
print(f"token-only planner modules: {tok_only}", flush=True)


def run(m, tokens=True, splat_off=False):
  out = m(rgb, lidar, tp, vel, cmd, coop_states=cs if tokens else None, coop_mask=cm if tokens else None)
  return out, m._v2xs


def planner_losses(m, out):
  ce = -(ts2 * F.log_softmax(out[1], dim=1)).sum(1).mean()
  l1 = (out[2] - route).abs().mean()
  return ce, l1, m._v2xs.get("loss_mask"), m._v2xs.get("loss_gate")


# 2) initial loss
for name, m in models.items():
  m.train(); out, v = run(m)
  ce, l1, lm, lg = planner_losses(m, out)
  ok(abs(float(ce) - math.log(8)) < 0.5, f"[{name}] initial target-speed CE {float(ce):.3f} vs ln 8 = {math.log(8):.3f}")
  ref = float(route.abs().mean())
  ok(abs(float(l1) - ref) < 0.3 * ref + 0.2, f"[{name}] initial checkpoint L1 {float(l1):.3f} vs mean|label| {ref:.3f}")
  ok(all(torch.isfinite(t) for t in (ce, l1, lm, lg)), f"[{name}] mask {float(lm):.4f} gate {float(lg):.4f} finite")
  print(f"[{name}] BEV tokens {v['num_bev_tokens']}", flush=True)

# 3) lambda = 0
mt = models["token"].eval(); pl = mt.v2xs_planner
with torch.no_grad():
  ok(float(pl.veh_lambda) == 0.0, "lambda initialised to 0")
  bev, _, img_t = mt.backbone(rgb, lidar)
  o_on = mt._forward_v2xs_planner(bev, img_t, tp, vel, cmd, cs, cm, splat_off=False)
  v_on = mt._v2xs
  o_off = mt._forward_v2xs_planner(bev, img_t, tp, vel, cmd, cs, cm, splat_off=True)
  ok(torch.equal(o_on[1], o_off[1]) and torch.equal(o_on[2], o_off[2]), "lambda=0: splat on/off -> identical speed logits and checkpoints")
  ok(float(v_on["attention_vehicle"].abs().sum()) > 0, f"A_v non-zero ({float(v_on['attention_vehicle'].sum()):.2f} summed)")
  pl.veh_lambda.fill_(1.0)
  o_l1 = mt._forward_v2xs_planner(bev, img_t, tp, vel, cmd, cs, cm, splat_off=False)
  ok(not torch.equal(o_l1[2], o_off[2]), "lambda=1: the splat changes the output (path is live)")
  pl.veh_lambda.fill_(0.0)

# 4) splat coordinates
with torch.no_grad():
  hid = data["coop_hidden"].to(dev)
  bsz = cs.shape[0]
  xy = cs[..., :2] * 32.0
  # alpha forced to 1 on valid tokens: A_v = sum of unit blobs
  dx = pl.grid_forward[None, None] - xy[..., 0, None, None]; dy = pl.grid_lateral[None, None] - xy[..., 1, None, None]
  inside = (cm > 0.5) & (xy[..., 0] >= pl.x_lo) & (xy[..., 0] < pl.x_hi) & (xy[..., 1] >= pl.y_lo) & (xy[..., 1] < pl.y_hi)
  _, ins_mod, _ = pl.vehicle_attention(pl.state_context(pl.state(vel, cmd)), pl.encode_tokens(cs, cm), cs, cm)
  ok(torch.equal(ins_mod, inside), "module inside-flags == metric bounds of the grid")
  errs, occ_tok, occ_mean = [], [], []
  hist = lidar[:, 0]   # (B, 256, 256), 4 px / m, same layout (column = x, row = y)
  for b in range(bsz):
    for k in range(cs.shape[1]):
      if not inside[b, k]:
        continue
      blob = torch.exp(-(dx[b, k] ** 2 + dy[b, k] ** 2) / (2 * pl.splat_sigma ** 2))
      r, c = divmod(int(blob.argmax()), blob.shape[1])
      errs.append(math.hypot(float(pl.grid_forward[r, c] - xy[b, k, 0]), float(pl.grid_lateral[r, c] - xy[b, k, 1])))
      if hid[b, k] < 0.5 and abs(float(xy[b, k, 0])) < 30 and abs(float(xy[b, k, 1])) < 30:
        col = int((float(xy[b, k, 0]) - cfg.min_x) * cfg.pixels_per_meter); row = int((float(xy[b, k, 1]) - cfg.min_y) * cfg.pixels_per_meter)
        occ_tok.append(float(hist[b, max(row - 4, 0):row + 5, max(col - 4, 0):col + 5].mean()))
  occ_mean = float(hist.mean())
  ok(len(errs) > 0 and max(errs) <= 0.75, f"blob peak within 0.75 m of the token centre for {len(errs)} inside tokens (max {max(errs) if errs else -1:.2f} m)")
  ok(len(occ_tok) >= 3 and np.mean(occ_tok) > 3 * occ_mean,
     f"lidar occupancy at visible token cells {np.mean(occ_tok) if occ_tok else 0:.3f} vs map mean {occ_mean:.3f} (column = x, row = y)")
  try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    b = int(inside.sum(1).argmax())
    av = sum(torch.exp(-(dx[b, k] ** 2 + dy[b, k] ** 2) / (2 * pl.splat_sigma ** 2)) for k in range(cs.shape[1]) if inside[b, k])
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    ext = [cfg.min_x, cfg.max_x, cfg.max_y, cfg.min_y]   # imshow: column -> x (left = back), row -> y (top = left)
    ax[0].imshow(hist[b].cpu().numpy(), cmap="gray", extent=ext, vmax=float(hist[b].quantile(0.99)) + 1e-6)
    ax[0].imshow(av.cpu().numpy(), cmap="Reds", alpha=0.45, extent=ext)
    for k in range(cs.shape[1]):
      if cm[b, k] > 0.5:
        ax[0].plot(float(xy[b, k, 0]), float(xy[b, k, 1]), "c+" if hid[b, k] < 0.5 else "m+", ms=10)
    gt = data["bounding_boxes"][b].numpy()   # TF++ box label system (pixels): converted for display only
    ax[0].set_title("TF++ grid: lidar + A_v (alpha=1) + tokens (cyan visible, magenta hidden)\ncolumn = x forward, row = y right")
    ax[0].set_xlabel("x forward [m]"); ax[0].set_ylabel("y right [m]")
    ax[1].imshow(v_on["attention_vehicle"][b].cpu().numpy(), cmap="Reds", extent=ext); ax[1].set_title("A_v with the initial alpha")
    fig.savefig(os.path.join(a.out, "tfpp_splat.png"), dpi=90); print(f"wrote {a.out}/tfpp_splat.png (sample {b})", flush=True)
  except Exception as e:   # plotting must not hide the numeric checks
    print("plot skipped:", repr(e), flush=True)

# 5) out-of-grid token
with torch.no_grad():
  st = torch.zeros(1, 16, 7, device=dev); mk = torch.zeros(1, 16, device=dev)
  st[0, 0] = torch.tensor([10 / 32, 5 / 32, 0.5, 0, 1, 0, 0.9]); st[0, 1] = torch.tensor([50 / 32, 0, 0.5, 0, 1, 0, 0.9]); mk[0, :2] = 1
  f1 = lambda s, m_: (pl.vehicle_attention(pl.state_context(pl.state(vel[:1], cmd[:1])), pl.encode_tokens(s, m_), s, m_))
  al, ins, av_a = f1(st, mk)
  ok(bool(ins[0, 0]) and not bool(ins[0, 1]), "token at (10, 5) m inside, token at (50, 0) m outside the TF++ grid")
  mk2 = mk.clone(); mk2[0, 1] = 0
  _, _, av_b = f1(st, mk2)
  ok(torch.equal(av_a, av_b), "A_v unchanged when the outside token is removed")
  pl.veh_lambda.fill_(0.0)
  o1 = mt._forward_v2xs_planner(bev[:1], img_t[:1], tp[:1], vel[:1], cmd[:1], st, mk)
  st2 = st.clone(); st2[0, 1, 2] = -1.0
  o2 = mt._forward_v2xs_planner(bev[:1], img_t[:1], tp[:1], vel[:1], cmd[:1], st2, mk)
  ok(not torch.equal(o1[1], o2[1]), "changing the outside token's state changes the decoder output (it is in K/V)")

# 6) overfit one batch
for name, m in models.items():
  m.train()
  params = [p for n, p in m.named_parameters() if n.startswith("v2xs_planner.")]
  opt = torch.optim.AdamW(params, lr=3e-4)
  with torch.no_grad():
    bev, _, img = m.backbone(rgb, lidar)
  hist_l = []
  for it in range(300):
    out = m._forward_v2xs_planner(bev, img, tp, vel, cmd, cs if name == "token" else None, cm if name == "token" else None)
    ce, l1, lm, lg = planner_losses(m, out)
    loss = ce + l1 + 0.02 * lm + 0.05 * lg
    opt.zero_grad(); loss.backward(); opt.step(); hist_l.append(float(ce + l1))
  ok(hist_l[-1] < 0.25 * hist_l[0], f"[{name}] overfit: CE + L1 {hist_l[0]:.3f} -> {hist_l[-1]:.3f}")
  if name == "token":
    print(f"[token] lambda after 300 steps {float(m.v2xs_planner.veh_lambda):+.4f}", flush=True)

print("V2XS PLANNER SMOKE " + ("FAILED: " + "; ".join(FAILED) if FAILED else "PASSED"), flush=True)
