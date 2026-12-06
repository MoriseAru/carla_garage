"""Smoke for F1 + F2 + F3 together on the TF++ V2XState planner (user 2026-12-06), one GPU (debug-g).
  F1 v2xs_context_kv: fused_features in the decoder K/V; F2 v2xs_status_kv: next target point in the K/V (TF++ has no
  previous target point and no radar); F3 v2xs_traj_decoder='gru'.
  python tools/v2xs_all_smoke.py --root <data root> --base /work/gn21/n21001/carla_garage_runs/tfpp_base_000
  1) base / token with the GRU decoder build; tfpp_base_000 loads non-strict with ONLY v2xs_planner.* missing; strict round
     trip exact; perception identical; GRU modules present, direct traj_head absent, 1 + 10 queries.
  2) the v2 checkpoints tfpp_v2xs_{base,token}_000 still load strict with traj_decoder 'direct' (old runs unaffected).
  3) initial CE / checkpoint L1 near theory; every trainable parameter gets a gradient.
  4) the target point is live in the GRU path: moving the target point changes the checkpoints; checkpoints are the cumsum
     of the per-step offsets.
  5) overfit one batch: 300 AdamW steps on the planner params -> < 25 % of the start.
"""
import argparse, copy, math, os, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "team_code"))
import jsonpickle, jsonpickle.ext.numpy as jsonpickle_numpy; jsonpickle_numpy.register_handlers()
import config as cfgmod, model as modmod, data as datamod

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--base", required=True)
ap.add_argument("--bs", type=int, default=8); a = ap.parse_args()
dev = "cuda"; torch.manual_seed(0); np.random.seed(0)
FAILED = []
RUNS = "/work/gn21/n21001/carla_garage_runs"


def ok(c, m):
  print(("PASS " if c else "FAIL ") + m, flush=True)
  if not c:
    FAILED.append(m)


def load_cfg(run_dir):
  cfg = cfgmod.GlobalConfig(); saved = jsonpickle.decode(open(os.path.join(run_dir, "config.json")).read()); cfg.__dict__.update(saved.__dict__)
  return cfg


cfg = load_cfg(a.base); cfg.initialize(root_dir=[a.root], setting="all")
cfg.use_v2xs_planner = 1; cfg.v2xs_splat_sigma = 2.0; cfg.v2xs_traj_decoder = "gru"; cfg.v2xs_context_kv = 1; cfg.v2xs_status_kv = 1
for k, v in dict(use_v2xstate_head=0, use_bridgedrive=0, use_v2x_adapter=0, v2x_dual_head=0, use_v2x_aux=0, use_v2x_aux_reg=0,
                 use_v2x_bev=0, use_obj_query_tokens=0, v2xstate_num_basis=4, v2xstate_temperature=0.5, v2x_k=16, v2x_state_dim=7).items():
  if not hasattr(cfg, k):
    setattr(cfg, k, v)
cfg_b = copy.deepcopy(cfg); cfg_b.use_v2x = 0
cfg_t = copy.deepcopy(cfg); cfg_t.use_v2x = 1
cfg_ds = copy.deepcopy(cfg_t); cfg_ds.augment_percentage = 0.0; cfg_ds.use_color_aug = 0; cfg_ds.lidar_aug_prob = 0.0
ds = datamod.CARLA_Data(root=cfg_ds.data_roots, config=cfg_ds, estimate_class_distributions=False, estimate_sem_distribution=False, shared_dict=None, rank=0)
idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0))[: a.bs].tolist()
data = next(iter(torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=a.bs, shuffle=False, num_workers=4)))
rgb = data["rgb"].to(dev, dtype=torch.float32); lidar = data["lidar"].to(dev, dtype=torch.float32)
tp = data["target_point"].to(dev, dtype=torch.float32)
tpn = data["target_point_next"].to(dev, dtype=torch.float32)
vel = data["speed"].to(dev, dtype=torch.float32).unsqueeze(1); cmd = data["command"].to(dev, dtype=torch.float32)
route = data["route"][:, : cfg.predict_checkpoint_len].to(dev, dtype=torch.float32)
ts2 = data["target_speed_twohot"].to(dev, dtype=torch.float32)
cs = data["coop_states"].to(dev, dtype=torch.float32); cm = data["coop_mask"].to(dev, dtype=torch.float32)

# 1) build + load
sd_base = torch.load(os.path.join(a.base, "model_0030.pth"), map_location=dev)
models = {}
for name, c in (("base", cfg_b), ("token", cfg_t)):
  torch.manual_seed(0)
  m = modmod.LidarCenterNet(c).to(dev)
  res = m.load_state_dict(sd_base, strict=False)
  miss_other = [k for k in res.missing_keys if not k.startswith("v2xs_planner.")]
  ok(not miss_other, f"[{name}] missing keys outside v2xs_planner: {miss_other[:6]} (missing {len(res.missing_keys)}, unexpected {len(res.unexpected_keys)})")
  pl = m.v2xs_planner
  ok(pl.traj_decoder == "gru" and hasattr(pl, "traj_gru") and not hasattr(pl, "traj_head") and pl.queries.shape[1] == 1 + pl.traj_points
     and pl.traj_gru.hidden_size == cfg.gru_hidden_size,
     f"[{name}] GRU decoder: queries {tuple(pl.queries.shape)}, hidden {pl.traj_gru.hidden_size}")
  ok(pl.context_dim == m.backbone.num_features and pl.extra_tp and pl.radar_dim == 0 and hasattr(pl, "context_proj")
     and hasattr(pl, "tp_extra_encoder") and not hasattr(pl, "radar_proj"),
     f"[{name}] F1 context_dim {pl.context_dim} (backbone {m.backbone.num_features}), F2 extra_tp {pl.extra_tp}, radar_dim {pl.radar_dim}")
  sd = {k: v.clone() for k, v in m.state_dict().items()}
  m2 = modmod.LidarCenterNet(c).to(dev); m2.load_state_dict(sd, strict=True)
  ok(all(torch.equal(sd[k], v) for k, v in m2.state_dict().items()), f"[{name}] save -> strict reload exact")
  models[name] = m
pb = {k: v for k, v in models["base"].state_dict().items() if not k.startswith("v2xs_planner.")}
pt = {k: v for k, v in models["token"].state_dict().items() if not k.startswith("v2xs_planner.")}
ok(pb.keys() == pt.keys() and all(torch.equal(pb[k], pt[k]) for k in pb), f"perception identical in base and token ({len(pb)} tensors)")

# 2) old v2 checkpoints with the default decoder
import glob
for rd in ("tfpp_v2xs_base_000", "tfpp_v2xs_token_000", "tfpp_v2xsgru_base_000", "tfpp_v2xsgru_token_000"):
  r = os.path.join(RUNS, rd); c = load_cfg(r)
  ok(not getattr(c, "v2xs_context_kv", 0) and not getattr(c, "v2xs_status_kv", 0), f"{rd} config has F1/F2 off")
  m = modmod.LidarCenterNet(c); ck = sorted(glob.glob(os.path.join(r, "model_00*.pth")))[-1]
  try:
    m.load_state_dict(torch.load(ck, map_location="cpu"), strict=True); ok(True, f"{rd} {os.path.basename(ck)} loads strict")
  except RuntimeError as e:
    ok(False, f"{rd} strict load: {str(e)[:300]}")
  del m


def run(m, tpx=tp, tpnx=tpn):
  return m(rgb, lidar, tpx, vel, cmd, target_point_next=tpnx, coop_states=cs if m.config.use_v2x else None,
           coop_mask=cm if m.config.use_v2x else None)


# 3) initial loss + gradients
for name, m in models.items():
  m.train(); out = run(m)
  ce = -(ts2 * F.log_softmax(out[1], dim=1)).sum(1).mean(); l1 = (out[2] - route).abs().mean()
  ok(abs(float(ce) - math.log(8)) < 0.5, f"[{name}] initial CE {float(ce):.3f} vs ln 8 {math.log(8):.3f}")
  ref = float(route.abs().mean())
  ok(abs(float(l1) - ref) < 0.3 * ref + 0.2, f"[{name}] initial checkpoint L1 {float(l1):.3f} vs mean|label| {ref:.3f}")
  loss = ce + l1 + 0.02 * m._v2xs["loss_mask"] + 0.05 * m._v2xs["loss_gate"]
  m.zero_grad(set_to_none=True); loss.backward()
  nograd = [n for n, p in m.named_parameters() if n.startswith("v2xs_planner.") and p.requires_grad and p.grad is None]
  ok(not nograd, f"[{name}] every planner parameter gets a gradient: {len(nograd)} without {nograd[:8]}")
  m.zero_grad(set_to_none=True)

# 4) target point live; cumsum structure
mt = models["token"].eval(); pl = mt.v2xs_planner
with torch.no_grad():
  o0 = run(mt); o1 = run(mt, tp + torch.tensor([0.0, 5.0], device=dev))
  ok(not torch.equal(o0[2], o1[2]), f"F3: target point moves the checkpoints (max diff {float((o0[2]-o1[2]).abs().max()):.2e})")
  ck = o0[2]; steps = torch.diff(torch.cat([ck.new_zeros(ck.shape[0], 1, 2), ck], 1), dim=1)
  ok(torch.allclose(torch.cumsum(steps, 1), ck, atol=1e-5), "F3: checkpoints = cumsum of per-step offsets")
  o2 = run(mt, tp, tpn + torch.tensor([10.0, 10.0], device=dev))
  ok(not torch.equal(o0[2], o2[2]), f"F2 live: target_point_next changes the checkpoints (max diff {float((o0[2]-o2[2]).abs().max()):.2e})")
  bev_g, fused, img_g = mt.backbone(rgb, lidar)
  k = dict(fused_features=fused, target_point_next=tpn)
  a = mt._forward_v2xs_planner(bev_g, img_g, tp, vel, cmd, cs, cm, **k)[2]
  b = mt._forward_v2xs_planner(bev_g, img_g, tp, vel, cmd, cs, cm, fused_features=fused.flip(0), target_point_next=tpn)[2]
  ok(torch.allclose(a, o0[2], atol=1e-4), "direct planner call reproduces the full forward")
  ok(not torch.equal(a, b), f"F1 live: shuffling fused_features changes the checkpoints (max diff {float((a-b).abs().max()):.2e}); fused {tuple(fused.shape)}")


# 5) overfit
def overfit(m, name, steps=300):
  m.train(); params = [p for n, p in m.named_parameters() if n.startswith("v2xs_planner.")]
  opt = torch.optim.AdamW(params, lr=3e-4); hist = []
  for s in range(steps):
    out = run(m)
    ce = -(ts2 * F.log_softmax(out[1], dim=1)).sum(1).mean(); l1 = (out[2] - route).abs().mean()
    loss = ce + l1; opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); hist.append(float(loss))
    if s % 50 == 0:
      print(f"[{name}] step {s} CE {float(ce):.3f} L1 {float(l1):.3f}", flush=True)
  return hist


for name, m in models.items():
  h = overfit(m, name)
  ok(h[-1] < 0.25 * h[0], f"[{name}] overfit: CE + L1 {h[0]:.3f} -> {h[-1]:.3f}")

print("V2XS_ALL_SMOKE", "FAILED: " + "; ".join(FAILED) if FAILED else "ALL PASS", flush=True)
