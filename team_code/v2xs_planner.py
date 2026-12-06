"""V2XState planner v2 (HANDOVER 15041, design fixed by the user 2026-12-01): ego-query basis attention + token-splat BEV
weighting + one decoder over [BEV tokens ; ego status token ; state tokens S] that emits the target speed and the route.

ONE source file shared by both perceptions (TF++ fork `team_code/v2xs_planner.py` and LEAD `lead/tfv6/v2xs_planner.py`):
the LEAD copy is byte-identical except for this header's provenance line. Nothing here imports repo code; everything that
depends on the perception grid (cell -> metres map, axis layout, extents) comes in through the constructor.

Structure (names follow HANDOVER 15041 section "规划器结构"):
  1. inputs: BEV feature F (B, C, H, W); occupancy (B, 6, H, W) detached [objects, ego box, target-point box, forward m,
     lateral m, drivable]; state = [speed, steer (0), 7-way command]; target point (B, 2); tokens S (B, K, 7) + mask (B, K).
  2. ego query q = state_context(state) (96-d).
  3. basis attention A_b = clip(sum_k softmax(state_gate(state)/T)_k * sigmoid(basis_extractor([F'; state map])/T)_k, 0, 1)
     with the two auxiliary losses of the _4 config (sector-mask KL, command -> gate prior). Copied from
     carla_garage team_code/v2xstate_head.py @ b05bce4 (the current V2XState head), unchanged.
  4. vehicle attention (token model only): token encoding e_k = MLP(7 -> d -> d) + slot embedding (shared with the decoder
     K/V); one cross-attention of q over the valid tokens with a per-token sigmoid alpha_k = sigmoid(<W_q q, W_k e_k>/sqrt d);
     A_v = sum_k alpha_k * inside_k * exp(-|p - p_k|^2 / (2 sigma^2)), sigma = splat_sigma metres, only for tokens whose
     centre lies inside this perception's BEV grid; A = clip(A_b + lambda * A_v, 0, 1), lambda learnable, init 0.
  5. F'' = F' * (1 + A), concat with the occupancy branch, three stride-2 stages, NO global mean: flatten to BEV tokens
     (H/8 * W/8) + 2D sine position encoding.
  6. decoder K/V = [BEV tokens ; ego status token ; S (token model only)]; ego status token = MLP(speed/10, 6-way command,
     target point/32); queries = learnable speed query + trajectory query; nn.TransformerDecoder with TF++'s
     transformer_decoder_join settings (d 256, 8 heads, 6 layers, GELU, LayerNorm); speed query -> MLP -> target-speed
     logits; trajectory query -> MLP -> traj_points x 2 route checkpoints (metres, perception's ego frame).
Base = the same module with use_tokens=False: no token encoder, no cross-attention, no splat (A = A_b), no S in K/V.

Opt-in additions (HANDOVER 15428 fixes, approved by the user 2026-12-05; all off by default, so v2 checkpoints load strict):
  F1 context_dim > 0: the host's fused bottleneck feature (B, context_dim, h, w), 1x1-projected + 2D sine PE, joins the
     decoder K/V (LEAD: the 512-ch bev_features its own PlanningDecoder reads).
  F2 extra_tp: previous (if given; TF++ has none) / next target point tokens (metres / 32) join the K/V; radar_dim > 0: the host's radar query
     features (B, Q, radar_dim) + an MLP encoding of their (x, y) / 32 join the K/V (LEAD: 20 radar queries).
  F3 traj_decoder='gru': traj_points trajectory queries instead of one; their decoder outputs drive a GRU whose initial
     hidden state is Linear(gru_tp_scale * target point; 1.0 = TF++, LEAD 1/32), each step regresses a 2D offset, cumulative sum -> checkpoints (TF++'s
     GRUWaypointsPredictorInterFuser, gru_hidden 64).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

COMMAND_MAP = dict(void=0, left=1, right=2, straight=3, lanefollow=4, change_left=5, change_right=6)


class _TemporalK1(nn.Module):
  """Kernel-1 conv + BN + ReLU (the original Conv3D over 5 frames, at one frame) -- as v2xstate_head._TemporalK1."""

  def __init__(self, c_in, c_out):
    super().__init__()
    self.conv = nn.Conv2d(c_in, c_out, kernel_size=1)
    self.bn = nn.BatchNorm2d(c_out)

  def forward(self, x):
    return F.relu(self.bn(self.conv(x)))


def metric_grid(height, width, min_x, max_x, min_y, max_y, x_axis='col', x_descending=False, y_descending=False):
  """(forward, lateral) metres of every cell centre, each (H, W). x_axis: which image axis carries forward x ('col' or
  'row'); *_descending: True when index 0 is the max end of that metric axis (e.g. row 0 = front)."""
  assert x_axis in ('col', 'row'), x_axis
  n_x, n_y = (width, height) if x_axis == 'col' else (height, width)
  xs = min_x + (torch.arange(n_x, dtype=torch.float32) + 0.5) * (max_x - min_x) / n_x
  ys = min_y + (torch.arange(n_y, dtype=torch.float32) + 0.5) * (max_y - min_y) / n_y
  if x_descending:
    xs = xs.flip(0)
  if y_descending:
    ys = ys.flip(0)
  if x_axis == 'col':
    fwd, lat = xs[None, :].expand(height, -1), ys[:, None].expand(-1, width)
  else:
    fwd, lat = xs[:, None].expand(-1, width), ys[None, :].expand(height, -1)
  return fwd.contiguous(), lat.contiguous()


def sine_pos_2d(d_model, h, w, device, dtype):
  """DETR-style normalised 2D sine encoding (as TF++'s PositionEmbeddingSine(d/2, normalize=True)), (h*w, d)."""
  npf = d_model // 2
  eps, scale = 1e-6, 2 * math.pi
  y = torch.arange(1, h + 1, device=device, dtype=torch.float32)[:, None].expand(h, w)
  x = torch.arange(1, w + 1, device=device, dtype=torch.float32)[None, :].expand(h, w)
  y = y / (h + eps) * scale
  x = x / (w + eps) * scale
  dim_t = torch.arange(npf, device=device, dtype=torch.float32)
  dim_t = 10000 ** (2 * torch.div(dim_t, 2, rounding_mode='floor') / npf)
  px, py = x[..., None] / dim_t, y[..., None] / dim_t
  px = torch.stack((px[..., 0::2].sin(), px[..., 1::2].cos()), dim=-1).flatten(-2)
  py = torch.stack((py[..., 0::2].sin(), py[..., 1::2].cos()), dim=-1).flatten(-2)
  return torch.cat((py, px), dim=-1).reshape(h * w, d_model).to(dtype)


class V2XSPlanner(nn.Module):
  """forward(bev_feature, occupancy, state, target_point, tokens=None, token_mask=None) -> dict(
       checkpoints (B, P, 2), speed_logits (B, S), gate (B, K), attention (B, H, W), attention_basis (B, H, W),
       attention_vehicle (B, H, W) | None, alpha (B, Kt) | None, inside (B, Kt) | None, lam (scalar) | None,
       loss_mask, loss_gate [train mode])."""

  def __init__(self, feature_dim, grid_forward, grid_lateral, use_tokens, num_speed_classes=8, traj_points=10,
               d_model=256, num_layers=6, num_heads=8, num_basis=4, basis_temperature=0.5, state_hidden_dim=96,
               num_commands=7, gate_prior_alpha=0.9, gate_prior_sigma=0.7, occupancy_channels=6, v2x_k=16, state_dim=7,
               token_xy_scale=32.0, splat_sigma=2.0, max_range=None, context_dim=0, extra_tp=False, radar_dim=0,
               traj_decoder='direct', gru_hidden=64, gru_tp_scale=1.0):
    super().__init__()
    self.use_tokens, self.num_basis, self.num_commands, self.traj_points = bool(use_tokens), num_basis, num_commands, traj_points
    self.basis_temperature, self.gate_prior_alpha, self.gate_prior_sigma = basis_temperature, gate_prior_alpha, max(gate_prior_sigma, 1e-3)
    self.d_model, self.v2x_k, self.token_xy_scale, self.splat_sigma = d_model, v2x_k, float(token_xy_scale), float(splat_sigma)
    self.height, self.width = grid_forward.shape
    self.register_buffer('grid_forward', grid_forward.float().contiguous(), persistent=False)
    self.register_buffer('grid_lateral', grid_lateral.float().contiguous(), persistent=False)
    gf, gl = grid_forward.float(), grid_lateral.float()
    self.cell = float((gf.max() - gf.min()) / (gf.unique().numel() - 1)) if gf.unique().numel() > 1 else 1.0
    self.x_lo, self.x_hi = float(gf.min()) - self.cell / 2, float(gf.max()) + self.cell / 2
    self.y_lo, self.y_hi = float(gl.min()) - self.cell / 2, float(gl.max()) + self.cell / 2
    self.max_range = float(max_range) if max_range is not None else max(abs(self.x_lo), abs(self.x_hi), abs(self.y_lo), abs(self.y_hi))
    self._mask_sharpness, self._near_radius, self._lane_change_offset = 4.0, 4.0, 3.5
    self.register_buffer('ego_map', self.box_map(torch.zeros(1, 2), 2.45, 1.0)[0], persistent=False)

    # --- conv trunk: identical widths to v2xstate_head.V2XStateHead
    self.fusion_feat_dim = 32
    self.conv_pre_1 = nn.Conv2d(occupancy_channels, 32, kernel_size=3, stride=1, padding=1)
    self.conv_pre_2 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
    self.bn_pre_1, self.bn_pre_2 = nn.BatchNorm2d(32), nn.BatchNorm2d(32)
    self.conv_pre_1_f = nn.Conv2d(feature_dim, 32, kernel_size=3, stride=1, padding=1)
    self.conv_pre_2_f = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
    self.bn_pre_1_f, self.bn_pre_2_f = nn.BatchNorm2d(32), nn.BatchNorm2d(32)
    self.conv_pre_1_f2 = nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1)
    self.conv_pre_2_f2 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
    self.bn_pre_1_f2, self.bn_pre_2_f2 = nn.BatchNorm2d(32), nn.BatchNorm2d(32)
    self.temporal_1, self.temporal_2 = _TemporalK1(64, 64), _TemporalK1(128, 128)
    self.conv1_1 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
    self.conv1_2 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
    self.conv2_1 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
    self.conv2_2 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
    self.conv3_1 = nn.Conv2d(128, d_model, kernel_size=3, stride=2, padding=1)
    self.bn1_1, self.bn1_2 = nn.BatchNorm2d(64), nn.BatchNorm2d(64)
    self.bn2_1, self.bn2_2, self.bn3_1 = nn.BatchNorm2d(128), nn.BatchNorm2d(128), nn.BatchNorm2d(d_model)

    # --- ego query / basis attention (grid-dependent: state_to_feature output = H * W)
    self.state_to_feature = nn.Sequential(nn.Linear(state_hidden_dim, state_hidden_dim), nn.ReLU(inplace=True),
                                          nn.Linear(state_hidden_dim, state_hidden_dim), nn.ReLU(inplace=True),
                                          nn.Linear(state_hidden_dim, self.height * self.width))
    self.basis_extractor = nn.Sequential(nn.Conv2d(2 * self.fusion_feat_dim, self.fusion_feat_dim, kernel_size=3, padding=1),
                                         nn.BatchNorm2d(self.fusion_feat_dim), nn.ReLU(inplace=True),
                                         nn.Conv2d(self.fusion_feat_dim, num_basis, kernel_size=1))
    state_in = 2 + num_commands
    self.state_gate = nn.Sequential(nn.Linear(state_in, state_hidden_dim), nn.ReLU(inplace=True), nn.Linear(state_hidden_dim, num_basis))
    self.state_context = nn.Sequential(nn.Linear(state_in, state_hidden_dim), nn.ReLU(inplace=True))

    # --- state tokens: one encoding shared by the cross-attention keys and the decoder K/V
    if self.use_tokens:
      self.token_proj = nn.Sequential(nn.Linear(state_dim, d_model), nn.ReLU(inplace=True), nn.Linear(d_model, d_model))
      self.token_slot_embedding = nn.Embedding(v2x_k, d_model)
      self.token_null = nn.Parameter(torch.zeros(1, 1, d_model))
      self.veh_q = nn.Linear(state_hidden_dim, d_model)
      self.veh_k = nn.Linear(d_model, d_model)
      self.veh_lambda = nn.Parameter(torch.zeros(()))

    # --- ego status token + unified decoder (TF++ transformer_decoder_join settings)
    self.status_encoder = nn.Sequential(nn.Linear(1 + (num_commands - 1) + 2, d_model), nn.ReLU(inplace=True),
                                        nn.Linear(d_model, d_model))
    self.type_embedding = nn.Embedding(3, d_model)   # 0 BEV, 1 ego status, 2 state token
    layer = nn.TransformerDecoderLayer(d_model, num_heads, activation=nn.GELU(), batch_first=True)
    self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers, norm=nn.LayerNorm(d_model))
    assert traj_decoder in ('direct', 'gru'), traj_decoder
    self.traj_decoder = traj_decoder
    self.gru_tp_scale = float(gru_tp_scale)   # F3 h0 input scale; 1.0 = TF++'s raw metres, LEAD uses 1/32
    n_traj_q = 1 if traj_decoder == 'direct' else traj_points
    self.queries = nn.Parameter(torch.zeros(1, 1 + n_traj_q, d_model))   # [speed, trajectory x n_traj_q]
    nn.init.normal_(self.queries, std=0.02)
    self.speed_head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(inplace=True), nn.Linear(d_model, num_speed_classes))
    if traj_decoder == 'direct':
      self.traj_head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(inplace=True), nn.Linear(d_model, traj_points * 2))
    else:   # F3
      self.traj_gru = nn.GRU(input_size=d_model, hidden_size=gru_hidden, batch_first=True)
      self.traj_tp_encoder = nn.Linear(2, gru_hidden)
      self.traj_out = nn.Linear(gru_hidden, 2)

    # --- F1 / F2 extra decoder K/V
    self.context_dim, self.extra_tp, self.radar_dim = int(context_dim), bool(extra_tp), int(radar_dim)
    if self.context_dim > 0:
      self.context_proj = nn.Conv2d(self.context_dim, d_model, kernel_size=1)
    if self.extra_tp:
      self.tp_extra_encoder = nn.Linear(2, d_model)
    if self.radar_dim > 0:
      self.radar_proj = nn.Linear(self.radar_dim, d_model)
      self.radar_pos = nn.Sequential(nn.Linear(2, d_model), nn.ReLU(inplace=True), nn.Linear(d_model, d_model))
    if self.context_dim > 0 or self.extra_tp or self.radar_dim > 0:
      self.type_embedding_extra = nn.Embedding(4, d_model)   # 0 context, 1 previous tp, 2 next tp, 3 radar

  # ------------------------------------------------------------------------------------------------------------ inputs
  def box_map(self, centre, half_x, half_y):
    """(B, H, W) area fraction of each cell covered by an axis-aligned box (half extents in metres) at centre (B, 2)."""
    fx, fy = self.grid_forward[None], self.grid_lateral[None]
    cx, cy = centre[:, 0, None, None].to(fx.device), centre[:, 1, None, None].to(fx.device)
    c = self.cell
    ox = (torch.minimum(fx + c / 2, cx + half_x) - torch.maximum(fx - c / 2, cx - half_x)).clamp(min=0)
    oy = (torch.minimum(fy + c / 2, cy + half_y) - torch.maximum(fy - c / 2, cy - half_y)).clamp(min=0)
    return ox * oy / (c * c)

  def occupancy(self, objects, drivable, target_point):
    """objects / drivable (B, H, W) in [0, 1] on this grid -> (B, 6, H, W) in the original channel order."""
    bs = objects.shape[0]
    tp = target_point.float()
    tp = torch.stack([tp[:, 0].clamp(self.x_lo + 0.5, self.x_hi - 0.5), tp[:, 1].clamp(self.y_lo + 0.5, self.y_hi - 0.5)], 1)
    tgt = self.box_map(tp, 0.5, 0.5)
    ego = self.ego_map[None].expand(bs, -1, -1)
    return torch.stack([objects.float(), ego, tgt, self.grid_forward[None].expand(bs, -1, -1),
                        self.grid_lateral[None].expand(bs, -1, -1), drivable.float()], dim=1)

  def state(self, speed, command6, steer=None):
    bs = speed.shape[0]
    steer = torch.zeros(bs, 1, device=speed.device, dtype=torch.float32) if steer is None else steer.reshape(bs, 1).float()
    cmd = torch.cat([torch.zeros(bs, 1, device=speed.device), command6.float()], dim=1)[:, :self.num_commands]
    return torch.cat([speed.reshape(bs, 1).float(), steer, cmd], dim=1)

  def encode_tokens(self, tokens, token_mask):
    """(B, K, d) token encodings; empty slots -> learned null token (as the TF++ / LEAD coop_tokens)."""
    bs, k = tokens.shape[0], self.v2x_k
    null = self.token_null.expand(bs, k, -1)
    enc = self.token_proj(tokens.float()) + self.token_slot_embedding.weight[None, :k]
    return torch.where(token_mask[..., None] > 0.5, enc, null)

  def vehicle_attention(self, q, enc, tokens, token_mask):
    """alpha (B, K), inside (B, K), A_v (B, H, W)."""
    score = (self.veh_q(q)[:, None, :] * self.veh_k(enc)).sum(-1) / math.sqrt(self.d_model)
    valid = token_mask > 0.5
    alpha = torch.sigmoid(score) * valid.float()
    xy = tokens[..., :2].float() * self.token_xy_scale                          # metres, perception's ego frame
    inside = valid & (xy[..., 0] >= self.x_lo) & (xy[..., 0] < self.x_hi) & (xy[..., 1] >= self.y_lo) & (xy[..., 1] < self.y_hi)
    dx = self.grid_forward[None, None] - xy[..., 0, None, None]
    dy = self.grid_lateral[None, None] - xy[..., 1, None, None]
    blob = torch.exp(-(dx ** 2 + dy ** 2) / (2.0 * self.splat_sigma ** 2))      # (B, K, H, W)
    a_v = (blob * (alpha * inside.float())[..., None, None]).sum(1)
    return alpha, inside, a_v

  # ----------------------------------------------------------------------------------------------------------- forward
  def forward(self, bev_feature, occupancy, state, target_point, tokens=None, token_mask=None, splat_off=False,
              context=None, target_point_previous=None, target_point_next=None, radar_features=None, radar_xy=None):
    bs, _, h, w = bev_feature.shape
    assert (h, w) == (self.height, self.width), f'BEV {h}x{w} != planner grid {self.height}x{self.width}'
    occ = F.relu(self.bn_pre_1(self.conv_pre_1(occupancy)))
    occ = F.relu(self.bn_pre_2(self.conv_pre_2(occ)))
    feature = F.relu(self.bn_pre_1_f(self.conv_pre_1_f(bev_feature)))
    feature = F.relu(self.bn_pre_2_f(self.conv_pre_2_f(feature)))
    q = self.state_context(state)
    state_map = self.state_to_feature(q).view(bs, 1, h, w).expand(-1, self.fusion_feat_dim, -1, -1)
    temp = max(self.basis_temperature, 1e-6)
    basis = torch.sigmoid(self.basis_extractor(torch.cat([feature, state_map], dim=1)) / temp)
    gate = F.softmax(self.state_gate(state) / temp, dim=1)
    a_b = (basis * gate[:, :, None, None]).sum(1)                                 # (B, H, W), before the clip
    alpha = inside = a_v = lam = enc = None
    if self.use_tokens:
      if tokens is None:
        tokens = bev_feature.new_zeros(bs, self.v2x_k, 7)
        token_mask = bev_feature.new_zeros(bs, self.v2x_k)
      enc = self.encode_tokens(tokens, token_mask)
      lam = self.veh_lambda
      if not splat_off:
        alpha, inside, a_v = self.vehicle_attention(q, enc, tokens, token_mask)
        attention = (a_b + lam * a_v).clamp(0.0, 1.0)
      else:
        attention = a_b.clamp(0.0, 1.0)
    else:
      attention = a_b.clamp(0.0, 1.0)
    x = torch.cat((occ, feature * (attention[:, None] + 1.0)), dim=1)
    x = F.relu(self.bn_pre_1_f2(self.conv_pre_1_f2(x)))
    x = F.relu(self.bn_pre_2_f2(self.conv_pre_2_f2(x)))
    x = F.relu(self.bn1_1(self.conv1_1(x)))
    x = self.temporal_1(F.relu(self.bn1_2(self.conv1_2(x))))
    x = F.relu(self.bn2_1(self.conv2_1(x)))
    x = self.temporal_2(F.relu(self.bn2_2(self.conv2_2(x))))
    x = F.relu(self.bn3_1(self.conv3_1(x)))                                       # (B, d, H/8, W/8)
    th, tw = x.shape[-2:]
    bev_tok = x.flatten(2).transpose(1, 2) + sine_pos_2d(self.d_model, th, tw, x.device, x.dtype)[None]
    bev_tok = bev_tok + self.type_embedding.weight[0]
    status_in = torch.cat([state[:, 0:1] / 10.0, state[:, 3:2 + self.num_commands], target_point.float()[:, :2] / 32.0], dim=1)
    status_tok = (self.status_encoder(status_in) + self.type_embedding.weight[1])[:, None]
    memory = [bev_tok, status_tok]
    if self.context_dim > 0:   # F1
      assert context is not None and context.shape[1] == self.context_dim, 'context_dim > 0 needs the context feature'
      c = self.context_proj(context)
      ch, cw = c.shape[-2:]
      memory.append(c.flatten(2).transpose(1, 2) + sine_pos_2d(self.d_model, ch, cw, c.device, c.dtype)[None]
                    + self.type_embedding_extra.weight[0])
    if self.extra_tp:   # F2
      assert target_point_next is not None, 'extra_tp needs target_point_next'
      if target_point_previous is not None:   # TF++ has no previous target point: only the next one joins the K/V
        memory.append(self.tp_extra_encoder(target_point_previous.float()[:, None, :2] / 32.0) + self.type_embedding_extra.weight[1])
      memory.append(self.tp_extra_encoder(target_point_next.float()[:, None, :2] / 32.0) + self.type_embedding_extra.weight[2])
    if self.radar_dim > 0:   # F2
      assert radar_features is not None and radar_xy is not None
      memory.append(self.radar_proj(radar_features.float()) + self.radar_pos(radar_xy.float() / 32.0)
                    + self.type_embedding_extra.weight[3])
    if self.use_tokens:
      memory.append(enc + self.type_embedding.weight[2])
    memory = torch.cat(memory, dim=1)
    out_q = self.decoder(self.queries.expand(bs, -1, -1), memory)
    speed_logits = self.speed_head(out_q[:, 0])
    if self.traj_decoder == 'direct':
      checkpoints = self.traj_head(out_q[:, 1]).view(bs, self.traj_points, 2)
    else:   # F3: TF++ GRUWaypointsPredictorInterFuser on the traj_points trajectory queries
      h0 = self.traj_tp_encoder(target_point.float()[:, :2] * self.gru_tp_scale)[None]
      seq, _ = self.traj_gru(out_q[:, 1:], h0.contiguous())
      checkpoints = torch.cumsum(self.traj_out(seq), dim=1)
    out = dict(checkpoints=checkpoints, speed_logits=speed_logits, gate=gate, attention=attention,
               attention_basis=a_b.clamp(0.0, 1.0), attention_vehicle=a_v, alpha=alpha, inside=inside, lam=lam,
               num_bev_tokens=th * tw)
    if self.training:
      with torch.autocast(device_type=bev_feature.device.type, enabled=False):
        g = gate.detach().float()
        out['loss_mask'] = self.mask_loss(basis.float() * g[:, :, None, None], state, g)
        out['loss_gate'] = self.gate_prior_loss(gate.float(), state)
    return out

  # ------------------------------------------------------------------------------------------------ auxiliary losses
  # Copied from v2xstate_head.V2XStateHead @ b05bce4 (grid_x = lateral (+ right), y_forward = forward), unchanged.
  @staticmethod
  def _soft_between(v, lo, hi, s):
    return torch.sigmoid((v - lo) * s) * torch.sigmoid((hi - v) * s)

  def state_masks(self, state):
    bs = state.shape[0]; s = self._mask_sharpness; mr = self.max_range
    gx = self.grid_lateral[None].expand(bs, -1, -1); yf = self.grid_forward[None].expand(bs, -1, -1)
    speed = state[:, 0:1].clamp(min=0.0); steer = state[:, 1:2]; cmd = state[:, 2:2 + self.num_commands]
    v = lambda t: t.view(bs, 1, 1)
    forward_band = self._soft_between(yf, -2.0, v(torch.clamp(10.0 + 3.5 * speed, max=mr)), s)
    radius = torch.sqrt(gx ** 2 + yf ** 2)
    radius_gate = torch.sigmoid((v(torch.clamp(12.0 + 3.5 * speed, min=8.0, max=mr)) - radius) * s)
    angle = torch.atan2(gx, yf.clamp(min=1e-3))
    angle_gate = torch.sigmoid((v(torch.deg2rad(torch.clamp(35.0 + 6.0 * speed, min=25.0, max=60.0))) - angle.abs()) * s)
    forward_mask = forward_band * radius_gate * angle_gate
    turn_max = v(torch.deg2rad(torch.clamp(65.0 + 4.0 * speed, min=45.0, max=80.0)))
    turn_gate = torch.sigmoid((v(torch.clamp(10.0 + 3.0 * speed, min=6.0, max=mr)) - radius) * s)
    left_mask = forward_band * turn_gate * self._soft_between(-angle, 0.0, turn_max, s)
    right_mask = forward_band * turn_gate * self._soft_between(angle, 0.0, turn_max, s)
    near_mask = torch.sigmoid((v(torch.clamp(self._near_radius - 0.6 * speed, min=1.5, max=self._near_radius)) - radius) * s)
    c = lambda name: cmd[:, COMMAND_MAP[name]:COMMAND_MAP[name] + 1]
    steer_left, steer_right = steer.clamp(min=0.0), (-steer).clamp(min=0.0)
    masks = [near_mask, left_mask, forward_mask, right_mask]
    weights = [torch.clamp(1.0 - speed / 4.0, 0.0, 1.0),
               torch.clamp(c('left') + steer_left * 5.0, max=1.0),
               torch.clamp(c('straight') + c('lanefollow') + torch.clamp(1.0 - steer.abs() / 0.2, min=0.0), max=1.0),
               torch.clamp(c('right') + steer_right * 5.0, max=1.0)]
    if self.num_basis >= 5:
      ys = self._soft_between(yf, 0.0, v(torch.clamp(15.0 + 2.0 * speed, max=mr)), s)
      masks.append(ys * torch.exp(-0.5 * ((gx + self._lane_change_offset) / 1.8) ** 2)); weights.append(c('change_left'))
    if self.num_basis >= 6:
      masks.append(ys * torch.exp(-0.5 * ((gx - self._lane_change_offset) / 1.8) ** 2)); weights.append(c('change_right'))
    return masks[:self.num_basis], weights[:self.num_basis]

  def mask_loss(self, gated_basis, state, gate):
    masks, weights = self.state_masks(state)
    eps = 1e-6; total = gated_basis.new_zeros(()); wsum = gated_basis.new_zeros(())
    norm = lambda t: t / t.sum(dim=(1, 2), keepdim=True).clamp_min(eps)
    for k, (m, wt) in enumerate(zip(masks, weights)):
      w_k = wt.squeeze(-1) * gate[:, k]
      log_p = torch.log(norm(gated_basis[:, k].clamp(min=0.0) + eps).flatten(1) + eps)
      q = norm(m.clamp(min=0.0) + eps).flatten(1)
      kl = F.kl_div(log_p, q, reduction='none').sum(dim=1)
      total = total + (kl * w_k).sum(); wsum = wsum + w_k.sum()
    return total / (wsum + eps)

  def gate_prior_loss(self, gate, state):
    cmd_idx = state[:, 2:2 + self.num_commands].argmax(dim=1)
    to_basis = torch.zeros(self.num_commands, device=gate.device, dtype=torch.long)
    for name, b in (('straight', 2), ('lanefollow', 2), ('left', 1), ('right', 3), ('change_left', 1), ('change_right', 3)):
      to_basis[COMMAND_MAP[name]] = b if self.num_basis > b else 0
    idx = torch.arange(self.num_basis, device=gate.device, dtype=gate.dtype)
    prior = torch.exp(-0.5 * ((idx[None] - to_basis[cmd_idx][:, None].to(gate.dtype)) / self.gate_prior_sigma) ** 2)
    prior = prior / (prior.sum(dim=1, keepdim=True) + 1e-6)
    alpha = float(min(max(self.gate_prior_alpha, 0.0), 1.0))
    prior = (1.0 - alpha) / self.num_basis + alpha * prior
    return (prior * (torch.log(prior + 1e-6) - torch.log(gate + 1e-6))).sum(dim=1).mean()
