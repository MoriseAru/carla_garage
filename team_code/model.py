"""
The main model structure
"""
import transfuser_utils as t_u
from focal_loss import FocalLoss
import numpy as np
from pathlib import Path
from transfuser import TransfuserBackbone, TransformerDecoderLayerWithAttention, TransformerDecoderWithAttention
from bev_encoder import BevEncoder
from aim import AIMBackbone
from center_net import LidarCenterNetHead
import cv2

import copy
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image
from copy import deepcopy
import math
import os
from nav_planner import LateralPIDController, get_throttle



class V2XResidualAdapter(nn.Module):
  """Frozen-base V2XState plug-in (scheme A). The planning queries (checkpoint tokens + target-speed token) read the
  cooperative-vehicle tokens through cross-attention + MLP residuals whose output projections start at zero, so at
  initialisation the output equals the input for any tokens; the residual is multiplied by "any valid token" so a frame
  without cooperation (rate 0) is exactly the base model. An always-valid null key keeps the softmax defined."""

  def __init__(self, d_model, state_dim, k, num_layers=2, num_heads=8, dim_ff=512, content_only=False, calib=False, res_gain=False,
               aux=False, init_std=0.0, deep=0, d_ff_deep=512):
    super().__init__()
    self.k = k
    # deep > 0: one gated cross-attention + MLP block AFTER EACH of the `deep` decoder layers (queries read the tokens
    # between layers, so the token can change what later layers attend to in the BEV memory). Zero-initialised output
    # projections and the same availability gate: without a valid token every block is the identity -> rate 0 == base.
    self.deep = int(deep)
    if self.deep:
      self.deep_layers = nn.ModuleList()
      for _ in range(self.deep):
        blk = nn.Module()
        blk.ln_q = nn.LayerNorm(d_model); blk.ln_f = nn.LayerNorm(d_model)
        blk.attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        blk.mlp = nn.Sequential(nn.Linear(d_model, d_ff_deep), nn.GELU(), nn.Linear(d_ff_deep, d_model))
        nn.init.zeros_(blk.attn.out_proj.weight); nn.init.zeros_(blk.attn.out_proj.bias)
        nn.init.zeros_(blk.mlp[2].weight); nn.init.zeros_(blk.mlp[2].bias)
        self.deep_layers.append(blk)
    if aux:   # training-only head: regress the nearest connected hidden hazard's state from the adapted target-speed query (dense token signal)
      self.aux_head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(inplace=True), nn.Linear(d_model, 4))
    self.init_std = float(init_std)
    self.use_res_gain = bool(res_gain)
    if self.use_res_gain:   # unregularised scalar per layer on the token residual (init 1): lets the residual grow without fighting weight decay
      self.res_gain_param = nn.Parameter(torch.ones(num_layers))
    self.content_only = bool(content_only)
    # calib: a token-FREE residual on the planning queries (zero-initialised MLP), trained first with the tokens switched
    # off and then frozen. It absorbs whatever re-calibration of the frozen base the cached frames admit, so the token
    # residual trained afterwards cannot claim it; rate 0 then equals "base + calib" (a V2X-free model) exactly.
    self.use_calib = bool(calib)
    if self.use_calib:
      calib_ff = 512   # fixed so a trained calibration stage can be copied into adapters of any width
      self.calib = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, calib_ff), nn.GELU(), nn.Linear(calib_ff, d_model))
      nn.init.zeros_(self.calib[3].weight)
      nn.init.zeros_(self.calib[3].bias)
    # content_only: the residual can only be a function of the token CONTENTS -- no null token, no slot embedding, no bias
    # on the value/output/MLP-output projections, and the MLP acts on the attention output instead of on the queries.
    # Without it the MLP path (a function of the base features alone) and the always-valid null token let the adapter
    # learn a token-independent re-calibration of the frozen base (seen 2026-09-17: 90-99% of attention on the null token).
    self.coop_proj = nn.Sequential(nn.Linear(state_dim, d_model), nn.ReLU(inplace=True), nn.Linear(d_model, d_model, bias=not self.content_only))
    if not self.content_only:
      self.slot_embed = nn.Embedding(k, d_model)
      self.null_token = nn.Parameter(torch.zeros(1, 1, d_model))
      nn.init.normal_(self.null_token, std=0.02)
    self.layers = nn.ModuleList()
    for _ in range(num_layers):
      layer = nn.Module()
      layer.ln_q = nn.LayerNorm(d_model)
      layer.ln_f = nn.LayerNorm(d_model)
      layer.attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True, bias=not self.content_only)
      layer.mlp = nn.Sequential(nn.Linear(d_model, dim_ff), nn.GELU(), nn.Linear(dim_ff, d_model, bias=not self.content_only))
      if self.init_std > 0:   # small non-zero start: the token path is active from step 0 (rate 0 still exact via the gate)
        nn.init.normal_(layer.attn.out_proj.weight, std=self.init_std)
        nn.init.normal_(layer.mlp[2].weight, std=self.init_std)
      else:
        nn.init.zeros_(layer.attn.out_proj.weight)
        nn.init.zeros_(layer.mlp[2].weight)
      if layer.attn.out_proj.bias is not None:
        nn.init.zeros_(layer.attn.out_proj.bias)
      if layer.mlp[2].bias is not None:
        nn.init.zeros_(layer.mlp[2].bias)
      self.layers.append(layer)
    self.last_delta = None   # (bs, Lq, d) residual actually added, for diagnostics
    self.last_attn = None    # list over layers of (bs, Lq, 1 + K) attention weights when need_weights=True

  def calibrated(self, queries):
    return queries + self.calib(queries) if self.use_calib else queries

  def tokens(self, coop_states, coop_mask):
    """(tok (bs, 1+K or K, d), key_padding_mask, has (bs,)) -- shared by the output block and the deep blocks."""
    bs, k = coop_mask.shape
    valid = coop_mask > 0.5
    has = valid.any(dim=1)
    if self.content_only:
      tok = self.coop_proj(coop_states); kpm = ~valid
      kpm[~has, 0] = False
    else:
      tok = self.coop_proj(coop_states) + self.slot_embed.weight[None, :k]
      tok = torch.cat((self.null_token.expand(bs, 1, -1).to(tok.dtype), tok), dim=1)
      kpm = torch.cat((torch.zeros(bs, 1, dtype=torch.bool, device=coop_mask.device), ~valid), dim=1)
    return tok, kpm, has

  def deep_step(self, x, li, tok, kpm, has):
    """Residual read of the tokens after decoder layer `li`; exactly the identity for rows without a valid token."""
    blk = self.deep_layers[li]
    collect = bool(getattr(self, 'collect_attn', False))   # diagnostics (tools/v2x_attention_mass.py) set this; off in training / inference
    a, w = blk.attn(blk.ln_q(x), tok, tok, key_padding_mask=kpm, need_weights=collect)
    if collect:
      if li == 0:
        self.last_attn = []
      self.last_attn.append(w)
    y = x + a
    y = y + blk.mlp(blk.ln_f(y))
    return x + (y - x) * has[:, None, None].to(x.dtype)

  def forward(self, queries, coop_states, coop_mask, need_weights=False):
    queries = self.calibrated(queries)   # token-free part (identity unless calib)
    if coop_states is None or coop_mask is None:
      self.last_delta = None
      return queries
    if self.deep:                        # deep mode: the token blocks live inside the decoder (see LidarCenterNet.v2x_join)
      self.last_delta = None
      return queries
    tok, kpm, has = self.tokens(coop_states, coop_mask)
    x = queries
    attn = []
    for li, layer in enumerate(self.layers):
      a, w = layer.attn(layer.ln_q(x), tok, tok, key_padding_mask=kpm, need_weights=need_weights)
      g = self.res_gain_param[li] if self.use_res_gain else 1.0
      if self.content_only:
        x = x + g * (a + layer.mlp(layer.ln_f(a)))      # everything added is a function of the attended token contents
      else:
        x = x + g * a
        x = x + g * layer.mlp(layer.ln_f(x))
      if need_weights:
        attn.append(w)
    delta = (x - queries) * has[:, None, None].to(queries.dtype)
    self.last_delta = delta.detach()
    self.last_attn = attn if need_weights else None
    return queries + delta

# Training-mode study, follow-up (2026-11-07, OmniV2X discussion; HANDOVER 6647).
# Planning-decoder modules re-initialised by tfm_reinit_planner (perturbed start): everything that turns the backbone's
# fused BEV map + speed/command into checkpoints and target speed. Perception (backbone + aux heads) keeps the base.
PLANNER_PREFIXES = ('change_channel.', 'extra_sensor_encoder.', 'extra_sensor_pos_embed', 'join.', 'checkpoint_query',
                    'checkpoint_decoder.', 'target_speed_network.')


def reset_planner(model, fresh_sd):
  """Copy the freshly initialised planning-decoder tensors (fresh_sd = state_dict of an untouched model) into model.
  Returns the names reset."""
  sd = model.state_dict()
  names = [k for k in sd if k.startswith(PLANNER_PREFIXES)]
  assert names, 'reset_planner: no planning-decoder tensors found'
  model.load_state_dict({k: fresh_sd[k] for k in names}, strict=False)
  return names


def mem_drop_mask(bs, grid_hw, n_mem, p, lo, hi, device):
  """memory_key_padding_mask (True = hidden) for the planning decoder: per sample, with probability p, one contiguous
  rectangle of the BEV token grid covering a fraction ~U(lo, hi) of it is hidden. The memory is
  [H*W BEV tokens (row-major), speed/command token, coop tokens...]; only BEV tokens are ever hidden."""
  h, w = grid_hw
  m = torch.zeros(bs, n_mem, dtype=torch.bool)
  for b in range(bs):
    if torch.rand(()) >= p:
      continue
    a = float(lo + (hi - lo) * torch.rand(()))
    ratio = float(torch.exp((torch.rand(()) * 2 - 1) * 0.6931))   # aspect in [1/2, 2]
    bh = int(min(h, max(1, round((a * h * w * ratio) ** 0.5))))
    bw = int(min(w, max(1, round(a * h * w / bh))))
    r0 = int(torch.randint(0, h - bh + 1, ()))
    c0 = int(torch.randint(0, w - bw + 1, ()))
    g = torch.zeros(h, w, dtype=torch.bool)
    g[r0:r0 + bh, c0:c0 + bw] = True
    m[b, :h * w] = g.flatten()
  return m.to(device)


class LidarCenterNet(nn.Module):
  """
  The main model class. It can run all model configurations.
  """

  def __init__(self, config):
    super().__init__()
    self.config = config
    self.lateral_pid_controller = LateralPIDController(self.config)

    self.speed_histogram = []
    self.make_histogram = int(os.environ.get('HISTOGRAM', 0))

    if self.config.backbone == 'transFuser':
      self.backbone = TransfuserBackbone(config)
    elif self.config.backbone == 'aim':
      self.backbone = AIMBackbone(config)
    elif self.config.backbone == 'bev_encoder':
      self.backbone = BevEncoder(config)
    else:
      raise ValueError('The chosen vision backbone does not exist. '
                       'The options are: transFuser, aim, bev_encoder')

    if self.config.use_tp:
      target_point_size = 4 if self.config.two_tp_input else 2
    else:
      target_point_size = 0

    self.extra_sensors = self.config.use_velocity or self.config.use_discrete_command
    extra_sensor_channels = 0
    if self.extra_sensors:
      extra_sensor_channels = self.config.extra_sensor_channels
      if self.config.transformer_decoder_join:
        extra_sensor_channels = self.config.gru_input_size

    # prediction heads
    if self.config.detect_boxes:
      self.head = LidarCenterNetHead(self.config)

    if self.config.use_semantic:
      self.semantic_decoder = t_u.PerspectiveDecoder(
          in_channels=self.backbone.num_image_features,
          out_channels=self.config.num_semantic_classes,
          inter_channel_0=self.config.deconv_channel_num_0,
          inter_channel_1=self.config.deconv_channel_num_1,
          inter_channel_2=self.config.deconv_channel_num_2,
          scale_factor_0=self.backbone.perspective_upsample_factor // self.config.deconv_scale_factor_0,
          scale_factor_1=self.backbone.perspective_upsample_factor // self.config.deconv_scale_factor_1)

    if self.config.use_bev_semantic:
      self.bev_semantic_decoder = nn.Sequential(
          nn.Conv2d(self.config.bev_features_chanels,
                    self.config.bev_features_chanels,
                    kernel_size=(3, 3),
                    stride=1,
                    padding=(1, 1),
                    bias=True), nn.ReLU(inplace=True),
          nn.Conv2d(self.config.bev_features_chanels,
                    self.config.num_bev_semantic_classes,
                    kernel_size=(1, 1),
                    stride=1,
                    padding=0,
                    bias=True),
          nn.Upsample(size=(self.config.lidar_resolution_height, self.config.lidar_resolution_width),
                      mode='bilinear',
                      align_corners=False))

      # Computes which pixels are visible in the camera. We mask the others.
      _, valid_voxels = t_u.create_projection_grid(self.config)
      valid_bev_pixels = torch.max(valid_voxels, dim=3, keepdim=False)[0].unsqueeze(1)
      # Conversion from CARLA coordinates x depth, y width to image coordinates x width, y depth.
      # Analogous to transpose after the LiDAR histogram
      valid_bev_pixels = torch.transpose(valid_bev_pixels, 2, 3).contiguous()
      valid_bev_pixels_inv = 1.0 - valid_bev_pixels
      # Register as parameter so that it will automatically be moved to the correct GPU with the rest of the network
      self.valid_bev_pixels = nn.Parameter(valid_bev_pixels, requires_grad=False)
      self.valid_bev_pixels_inv = nn.Parameter(valid_bev_pixels_inv, requires_grad=False)

    if self.config.use_depth:
      self.depth_decoder = t_u.PerspectiveDecoder(
          in_channels=self.backbone.num_image_features,
          out_channels=1,
          inter_channel_0=self.config.deconv_channel_num_0,
          inter_channel_1=self.config.deconv_channel_num_1,
          inter_channel_2=self.config.deconv_channel_num_2,
          scale_factor_0=self.backbone.perspective_upsample_factor // self.config.deconv_scale_factor_0,
          scale_factor_1=self.backbone.perspective_upsample_factor // self.config.deconv_scale_factor_1)

    self.dual_head = bool(self.config.use_v2x and getattr(self.config, 'v2x_dual_head', 0)
                          and self.config.transformer_decoder_join and self.config.use_controller_input_prediction)
    # the tp_attention path appends a target-point token to the decoder memory after the coop tokens; the sensor-only
    # memory built below would not contain it, so the two passes would differ by more than the coop tokens.
    assert not (self.dual_head and self.config.tp_attention), 'v2x_dual_head and tp_attention are not supported together'
    self.v2x_adapter_on = bool(self.config.use_v2x and getattr(self.config, 'use_v2x_adapter', 0)
                               and self.config.transformer_decoder_join and self.config.use_controller_input_prediction)
    assert not (self.v2x_adapter_on and (self.dual_head or self.config.tp_attention or getattr(self.config, 'use_v2x_aux', 0)
                                         or getattr(self.config, 'use_v2x_aux_reg', 0))), \
        'use_v2x_adapter (frozen-base residual adapter) does not combine with dual_head / tp_attention / aux heads'
    if self.config.use_controller_input_prediction:
      if self.config.transformer_decoder_join:
        ts_input_channel = self.config.gru_input_size
      else:
        ts_input_channel = self.config.gru_hidden_size
      if self.config.input_path_to_target_speed_network:
        extra_dimensions = 2 * self.config.predict_checkpoint_len
        self.target_speed_network = nn.Sequential(
            nn.Linear(ts_input_channel + extra_dimensions, ts_input_channel + extra_dimensions), nn.ReLU(inplace=True),
            nn.Linear(ts_input_channel + extra_dimensions, len(config.target_speeds)))
      else:
        self.target_speed_network = nn.Sequential(nn.Linear(ts_input_channel, ts_input_channel), nn.ReLU(inplace=True),
                                                  nn.Linear(ts_input_channel, len(config.target_speeds)))
      if self.dual_head:
        # scheme D: a separate head for frames where cooperation is available; same architecture, routed by the coop mask
        self.target_speed_network_coop = copy.deepcopy(self.target_speed_network)

    if self.config.use_controller_input_prediction or self.config.use_wp_gru:
      if self.config.transformer_decoder_join:
        decoder_norm = nn.LayerNorm(self.config.gru_input_size)
        if self.config.tp_attention:
          self.tp_encoder = nn.Sequential(nn.Linear(target_point_size, 128), nn.ReLU(inplace=True),
                                          nn.Linear(128, self.config.gru_input_size))
          self.tp_pos_embed = nn.Parameter(torch.zeros(1, self.config.gru_input_size))

          # Pytorch does not support attention visualization, so we need a custom implementation.
          decoder_layer = TransformerDecoderLayerWithAttention(self.config.gru_input_size,
                                                               self.config.num_decoder_heads,
                                                               activation=nn.GELU())
          self.join = TransformerDecoderWithAttention(decoder_layer,
                                                      num_layers=self.config.num_transformer_decoder_layers,
                                                      norm=decoder_norm)
        else:
          decoder_layer = nn.TransformerDecoderLayer(self.config.gru_input_size,
                                                     self.config.num_decoder_heads,
                                                     activation=nn.GELU(),
                                                     batch_first=True)
          self.join = torch.nn.TransformerDecoder(decoder_layer,
                                                  num_layers=self.config.num_transformer_decoder_layers,
                                                  norm=decoder_norm)
        # We don't have an encoder, so we directly use it on the features
        self.encoder_pos_encoding = PositionEmbeddingSine(self.config.gru_input_size // 2, normalize=True)
        self.extra_sensor_pos_embed = nn.Parameter(torch.zeros(1, self.config.gru_input_size))
        if self.config.use_v2x and self.v2x_adapter_on:
          # scheme A: memory stays the base's; planning queries get a zero-initialised residual from the coop tokens
          self.v2x_adapter = V2XResidualAdapter(self.config.gru_input_size, self.config.v2x_state_dim, self.config.v2x_k,
                                                num_layers=getattr(self.config, 'v2x_adapter_layers', 2),
                                                num_heads=getattr(self.config, 'v2x_adapter_heads', 8),
                                                dim_ff=getattr(self.config, 'v2x_adapter_ffn', 512),
                                                content_only=getattr(self.config, 'v2x_adapter_content_only', 0),
                                                calib=getattr(self.config, 'v2x_adapter_calib', 0),
                                                res_gain=getattr(self.config, 'v2x_adapter_res_gain', 0),
                                                aux=getattr(self.config, 'v2x_adapter_aux', 0),
                                                init_std=getattr(self.config, 'v2x_adapter_init_std', 0.0),
                                                deep=self.config.num_transformer_decoder_layers if getattr(self.config, 'v2x_adapter_deep', 0) else 0,
                                                d_ff_deep=getattr(self.config, 'v2x_adapter_ffn', 512))
          assert not (getattr(self.config, 'v2x_adapter_deep', 0) and self.config.tp_attention), 'deep adapter needs the plain nn.TransformerDecoder'
        elif self.config.use_v2x:
          d_model = self.config.gru_input_size
          self.coop_proj = nn.Sequential(nn.Linear(self.config.v2x_state_dim, d_model), nn.ReLU(inplace=True),
                                         nn.Linear(d_model, d_model))
          self.coop_slot_embedding = nn.Embedding(self.config.v2x_k, d_model)
          self.coop_null = nn.Parameter(torch.zeros(1, 1, d_model))  # stands in for empty / non-connected slots
          if self.config.use_v2x_aux:
            self.hidden_hazard_head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(inplace=True), nn.Linear(d_model, 1))
          if getattr(self.config, 'use_v2x_aux_reg', 0):
            self.hidden_reg_head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(inplace=True), nn.Linear(d_model, 4))

        self.change_channel = nn.Conv2d(self.backbone.num_features, self.config.gru_input_size, kernel_size=1)
        if getattr(self.config, 'use_obj_query_tokens', 0):   # HANDOVER 10947; built only when on (base state_dict / RNG unchanged)
          assert not self.config.use_v2x, 'use_obj_query_tokens and use_v2x are mutually exclusive'
          from obj_query_tokens import ObjQueryTokens   # pylint: disable=import-outside-toplevel
          assert self.extra_sensors, 'use_obj_query_tokens reads the ego velocity token (use_velocity)'
          self.obj_query = ObjQueryTokens(self.config.bev_features_chanels, self.config.gru_input_size,
                                          n_query=self.config.obj_query_n, n_layers=self.config.obj_query_layers,
                                          d_out=self.config.gru_input_size, pool=self.config.obj_query_pool)

        if self.config.use_wp_gru:
          if self.config.multi_wp_output:
            self.wp_query = nn.Parameter(
                torch.zeros(1, 2 * (self.config.pred_len // self.config.wp_dilation) + 1, self.config.gru_input_size))

            self.wp_decoder = GRUWaypointsPredictorInterFuser(input_dim=self.config.gru_input_size,
                                                              hidden_size=self.config.gru_hidden_size,
                                                              waypoints=(config.pred_len // self.config.wp_dilation),
                                                              target_point_size=target_point_size)
            self.wp_decoder_1 = GRUWaypointsPredictorInterFuser(input_dim=self.config.gru_input_size,
                                                                hidden_size=self.config.gru_hidden_size,
                                                                waypoints=(config.pred_len // self.config.wp_dilation),
                                                                target_point_size=target_point_size)
            self.select_wps = nn.Linear(self.config.gru_input_size, 1)
          else:
            self.wp_query = nn.Parameter(
                torch.zeros(1, (config.pred_len // self.config.wp_dilation), self.config.gru_input_size))

            self.wp_decoder = GRUWaypointsPredictorInterFuser(input_dim=self.config.gru_input_size,
                                                              hidden_size=self.config.gru_hidden_size,
                                                              waypoints=(config.pred_len // self.config.wp_dilation),
                                                              target_point_size=target_point_size)

        if self.config.use_controller_input_prediction:
          # + 1 for the target speed token
          self.checkpoint_query = nn.Parameter(
              torch.zeros(1, self.config.predict_checkpoint_len + 1, self.config.gru_input_size))
          if getattr(self.config, 'use_bridgedrive', 0):
            # BridgeDrive: the 10 checkpoint queries become the ego queries of the diffusion-bridge head; the GRU is not built
            from bridgedrive_head import BridgeDriveHead   # pylint: disable=import-outside-toplevel
            self.bridgedrive_head = BridgeDriveHead(
                num_poses=self.config.predict_checkpoint_len, d_model=self.config.bridgedrive_d_model,
                d_ffn=self.config.bridgedrive_d_ffn, num_heads=self.config.bridgedrive_num_head, dropout=self.config.bridgedrive_dropout,
                in_bev_dims=self.backbone.num_features, max_x=self.config.max_x, max_y=self.config.max_y,
                anchor_path=self.config.bridgedrive_anchor_path, stats_path=self.config.bridgedrive_stats_path,
                step_num=self.config.bridgedrive_step_num, num_layers=self.config.bridgedrive_num_layers,
                zero_last_y=bool(self.config.bridgedrive_zero_last_y), swap_xy=bool(getattr(self.config, 'bridgedrive_bev_swap_xy', 0)),
                num_anchors=int(getattr(self.config, 'bridgedrive_num_anchors', 60)))
            assert self.config.bridgedrive_d_model == self.config.gru_input_size, 'ego queries must have the head width'
          elif getattr(self.config, 'use_v2xstate_head', 0):
            # original V2XState planner on bev_feature_grid; the GRU is not built (the 11th query still feeds the speed head)
            from v2xstate_head import V2XStateHead   # pylint: disable=import-outside-toplevel
            assert self.config.detect_boxes and self.config.use_bev_semantic, 'the V2XState head builds its occupancy from the detection and BEV-semantic heads'
            hw = (self.config.lidar_resolution_height // self.config.bev_down_sample_factor,
                  self.config.lidar_resolution_width // self.config.bev_down_sample_factor)
            self.v2xstate_head = V2XStateHead(
                feature_dim=self.config.bev_features_chanels, height=hw[0], width=hw[1], min_x=self.config.min_x,
                max_x=self.config.max_x, min_y=self.config.min_y, max_y=self.config.max_y, num_basis=self.config.v2xstate_num_basis,
                basis_temperature=self.config.v2xstate_temperature, traj_points=self.config.predict_checkpoint_len,
                basis_source=self.config.v2xstate_basis_source)
          else:
            self.checkpoint_decoder = GRUWaypointsPredictorInterFuser(input_dim=self.config.gru_input_size,
                                                                      hidden_size=self.config.gru_hidden_size,
                                                                      waypoints=self.config.predict_checkpoint_len,
                                                                      target_point_size=target_point_size)

        self.reset_parameters()

      else:
        if self.config.learn_origin:
          join_output_features = self.config.gru_hidden_size + 2
        else:
          join_output_features = self.config.gru_hidden_size
        # waypoints prediction
        self.join = nn.Sequential(
            nn.Linear(self.backbone.num_features + extra_sensor_channels, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, join_output_features),
            nn.ReLU(inplace=True),
        )

        if self.config.use_wp_gru:
          self.wp_decoder = GRUWaypointsPredictorTransFuser(self.config,
                                                            pred_len=(config.pred_len // self.config.wp_dilation),
                                                            hidden_size=self.config.gru_hidden_size,
                                                            target_point_size=target_point_size)

        if self.config.use_controller_input_prediction:
          self.checkpoint_decoder = GRUWaypointsPredictorTransFuser(self.config,
                                                                    pred_len=self.config.predict_checkpoint_len,
                                                                    hidden_size=self.config.gru_hidden_size,
                                                                    target_point_size=target_point_size)

    if self.config.use_wp_gru or self.config.use_controller_input_prediction:
      if self.extra_sensors:
        extra_size = 0
        if self.config.use_velocity:
          # Lazy version of normalizing the input over the dataset statistics.
          self.velocity_normalization = nn.BatchNorm1d(1, affine=False)
          extra_size += 1
        if self.config.use_discrete_command:
          extra_size += 6
        self.extra_sensor_encoder = nn.Sequential(nn.Linear(extra_size, 128), nn.ReLU(inplace=True),
                                                  nn.Linear(128, extra_sensor_channels), nn.ReLU(inplace=True))

    # pid controllers for waypoints
    self.turn_controller = t_u.PIDController(k_p=config.turn_kp,
                                             k_i=config.turn_ki,
                                             k_d=config.turn_kd,
                                             n=config.turn_n)
    self.speed_controller = t_u.PIDController(k_p=config.speed_kp,
                                              k_i=config.speed_ki,
                                              k_d=config.speed_kd,
                                              n=config.speed_n)

    # PID controller for directly predicted input
    self.turn_controller_direct = t_u.PIDController(k_p=self.config.turn_kp,
                                                    k_i=self.config.turn_ki,
                                                    k_d=self.config.turn_kd,
                                                    n=self.config.turn_n)

    self.speed_controller_direct = t_u.PIDController(k_p=self.config.speed_kp,
                                                     k_i=self.config.speed_ki,
                                                     k_d=self.config.speed_kd,
                                                     n=self.config.speed_n)
    if self.config.use_speed_weights:
      self.speed_weights = torch.tensor(self.config.target_speed_weights)
    else:
      self.speed_weights = torch.ones_like(torch.tensor(self.config.target_speed_weights))

    self.semantic_weights = torch.tensor(self.config.semantic_weights)
    self.bev_semantic_weights = torch.tensor(self.config.bev_semantic_weights)

    if self.config.use_label_smoothing:
      label_smoothing = self.config.label_smoothing_alpha
    else:
      label_smoothing = 0.0

    if self.config.use_focal_loss:
      self.loss_speed = FocalLoss(alpha=self.speed_weights, gamma=self.config.focal_loss_gamma)

    else:
      self.loss_speed = nn.CrossEntropyLoss(weight=self.speed_weights, label_smoothing=label_smoothing)

    self.loss_semantic = nn.CrossEntropyLoss(weight=self.semantic_weights, label_smoothing=label_smoothing)
    self.loss_bev_semantic = nn.CrossEntropyLoss(weight=self.bev_semantic_weights,
                                                 label_smoothing=label_smoothing,
                                                 ignore_index=-1)
    if self.config.multi_wp_output:
      self.selection_loss = nn.BCEWithLogitsLoss()

    if getattr(self.config, 'use_v2xs_planner', 0):
      # V2XState planner v2 (HANDOVER 15041): replaces the TF++ trunk decoder, GRU / V2XState head and target-speed MLP.
      # The planner reads bev_feature_grid + detached CenterNet / BEV-semantic outputs; tokens only when use_v2x.
      from v2xs_planner import V2XSPlanner, metric_grid   # pylint: disable=import-outside-toplevel
      assert self.config.backbone == 'transFuser' and self.config.use_controller_input_prediction
      assert not (self.config.use_wp_gru or self.config.tp_attention or getattr(self.config, 'use_v2xstate_head', 0)
                  or getattr(self.config, 'use_bridgedrive', 0) or self.v2x_adapter_on or self.dual_head)
      for name in ('join', 'change_channel', 'encoder_pos_encoding', 'extra_sensor_pos_embed', 'extra_sensor_encoder',
                   'velocity_normalization', 'checkpoint_query', 'checkpoint_decoder', 'target_speed_network', 'tp_encoder',
                   'tp_pos_embed', 'coop_proj', 'coop_slot_embedding', 'coop_null', 'hidden_hazard_head', 'hidden_reg_head',
                   'v2xstate_head', 'wp_query'):
        if hasattr(self, name):
          delattr(self, name)
      gh = gw = int(self.config.lidar_resolution_height // self.config.bev_down_sample_factor)
      # fork layout (tools/bridgedrive_smoke.py check 1): column = x forward, row = y right, both ascending
      gf, gl = metric_grid(gh, gw, self.config.min_x, self.config.max_x, self.config.min_y, self.config.max_y, x_axis='col')
      self.v2xs_planner = V2XSPlanner(
          feature_dim=self.config.bev_features_chanels, grid_forward=gf, grid_lateral=gl, use_tokens=bool(self.config.use_v2x),
          num_speed_classes=len(self.config.target_speeds), traj_points=self.config.predict_checkpoint_len,
          d_model=self.config.gru_input_size, num_layers=self.config.num_transformer_decoder_layers,
          num_heads=self.config.num_decoder_heads, num_basis=self.config.v2xstate_num_basis,
          basis_temperature=self.config.v2xstate_temperature, v2x_k=self.config.v2x_k,
          state_dim=self.config.v2x_state_dim, token_xy_scale=32.0,
          splat_sigma=float(getattr(self.config, 'v2xs_splat_sigma', 2.0)),
          traj_decoder=getattr(self.config, 'v2xs_traj_decoder', 'direct'), gru_hidden=self.config.gru_hidden_size,
          context_dim=self.backbone.num_features if getattr(self.config, 'v2xs_context_kv', 0) else 0,
          extra_tp=bool(getattr(self.config, 'v2xs_status_kv', 0)), radar_dim=0)

  def reset_parameters(self):
    if getattr(self.config, 'use_v2xs_planner', 0):
      return
    if self.config.use_wp_gru:
      nn.init.uniform_(self.wp_query)
    if self.config.use_controller_input_prediction:
      nn.init.uniform_(self.checkpoint_query)
    if self.extra_sensors:
      nn.init.uniform_(self.extra_sensor_pos_embed)
    if self.config.tp_attention:
      nn.init.uniform_(self.tp_pos_embed)

  def adapt_state_dict_for_bev_fusion(self, sd):
    """A V2X-free base checkpoint into a use_v2x_bev model: the lidar stem conv gained input channels; copy the base
    weights into the histogram channel(s) and ZERO the new raster channels, so the network is bitwise the base at init.
    Returns (adapted state dict, list of padded keys)."""
    own = self.state_dict(); out = dict(sd); padded = []
    for k, v in sd.items():
      if k in own and own[k].shape != v.shape:
        assert v.dim() == 4 and own[k].dim() == 4 and own[k].shape[0] == v.shape[0] and own[k].shape[2:] == v.shape[2:] \
            and own[k].shape[1] > v.shape[1] and 'lidar_encoder' in k, f'unexpected shape change {k}: {tuple(v.shape)} -> {tuple(own[k].shape)}'
        w = torch.zeros(own[k].shape, dtype=v.dtype); w[:, :v.shape[1]] = v; out[k] = w; padded.append(k)
    return out, padded

  def v2x_join(self, query, memory, coop_states, coop_mask):
    """Decoder pass for the checkpoint queries with the frozen-base adapter. Output block only: join -> adapter.
    Deep: unroll self.join layer by layer (bitwise equal to nn.TransformerDecoder), insert the adapter block after each
    layer, final norm, then the (frozen) calibration residual. Without tokens both paths reproduce the base decoder."""
    ad = self.v2x_adapter
    if not ad.deep:
      return ad(self.join(query, memory), coop_states, coop_mask)
    if coop_states is None or coop_mask is None:
      return ad.calibrated(self.join(query, memory))
    tok, kpm, has = ad.tokens(coop_states, coop_mask)
    x = query
    for li, layer in enumerate(self.join.layers):
      x = layer(x, memory)
      x = ad.deep_step(x, li, tok, kpm, has)
    if self.join.norm is not None:
      x = self.join.norm(x)
    return ad.calibrated(x)

  def coop_tokens(self, coop_states, coop_mask, bs):
    """(bs, K, d) cooperative-vehicle tokens; invalid or non-connected slots become the learned null token."""
    k = self.config.v2x_k
    null = self.coop_null.expand(bs, k, -1)
    if coop_states is None:
      return null
    if self.training and getattr(self.config, 'v2x_shuffle_train', 0) and bs > 1:   # content control: another sample's tokens
      coop_states, coop_mask = torch.roll(coop_states, 1, dims=0), torch.roll(coop_mask, 1, dims=0)
    tok = self.coop_proj(coop_states) + self.coop_slot_embedding.weight[None, :k]
    return torch.where(coop_mask[..., None] > 0.5, tok, null)

  def forward(self, rgb, lidar_bev, target_point, ego_vel, command, target_point_next=None, coop_states=None, coop_mask=None,
              also_sensor_only=False, checkpoint_label=None):
    bs = rgb.shape[0]
    self._aux_logit = None   # hidden-hazard auxiliary prediction (scheme C), read by compute_loss
    self._aux_reg = None     # nearest connected hidden hazard state regression (scheme C+)
    self._ts_sensor = None   # sensor-only target speed from the null-token decoder pass (scheme D), read by compute_loss
    self._objq = None        # implicit object-query predictions (use_obj_query_tokens), read by compute_loss
    self._v2xs = None        # V2XState head outputs (gate, attention, basis, aux losses), read by compute_loss / the agent
    pred_bounding_box_early = pred_bev_semantic_early = None
    if self.config.two_tp_input:
      target_point = torch.cat((target_point, target_point_next), axis=1)

    if self.config.backbone == 'transFuser':
      bev_feature_grid, fused_features, image_feature_grid = self.backbone(rgb, lidar_bev)
    elif self.config.backbone == 'aim':
      fused_features, image_feature_grid = self.backbone(rgb)
    elif self.config.backbone == 'bev_encoder':
      bev_feature_grid, fused_features, image_feature_grid = self.backbone(rgb, lidar_bev)
    else:
      raise ValueError('The chosen vision backbone does not exist. '
                       'The options are: transFuser, aim, bev_encoder')

    if getattr(self.config, 'use_v2xs_planner', 0):
      return self._forward_v2xs_planner(bev_feature_grid, image_feature_grid, target_point, ego_vel, command,
                                        coop_states, coop_mask, fused_features=fused_features,
                                        target_point_next=target_point_next)

    pred_wp = None
    pred_target_speed = None
    pred_checkpoint = None
    attention_weights = None
    pred_wp_1 = None
    selected_path = None

    bev_map = fused_features   # (bs, num_features, H, W) raw fused BEV map: grid-sampled by the BridgeDrive head
    if self.config.use_wp_gru or self.config.use_controller_input_prediction:
      if self.config.transformer_decoder_join:
        fused_features = self.change_channel(fused_features)
        fused_features = fused_features + self.encoder_pos_encoding(fused_features)
        grid_hw = tuple(fused_features.shape[-2:])   # BEV token grid (rows, cols) of the decoder memory
        fused_features = torch.flatten(fused_features, start_dim=2)
        if self.config.tp_attention:
          num_pixel_tokens = fused_features.shape[2]

      # Concatenate extra sensor information
      if self.extra_sensors:
        extra_sensors = []
        if self.config.use_velocity:
          extra_sensors.append(self.velocity_normalization(ego_vel))
        if self.config.use_discrete_command:
          extra_sensors.append(command)
        extra_sensors = torch.cat(extra_sensors, axis=1)
        extra_sensors = self.extra_sensor_encoder(extra_sensors)

        if self.config.transformer_decoder_join:
          extra_sensors = extra_sensors + self.extra_sensor_pos_embed.repeat(bs, 1)
          fused_features = torch.cat((fused_features, extra_sensors.unsqueeze(2)), axis=2)
        else:
          fused_features = torch.cat((fused_features, extra_sensors), axis=1)

      if self.config.transformer_decoder_join:
        fused_features = torch.permute(fused_features, (0, 2, 1))
        sensor_features = None
        if self.config.use_v2x and not self.v2x_adapter_on:  # V2XState plug-in: cooperative vehicle states join the decoder memory
          if self.dual_head and also_sensor_only:   # same memory with every slot nulled: what the model sees without cooperation
            sensor_features = torch.cat((fused_features, self.coop_tokens(None, None, bs)), dim=1)
          fused_features = torch.cat((fused_features, self.coop_tokens(coop_states, coop_mask, bs)), dim=1)
        if getattr(self.config, 'use_obj_query_tokens', 0):   # implicit object tokens join the memory where the state tokens would go
          # memory: the detection BEV grid + the ego velocity/command token (last position of the planner memory here)
          objq_tok, self._objq = self.obj_query(bev_feature_grid, fused_features[:, -1:])
          fused_features = torch.cat((fused_features, objq_tok), dim=1)
        if self.config.use_wp_gru:
          if self.config.multi_wp_output:
            joined_wp_features = self.join(self.wp_query.repeat(bs, 1, 1), fused_features)
            num_wp = (self.config.pred_len // self.config.wp_dilation)
            pred_wp = self.wp_decoder(joined_wp_features[:, :num_wp], target_point)
            pred_wp_1 = self.wp_decoder_1(joined_wp_features[:, num_wp:2 * num_wp], target_point)
            selected_path = self.select_wps(joined_wp_features[:, 2 * num_wp])
          else:
            if self.config.tp_attention:  # self.join will return a tuple, but we don't need the attention values here
              joined_wp_features, _ = self.join(self.wp_query.repeat(bs, 1, 1), fused_features)
            else:
              joined_wp_features = self.join(self.wp_query.repeat(bs, 1, 1), fused_features)
            pred_wp = self.wp_decoder(joined_wp_features, target_point)
        if self.config.use_controller_input_prediction:
          if self.config.tp_attention:
            tp_token = self.tp_encoder(target_point)
            tp_token = tp_token + self.tp_pos_embed
            fused_features = torch.cat((fused_features, tp_token.unsqueeze(1)), axis=1)
            joined_checkpoint_features, attention = self.join(self.checkpoint_query.repeat(bs, 1, 1), fused_features)
            gru_attention = attention[:, :self.config.predict_checkpoint_len]
            # Average attention for the WP tokens
            gru_attention = torch.mean(gru_attention, dim=1)[0]
            vision_attention = torch.sum(gru_attention[:num_pixel_tokens])
            add = 0
            if self.extra_sensors:
              add = 1
              speed_attention = gru_attention[num_pixel_tokens:num_pixel_tokens + add]
            tp_attention = gru_attention[num_pixel_tokens + add:]
            attention_weights = [vision_attention.item(), speed_attention.item(), tp_attention.item()]
          else:
            if self.v2x_adapter_on:   # scheme A: residual read of the coop tokens; identity when no token is valid
              joined_checkpoint_features = self.v2x_join(self.checkpoint_query.repeat(bs, 1, 1), fused_features, coop_states, coop_mask)
            else:
              mem_kpm = None
              if self.training and float(getattr(self.config, 'tfm_mem_drop_p', 0.0)) > 0:   # training only: hide a BEV block
                mem_kpm = mem_drop_mask(bs, grid_hw, fused_features.shape[1], self.config.tfm_mem_drop_p,
                                        self.config.tfm_mem_drop_lo, self.config.tfm_mem_drop_hi, fused_features.device)
              joined_checkpoint_features = self.join(self.checkpoint_query.repeat(bs, 1, 1), fused_features,
                                                     memory_key_padding_mask=mem_kpm)

          gru_features = joined_checkpoint_features[:, :self.config.predict_checkpoint_len]
          target_speed_features = joined_checkpoint_features[:, self.config.predict_checkpoint_len]
          has_coop = (coop_mask.sum(1) > 0) if (self.dual_head and coop_mask is not None) else None
          if self.config.use_v2x and self.config.use_v2x_aux:
            self._aux_logit = self.hidden_hazard_head(target_speed_features).squeeze(1)
          if self.config.use_v2x and getattr(self.config, 'use_v2x_aux_reg', 0):
            self._aux_reg = self.hidden_reg_head(target_speed_features)

          if getattr(self.config, 'use_bridgedrive', 0):
            # train mode: dict(poses_cls_list, best_reg) from one noisy bridge sample; eval mode: (bs, 10, 2) sampled trajectory
            assert not self.config.input_path_to_target_speed_network, 'input_path_to_target_speed_network is not supported with the BridgeDrive head'
            pred_checkpoint = self.bridgedrive_head(gru_features, bev_map, gt_checkpoints=checkpoint_label)
          elif getattr(self.config, 'use_v2xstate_head', 0):
            assert not self.config.input_path_to_target_speed_network, 'input_path_to_target_speed_network is not supported with the V2XState head'
            from v2xstate_head import tfpp_occupancy_inputs   # pylint: disable=import-outside-toplevel
            # the detection and BEV-semantic heads run here (their outputs feed the occupancy channels) and are reused below
            pred_bounding_box_early = self.head(bev_feature_grid)
            pred_bev_semantic_early = self.bev_semantic_decoder(bev_feature_grid) * self.valid_bev_pixels
            hd = self.v2xstate_head
            objects, drivable = tfpp_occupancy_inputs(pred_bounding_box_early, pred_bev_semantic_early, self.valid_bev_pixels,
                                                      (hd.height, hd.width))
            self._v2xs = hd(bev_feature_grid, hd.occupancy(objects, drivable, target_point), target_point,
                            hd.state(ego_vel, command))
            pred_checkpoint = self._v2xs['checkpoints']
          else:
            pred_checkpoint = self.checkpoint_decoder(gru_features, target_point)
          if self.config.input_path_to_target_speed_network:
            ts_input = torch.cat(
                (target_speed_features, pred_checkpoint.reshape(bs, self.config.predict_checkpoint_len * 2)), axis=1)
          else:
            ts_input = target_speed_features
          pred_target_speed = self.target_speed_network(ts_input)
          if self.dual_head:
            # cooperation available -> cooperative head (free to be token-dependent); otherwise the sensor-only head
            if has_coop is not None:
              pred_target_speed = torch.where(has_coop[:, None], self.target_speed_network_coop(ts_input), pred_target_speed)
            if sensor_features is not None:   # training: the sensor head also sees the frames that did get tokens
              joined_sensor = self.join(self.checkpoint_query.repeat(bs, 1, 1), sensor_features)
              if self.config.tp_attention:
                joined_sensor = joined_sensor[0]
              ts_feat_sensor = joined_sensor[:, self.config.predict_checkpoint_len]
              if self.config.input_path_to_target_speed_network:
                ckpt_sensor = self.checkpoint_decoder(joined_sensor[:, :self.config.predict_checkpoint_len], target_point)
                ts_feat_sensor = torch.cat((ts_feat_sensor, ckpt_sensor.reshape(bs, self.config.predict_checkpoint_len * 2)), axis=1)
              self._ts_sensor = self.target_speed_network(ts_feat_sensor)

      else:
        joined_features = self.join(fused_features)
        gru_features = joined_features
        target_speed_features = joined_features[:, :self.config.gru_hidden_size]

        if self.config.use_wp_gru:
          pred_wp = self.wp_decoder(gru_features, target_point)
        if self.config.use_controller_input_prediction:
          pred_checkpoint = self.checkpoint_decoder(gru_features, target_point)
          if self.config.input_path_to_target_speed_network:
            ts_input = torch.cat(
                (target_speed_features, pred_checkpoint.reshape(bs, self.config.predict_checkpoint_len * 2)), axis=1)
            pred_target_speed = self.target_speed_network(ts_input)
          else:
            pred_target_speed = self.target_speed_network(target_speed_features)

    # Auxiliary tasks
    pred_semantic = None
    if self.config.use_semantic:
      pred_semantic = self.semantic_decoder(image_feature_grid)

    pred_depth = None
    if self.config.use_depth:
      pred_depth = self.depth_decoder(image_feature_grid)
      pred_depth = torch.sigmoid(pred_depth).squeeze(1)

    pred_bev_semantic = None
    if pred_bev_semantic_early is not None:   # V2XState head: already computed (same module, same input)
      pred_bev_semantic = pred_bev_semantic_early
    elif self.config.use_bev_semantic:
      pred_bev_semantic = self.bev_semantic_decoder(bev_feature_grid)
      # Mask invisible pixels. They will be ignored in the loss
      pred_bev_semantic = pred_bev_semantic * self.valid_bev_pixels

    pred_bounding_box = None
    if pred_bounding_box_early is not None:
      pred_bounding_box = pred_bounding_box_early
    elif self.config.detect_boxes:
      pred_bounding_box = self.head(bev_feature_grid)

    return pred_wp, pred_target_speed, pred_checkpoint, pred_semantic, pred_bev_semantic, pred_depth, \
      pred_bounding_box, attention_weights, pred_wp_1, selected_path

  def _forward_v2xs_planner(self, bev_feature_grid, image_feature_grid, target_point, ego_vel, command, coop_states,
                            coop_mask, splat_off=False, fused_features=None, target_point_next=None):
    """HANDOVER 15041 planner path; returns the same 10-tuple as forward (pred_target_speed = logits)."""
    from v2xstate_head import tfpp_occupancy_inputs   # pylint: disable=import-outside-toplevel
    pl = self.v2xs_planner
    pred_bounding_box = self.head(bev_feature_grid)
    pred_bev_semantic = self.bev_semantic_decoder(bev_feature_grid) * self.valid_bev_pixels
    objects, drivable = tfpp_occupancy_inputs(pred_bounding_box, pred_bev_semantic, self.valid_bev_pixels,
                                              (pl.height, pl.width))
    tp = target_point[:, :2]
    state = pl.state(ego_vel, command)
    tokens = mask = None
    if pl.use_tokens and coop_states is not None:
      tokens, mask = coop_states, coop_mask
    extra = {}
    if pl.context_dim > 0:   # F1
      assert fused_features is not None, 'v2xs_context_kv needs fused_features'
      extra['context'] = fused_features
    if pl.extra_tp:   # F2 (next target point only)
      assert target_point_next is not None, 'v2xs_status_kv needs target_point_next'
      extra['target_point_next'] = target_point_next[:, :2]
    self._v2xs = pl(bev_feature_grid, pl.occupancy(objects, drivable, tp), state, tp, tokens, mask, splat_off=splat_off,
                    **extra)
    pred_semantic = self.semantic_decoder(image_feature_grid) if self.config.use_semantic else None
    pred_depth = torch.sigmoid(self.depth_decoder(image_feature_grid)).squeeze(1) if self.config.use_depth else None
    return None, self._v2xs['speed_logits'], self._v2xs['checkpoints'], pred_semantic, pred_bev_semantic, pred_depth, \
      pred_bounding_box, None, None, None

  def compute_loss(self, pred_wp, pred_target_speed, pred_checkpoint, pred_semantic, pred_bev_semantic, pred_depth,
                   pred_bounding_box, pred_wp_1, selected_path, waypoint_label, target_speed_label, checkpoint_label,
                   semantic_label, bev_semantic_label, depth_label, center_heatmap_label, wh_label, yaw_class_label,
                   yaw_res_label, offset_label, velocity_label, brake_target_label, pixel_weight_label,
                   avg_factor_label, sample_weight=None, aux_label=None, aux_mask=None, aux_reg_label=None, aux_reg_mask=None,
                   ts_sensor_mask=None, objq_state=None, objq_mask=None):
    loss = {}
    if self.config.use_wp_gru:
      if self.config.multi_wp_output:
        loss_wp = torch.mean(torch.abs(pred_wp - waypoint_label), dim=(1, 2))
        loss_wp_1 = torch.mean(torch.abs(pred_wp_1 - waypoint_label), dim=(1, 2))
        stacked_wp_losses = torch.stack((loss_wp, loss_wp_1), dim=1)
        loss_wp_total, selection_labels = torch.min(stacked_wp_losses, dim=1, keepdim=True)
        loss_wp_total = torch.mean(loss_wp_total)
        loss.update({'loss_wp': loss_wp_total})
        selection_labels = selection_labels.detach().float()
        loss_selection = self.selection_loss(selected_path, selection_labels)
        loss.update({'loss_selection': loss_selection})
      else:
        loss_wp = torch.mean(torch.abs(pred_wp - waypoint_label))
        loss.update({'loss_wp': loss_wp})

    if self.config.use_controller_input_prediction:
      if sample_weight is not None and not self.config.use_focal_loss:
        # per-sample weighted versions (scheme C occlusion weighting); identical to the unweighted loss when weight == 1
        per_ts = F.cross_entropy(pred_target_speed, target_speed_label, weight=self.loss_speed.weight,
                                 label_smoothing=self.loss_speed.label_smoothing, reduction='none')
        loss_target_speed = torch.mean(per_ts * sample_weight)
        loss_wp = torch.mean(torch.mean(torch.abs(pred_checkpoint - checkpoint_label), dim=(1, 2)) * sample_weight)
      elif isinstance(pred_checkpoint, dict):   # BridgeDrive head in train mode
        loss_target_speed = self.loss_speed(pred_target_speed, target_speed_label)
        loss_cls, loss_reg = self.bridgedrive_head.compute_loss(pred_checkpoint, checkpoint_label)
        loss.update({'loss_ddbm_cls': loss_cls, 'loss_ddbm_reg': loss_reg})
        loss_wp = torch.mean(torch.abs(pred_checkpoint['best_reg'] - checkpoint_label)).detach()   # monitoring only (weight 0)
      else:
        loss_target_speed = self.loss_speed(pred_target_speed, target_speed_label)
        loss_wp = torch.mean(torch.abs(pred_checkpoint - checkpoint_label))
      loss.update({'loss_target_speed': loss_target_speed})
      loss.update({'loss_checkpoint': loss_wp})
      if getattr(self, '_v2xs', None) is not None and 'loss_mask' in self._v2xs:   # V2XState head, train mode only
        loss.update({'loss_v2xs_mask': self._v2xs['loss_mask'], 'loss_v2xs_gate': self._v2xs['loss_gate']})
    if aux_label is not None and getattr(self, '_aux_logit', None) is not None:
      bce = F.binary_cross_entropy_with_logits(self._aux_logit, aux_label, reduction='none')
      m = aux_mask if aux_mask is not None else torch.ones_like(aux_label)
      loss.update({'loss_hidden_hazard': torch.sum(bce * m) / torch.clamp(m.sum(), min=1.0)})
    if ts_sensor_mask is not None and getattr(self, '_ts_sensor', None) is not None:
      per = F.cross_entropy(self._ts_sensor, target_speed_label, weight=self.loss_speed.weight,
                            label_smoothing=self.loss_speed.label_smoothing, reduction='none')
      loss.update({'loss_target_speed_sensor': torch.sum(per * ts_sensor_mask) / torch.clamp(ts_sensor_mask.sum(), min=1.0)})
    if objq_state is not None and getattr(self, '_objq', None) is not None:
      from obj_query_tokens import hungarian_loss   # pylint: disable=import-outside-toplevel
      loss['loss_obj_query'], self._objq_stats = hungarian_loss(self._objq, objq_state, objq_mask)
    if aux_reg_label is not None and getattr(self, '_aux_reg', None) is not None:
      l1 = torch.abs(self._aux_reg - aux_reg_label).mean(dim=1)
      m = aux_reg_mask if aux_reg_mask is not None else torch.ones_like(l1)
      loss.update({'loss_hidden_reg': torch.sum(l1 * m) / torch.clamp(m.sum(), min=1.0)})

    if self.config.use_semantic:
      loss_semantic = self.loss_semantic(pred_semantic, semantic_label)
      loss.update({'loss_semantic': loss_semantic})

    if self.config.use_bev_semantic:
      visible_bev_semantic_label = self.valid_bev_pixels.squeeze(1).int() * bev_semantic_label
      # Set 0 class to ignore index -1
      visible_bev_semantic_label = (self.valid_bev_pixels.squeeze(1).int() - 1) + visible_bev_semantic_label
      loss_bev_semantic = self.loss_bev_semantic(pred_bev_semantic, visible_bev_semantic_label)
      loss.update({'loss_bev_semantic': loss_bev_semantic})

    if self.config.use_depth:
      loss_depth = F.l1_loss(pred_depth, depth_label)
      loss.update({'loss_depth': loss_depth})

    if self.config.detect_boxes:
      loss_bbox = self.head.loss(pred_bounding_box[0], pred_bounding_box[1], pred_bounding_box[2], pred_bounding_box[3],
                                 pred_bounding_box[4], pred_bounding_box[5], pred_bounding_box[6], center_heatmap_label,
                                 wh_label, yaw_class_label, yaw_res_label, offset_label, velocity_label,
                                 brake_target_label, pixel_weight_label, avg_factor_label)

      loss.update(loss_bbox)

    return loss

  def convert_features_to_bb_metric(self, bb_predictions):
    bboxes = self.head.get_bboxes(bb_predictions[0], bb_predictions[1], bb_predictions[2], bb_predictions[3],
                                  bb_predictions[4], bb_predictions[5], bb_predictions[6])[0]

    # filter bbox based on the confidence of the prediction
    bboxes = bboxes[bboxes[:, -1] > self.config.bb_confidence_threshold]

    carla_bboxes = []
    for bbox in bboxes.detach().cpu().numpy():
      bbox = t_u.bb_image_to_vehicle_system(bbox, self.config.pixels_per_meter, self.config.min_x, self.config.min_y)
      carla_bboxes.append(bbox)

    return carla_bboxes

  def control_pid_direct(self,
                         pred_checkpoints,
                         pred_target_speed,
                         speed,
                         ego_vehicle_location=0,
                         ego_vehicle_rotation=0):
    if self.make_histogram:
      self.speed_histogram.append(pred_target_speed * 3.6)

    # Convert to numpy
    speed = speed[0].data.cpu().numpy()

    # Target speed of 0 means brake
    brake = pred_target_speed < 0.01 or (speed / pred_target_speed) > self.config.brake_ratio

    steer = self.lateral_pid_controller.step(pred_checkpoints, speed, ego_vehicle_location, ego_vehicle_rotation)
    throttle, control_brake = get_throttle(self.config, brake, pred_target_speed, speed)

    throttle = np.clip(throttle, 0.0, self.config.clip_throttle)

    steer = np.clip(steer, -1.0, 1.0)
    steer = round(float(steer), 3)

    return steer, throttle, control_brake

  def control_pid(self, waypoints, velocity, tuned_aim_distance=False):
    """
    Predicts vehicle control with a PID controller.
    Used for waypoint predictions
    """
    assert waypoints.size(0) == 1
    waypoints = waypoints[0].data.cpu().numpy()

    speed = velocity[0].data.cpu().numpy()

    # m / s required to drive between waypoint 0.5 and 1.0 second in the future
    one_second = int(self.config.carla_fps // (self.config.wp_dilation * self.config.data_save_freq))
    half_second = one_second // 2  # = 2
    desired_speed = np.linalg.norm(waypoints[half_second - 1] - waypoints[one_second - 1]) * 2.0

    if self.make_histogram:
      self.speed_histogram.append(desired_speed * 3.6)

    brake = ((desired_speed < self.config.brake_speed) or ((speed / desired_speed) > self.config.brake_ratio))

    delta = np.clip(desired_speed - speed, 0.0, self.config.clip_delta)
    throttle = self.speed_controller.step(delta)
    throttle = np.clip(throttle, 0.0, self.config.clip_throttle)
    throttle = throttle if not brake else 0.0

    if tuned_aim_distance:  # In LB2, we go faster, so we need to choose waypoints farther ahead
      # range [2.4, 10.5] same as in the disentangled rep.
      aim_distance = np.clip(0.975532 * speed + 1.915288, 24, 105) / 10
    else:
      # To replicate the slow TransFuser behaviour we have a different distance
      # inside and outside of intersections (detected by desired_speed)
      if desired_speed < self.config.aim_distance_threshold:
        aim_distance = self.config.aim_distance_slow
      else:
        aim_distance = self.config.aim_distance_fast

    # We follow the waypoint that is at least a certain distance away
    aim_index = waypoints.shape[0] - 1
    for index, predicted_waypoint in enumerate(waypoints):
      if np.linalg.norm(predicted_waypoint) >= aim_distance:
        aim_index = index
        break

    aim = waypoints[aim_index]
    angle = np.degrees(np.arctan2(aim[1], aim[0])) / 90.0
    if speed < 0.01:
      # When we don't move we don't want the angle error to accumulate in the integral
      angle = 0.0
    if brake:
      angle = 0.0

    steer = self.turn_controller.step(angle)

    steer = np.clip(steer, -1.0, 1.0)  # Valid steering values are in [-1,1]

    return steer, throttle, brake

  def create_optimizer_groups(self, weight_decay):
    """
        This long function is unfortunately doing something very simple and is
        being very defensive:
        We are separating out all parameters of the model into two buckets:
        those that will experience
        weight decay for regularization and those that won't
        (biases, and layernorm/embedding weights).
        We are then returning the optimizer groups.
        """

    # separate out all parameters to those that will and won't experience
    # regularizing weight decay
    decay = set()
    no_decay = set()
    whitelist_weight_modules = (torch.nn.Linear, torch.nn.Conv2d)
    blacklist_weight_modules = (torch.nn.LayerNorm, torch.nn.Embedding, torch.nn.BatchNorm2d)
    for mn, m in self.named_modules():
      for pn, _ in m.named_parameters():
        fpn = f'{mn}.{pn}' if mn else pn  # full param name

        if pn.endswith('bias'):
          # all biases will not be decayed
          no_decay.add(fpn)
        elif pn.endswith('weight') and isinstance(m, whitelist_weight_modules):
          # weights of whitelist modules will be weight decayed
          decay.add(fpn)
        elif pn.endswith('weight') and isinstance(m, blacklist_weight_modules):
          # weights of blacklist modules will NOT be weight decayed
          no_decay.add(fpn)
        elif pn.endswith('weight') and 'conv.' in pn:  # Add decay for convolutional layers.
          decay.add(fpn)
        elif pn.endswith('weight') and '.bn' in pn:  # No decay for batch norms.
          no_decay.add(fpn)
        elif pn.endswith('weight') and '.ln' in pn:  # No decay for layer norms.
          no_decay.add(fpn)
        elif pn.endswith('weight') and 'downsample.0.weight' in pn:  # Conv2D layer with stride 2
          decay.add(fpn)
        elif pn.endswith('weight') and 'downsample.1.weight' in pn:  # BN layer
          no_decay.add(fpn)
        elif pn.endswith('weight') and '.attn' in pn:  # Attention linear layers
          decay.add(fpn)
        elif pn.endswith('weight') and 'channel_to_' in pn:  # Convolutional layers for channel change
          decay.add(fpn)
        elif pn.endswith('weight') and '.mlp' in pn:  # MLP linear layers
          decay.add(fpn)
        elif pn.endswith('weight') and 'target_speed_network' in pn:  # MLP linear layers
          decay.add(fpn)
        elif pn.endswith('weight') and 'join.' in pn and not '.norm' in pn:  # MLP layers
          decay.add(fpn)
        elif pn.endswith('weight') and 'join.' in pn and '.norm' in pn:  # Norm layers
          no_decay.add(fpn)
        elif pn.endswith('_ih') or pn.endswith('_hh'):
          # all recurrent weights will not be decayed
          no_decay.add(fpn)
        elif pn.endswith('_emb') or '_token' in pn:
          no_decay.add(fpn)
        elif pn.endswith('_embed'):
          no_decay.add(fpn)
        elif 'bias_ih_l0' in pn or 'bias_hh_l0' in pn:
          no_decay.add(fpn)
        elif 'weight_ih_l0' in pn or 'weight_hh_l0' in pn:
          decay.add(fpn)
        elif '_query' in pn or 'weight_hh_l0' in pn:
          no_decay.add(fpn)
        elif 'valid_bev_pixels' in pn:
          no_decay.add(fpn)

    # validate that we considered every parameter
    param_dict = dict(self.named_parameters())
    inter_params = decay & no_decay
    union_params = decay | no_decay
    assert (len(inter_params) == 0), f'parameters {str(inter_params)} made it into both decay/no_decay sets!'
    assert (
        len(param_dict.keys() - union_params) == 0
    ), f'parameters {str(param_dict.keys() - union_params)} were not ' \
       f'separated into either decay/no_decay set!'

    # create the pytorch optimizer object
    optim_groups = [
        {
            'params': [param_dict[pn] for pn in sorted(list(decay))],
            'weight_decay': weight_decay,
        },
        {
            'params': [param_dict[pn] for pn in sorted(list(no_decay))],
            'weight_decay': 0.0,
        },
    ]
    return optim_groups

  def init_visualization(self):
    # Privileged map access for visualization
    if self.config.debug:
      pass
      # Only needed if you want to render the GT map by uncommenting some lines in visualize_model()
      # from birds_eye_view.chauffeurnet import ObsManager  # pylint: disable=locally-disabled, import-outside-toplevel
      # from srunner.scenariomanager.carla_data_provider import CarlaDataProvider  # pylint: disable=locally-disabled, import-outside-toplevel
      # obs_config = {
      #     'width_in_pixels': self.config.lidar_resolution_width * 4,
      #     'pixels_ev_to_bottom': self.config.lidar_resolution_height / 2.0 * 4,
      #     'pixels_per_meter': self.config.pixels_per_meter * 4,
      #     'history_idx': [-1],
      #     'scale_bbox': True,
      #     'scale_mask_col': 1.0,
      #     'map_folder': 'maps_high_res'
      # }
      # self._vehicle = CarlaDataProvider.get_hero_actor()
      # self.ss_bev_manager = ObsManager(obs_config, self.config)
      # self.ss_bev_manager.attach_ego_vehicle(self._vehicle, criteria_stop=None)

  @torch.no_grad()
  def visualize_model(  # pylint: disable=locally-disabled, unused-argument
      self,
      save_path,
      step,
      rgb,
      lidar_bev,
      target_point,
      pred_wp,
      target_point_next=None,
      pred_semantic=None,
      pred_bev_semantic=None,
      pred_depth=None,
      pred_checkpoint=None,
      pred_speed=None,
      pred_target_speed_scalar=None,
      pred_bb=None,
      gt_wp=None,
      gt_checkpoints=None,
      gt_bbs=None,
      gt_speed=None,
      gt_bev_semantic=None,
      wp_selected=None):
    # 0 Car, 1 Pedestrian, 2 Red light, 3 Stop sign, 4 emergency vehicle
    color_classes = [
        np.array([255, 165, 0]),
        np.array([0, 255, 0]),
        np.array([255, 0, 0]),
        np.array([250, 160, 160]),
        np.array([16, 133, 133])
    ]

    size_width = int((self.config.max_y - self.config.min_y) * self.config.pixels_per_meter)
    size_height = int((self.config.max_x - self.config.min_x) * self.config.pixels_per_meter)

    scale_factor = 4
    origin_x_ratio = self.config.max_x / (
        self.config.max_x -
        self.config.min_x) if self.config.crop_bev and self.config.crop_bev_height_only_from_behind else 1
    origin = ((size_width * scale_factor) // 2, (origin_x_ratio * size_height * scale_factor) // 2)
    loc_pixels_per_meter = self.config.pixels_per_meter * scale_factor

    ## add rgb image and lidar
    if self.config.use_ground_plane:
      images_lidar = np.concatenate(list(lidar_bev.detach().cpu().numpy()[0][:1]), axis=1)
    else:
      images_lidar = np.concatenate(list(lidar_bev.detach().cpu().numpy()[0][:1]), axis=1)

    images_lidar = 255 - (images_lidar * 255).astype(np.uint8)
    images_lidar = np.stack([images_lidar, images_lidar, images_lidar], axis=-1)

    images_lidar = cv2.resize(images_lidar,
                              dsize=(images_lidar.shape[1] * scale_factor, images_lidar.shape[0] * scale_factor),
                              interpolation=cv2.INTER_NEAREST)

    # Uncomment and comment next block to render ground truth map instead of bev prediction.
    # # Render road over image
    # road = self.ss_bev_manager.get_road()
    # # Alpha blending the road over the LiDAR
    # images_lidar = road[:, :, 3:4] * road[:, :, :3] + (1 - road[:, :, 3:4]) * images_lidar

    if pred_bev_semantic is not None:
      bev_semantic_indices = np.argmax(pred_bev_semantic[0].detach().cpu().numpy(), axis=0)
      converter = np.array(self.config.bev_classes_list)
      converter[1][0:3] = 40
      bev_semantic_image = converter[bev_semantic_indices, ...].astype('uint8')
      alpha = np.ones_like(bev_semantic_indices) * 0.33
      alpha = alpha.astype(np.float32)
      alpha[bev_semantic_indices == 0] = 0.0
      alpha[bev_semantic_indices == 1] = 0.1

      alpha = cv2.resize(alpha,
                         dsize=(alpha.shape[1] * scale_factor, alpha.shape[0] * scale_factor),
                         interpolation=cv2.INTER_NEAREST)
      alpha = np.expand_dims(alpha, 2)
      bev_semantic_image = cv2.resize(bev_semantic_image,
                                      dsize=(bev_semantic_image.shape[1] * scale_factor,
                                             bev_semantic_image.shape[0] * scale_factor),
                                      interpolation=cv2.INTER_NEAREST)

      images_lidar = bev_semantic_image * alpha + (1 - alpha) * images_lidar

    if gt_bev_semantic is not None:
      bev_semantic_indices = gt_bev_semantic[0].detach().cpu().numpy()
      converter = np.array(self.config.bev_classes_list)
      converter[1][0:3] = 40
      bev_semantic_image = converter[bev_semantic_indices, ...].astype('uint8')
      alpha = np.ones_like(bev_semantic_indices) * 0.33
      alpha = alpha.astype(np.float32)
      alpha[bev_semantic_indices == 0] = 0.0
      alpha[bev_semantic_indices == 1] = 0.1

      alpha = cv2.resize(alpha,
                         dsize=(alpha.shape[1] * scale_factor, alpha.shape[0] * scale_factor),
                         interpolation=cv2.INTER_NEAREST)
      alpha = np.expand_dims(alpha, 2)
      bev_semantic_image = cv2.resize(bev_semantic_image,
                                      dsize=(bev_semantic_image.shape[1] * scale_factor,
                                             bev_semantic_image.shape[0] * scale_factor),
                                      interpolation=cv2.INTER_NEAREST)
      images_lidar = bev_semantic_image * alpha + (1 - alpha) * images_lidar

      images_lidar = np.ascontiguousarray(images_lidar, dtype=np.uint8)

    # Draw wps
    # Red ground truth
    if gt_wp is not None:
      gt_wp_color = (255, 255, 0)
      for wp in gt_wp.detach().cpu().numpy()[0]:
        wp_x = wp[0] * loc_pixels_per_meter + origin[0]
        wp_y = wp[1] * loc_pixels_per_meter + origin[1]
        cv2.circle(images_lidar, (int(wp_x), int(wp_y)), radius=10, color=gt_wp_color, thickness=-1)

    # Orange ground truth checkpoint
    if gt_checkpoints is not None:
      for wp in gt_checkpoints.detach().cpu().numpy()[0]:
        wp_x = wp[0] * loc_pixels_per_meter + origin[0]  # this is where the minus comes from ^
        wp_y = wp[1] * loc_pixels_per_meter + origin[1]
        cv2.circle(images_lidar, (int(wp_x), int(wp_y)), radius=8, lineType=cv2.LINE_AA, color=(0, 0, 0), thickness=-1)

    # Green predicted checkpoint
    if pred_checkpoint is not None:
      for wp in pred_checkpoint.detach().cpu().numpy()[0]:
        wp_x = wp[0] * loc_pixels_per_meter + origin[0]
        wp_y = wp[1] * loc_pixels_per_meter + origin[1]
        cv2.circle(images_lidar, (int(wp_x), int(wp_y)),
                   radius=8,
                   lineType=cv2.LINE_AA,
                   color=(0, 128, 255),
                   thickness=-1)

    # Blue predicted wp
    if pred_wp is not None:
      pred_wps = pred_wp.detach().cpu().numpy()[0]
      num_wp = len(pred_wps)
      for idx, wp in enumerate(pred_wps):
        color_weight = 0.5 + 0.5 * float(idx) / num_wp
        wp_x = wp[0] * loc_pixels_per_meter + origin[0]
        wp_y = wp[1] * loc_pixels_per_meter + origin[1]
        cv2.circle(images_lidar, (int(wp_x), int(wp_y)),
                   radius=8,
                   lineType=cv2.LINE_AA,
                   color=(0, 0, int(color_weight * 255)),
                   thickness=-1)

    # Draw target points
    if self.config.use_tp:
      x_tp = target_point[0][0] * loc_pixels_per_meter + origin[0]
      y_tp = target_point[0][1] * loc_pixels_per_meter + origin[1]
      cv2.circle(images_lidar, (int(x_tp), int(y_tp)), radius=12, lineType=cv2.LINE_AA, color=(255, 0, 0), thickness=-1)

      # draw next tp too
      if self.config.two_tp_input and target_point_next is not None:
        x_tpn = target_point_next[0][0] * loc_pixels_per_meter + origin[0]
        y_tpn = target_point_next[0][1] * loc_pixels_per_meter + origin[1]
        cv2.circle(images_lidar, (int(x_tpn), int(y_tpn)),
                   radius=12,
                   lineType=cv2.LINE_AA,
                   color=(255, 0, 0),
                   thickness=-1)

    # draw ego
    sample_box = np.array([
        int(images_lidar.shape[0] / 2),
        int(origin_x_ratio * images_lidar.shape[1] / 2), self.config.ego_extent_x * loc_pixels_per_meter,
        self.config.ego_extent_y * loc_pixels_per_meter,
        np.deg2rad(90.0), 0.0
    ])
    images_lidar = t_u.draw_box(images_lidar, sample_box, color=(0, 200, 0), pixel_per_meter=16, thickness=4)

    if pred_bb is not None:
      for box in pred_bb:
        inv_brake = 1.0 - box[6]
        color_box = deepcopy(color_classes[int(box[7])])
        color_box[1] = color_box[1] * inv_brake
        box = t_u.bb_vehicle_to_image_system(box, loc_pixels_per_meter, self.config.min_x, self.config.min_y)
        images_lidar = t_u.draw_box(images_lidar, box, color=color_box, pixel_per_meter=loc_pixels_per_meter)

    if gt_bbs is not None:
      gt_bbs = gt_bbs.detach().cpu().numpy()[0]
      real_boxes = gt_bbs.sum(axis=-1) != 0.
      gt_bbs = gt_bbs[real_boxes]
      for box in gt_bbs:
        box[:4] = box[:4] * scale_factor
        images_lidar = t_u.draw_box(images_lidar, box, color=(0, 255, 255), pixel_per_meter=loc_pixels_per_meter)

    images_lidar = np.rot90(images_lidar, k=1)
    images_lidar = np.ascontiguousarray(images_lidar, dtype=np.uint8)
    rgb_image = rgb[0].permute(1, 2, 0).detach().cpu().numpy()

    if wp_selected is not None:
      colors_name = ['blue', 'yellow']
      colors_idx = [(0, 0, 255), (255, 255, 0)]
      cv2.putText(images_lidar, 'Selected: ', (700, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 1, cv2.LINE_AA)
      cv2.putText(images_lidar, f'{colors_name[wp_selected]}', (850, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                  colors_idx[wp_selected], 2, cv2.LINE_AA)

    if pred_speed is not None:
      pred_speed = pred_speed.detach().cpu().numpy()[0]
      t_u.draw_probability_boxes(images_lidar, pred_speed, self.config.target_speeds)

    if gt_speed is not None:
      gt_speed_float = gt_speed[0].detach().cpu().item()
      cv2.putText(images_lidar, f'Speed: {gt_speed_float:.2f}', (10, 690), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 1,
                  cv2.LINE_AA)

    if pred_target_speed_scalar is not None:
      cv2.putText(images_lidar, f'Pred TS: {pred_target_speed_scalar:.2f}', (10, 660), cv2.FONT_HERSHEY_SIMPLEX, 1,
                  (0, 0, 0), 1, cv2.LINE_AA)

    all_images = np.concatenate((rgb_image, images_lidar), axis=0)
    all_images = Image.fromarray(all_images.astype(np.uint8))

    store_path = str(str(save_path) + (f'/{step:04}.png'))
    Path(store_path).parent.mkdir(parents=True, exist_ok=True)
    all_images.save(store_path)


class GRUWaypointsPredictorInterFuser(nn.Module):
  """
  A version of the waypoint GRU used in InterFuser.
  It embeds the target point and inputs it as hidden dimension instead of input.
  The scene state is described by waypoints x input_dim features which are added as input instead of initializing the
  hidden state.
  """

  def __init__(self, input_dim, waypoints, hidden_size, target_point_size):
    super().__init__()
    self.gru = torch.nn.GRU(input_size=input_dim, hidden_size=hidden_size, batch_first=True)
    if target_point_size > 0:
      self.encoder = nn.Linear(target_point_size, hidden_size)
    self.target_point_size = target_point_size
    self.hidden_size = hidden_size
    self.decoder = nn.Linear(hidden_size, 2)
    self.waypoints = waypoints

  def forward(self, x, target_point):
    bs = x.shape[0]
    if self.target_point_size > 0:
      z = self.encoder(target_point).unsqueeze(0)
    else:
      z = torch.zeros((1, bs, self.hidden_size), device=x.device)
    output, _ = self.gru(x, z)
    output = output.reshape(bs * self.waypoints, -1)
    output = self.decoder(output).reshape(bs, self.waypoints, 2)
    output = torch.cumsum(output, 1)
    return output


class GRUWaypointsPredictorTransFuser(nn.Module):
  """
  The waypoint GRU used in TransFuser.
  It enters the target point as input.
  The hidden state is initialized with the scene features.
  The input is autoregressive and starts either at 0 or learned.
  """

  def __init__(self, config, pred_len, hidden_size, target_point_size):
    super().__init__()
    self.wp_decoder = nn.GRUCell(input_size=2 + target_point_size, hidden_size=hidden_size)
    self.output = nn.Linear(hidden_size, 2)
    self.config = config
    self.prediction_len = pred_len

  def forward(self, z, target_point):
    output_wp = []

    # initial input variable to GRU
    if self.config.learn_origin:
      x = z[:, self.config.gru_hidden_size:(self.config.gru_hidden_size + 2)]  # Origin of the waypoints
      z = z[:, :self.config.gru_hidden_size]
    else:
      x = torch.zeros(size=(z.shape[0], 2), dtype=z.dtype).to(z.device)

    target_point = target_point.clone()

    # autoregressive generation of output waypoints
    for _ in range(self.prediction_len):
      if self.config.use_tp:
        x_in = torch.cat([x, target_point], dim=1)
      else:
        x_in = x

      z = self.wp_decoder(x_in, z)
      dx = self.output(z)

      x = dx + x

      output_wp.append(x)

    pred_wp = torch.stack(output_wp, dim=1)

    return pred_wp


class PositionEmbeddingSine(nn.Module):
  """
  Taken from InterFuser
  This is a more standard version of the position embedding, very similar to the one
  used by the Attention is all you need paper, generalized to work on images.
  """

  def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
    super().__init__()
    self.num_pos_feats = num_pos_feats
    self.temperature = temperature
    self.normalize = normalize
    if scale is not None and normalize is False:
      raise ValueError('normalize should be True if scale is passed')
    if scale is None:
      scale = 2 * math.pi
    self.scale = scale

  def forward(self, tensor):
    x = tensor
    bs, _, h, w = x.shape
    not_mask = torch.ones((bs, h, w), device=x.device)
    y_embed = not_mask.cumsum(1, dtype=torch.float32)
    x_embed = not_mask.cumsum(2, dtype=torch.float32)
    if self.normalize:
      eps = 1e-6
      y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
      x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

    dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
    dim_t = self.temperature**(2 * (torch.div(dim_t, 2, rounding_mode='floor')) / self.num_pos_feats)

    pos_x = x_embed[:, :, :, None] / dim_t
    pos_y = y_embed[:, :, :, None] / dim_t
    pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
    pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
    pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
    return pos
