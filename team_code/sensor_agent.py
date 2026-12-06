"""
Agent file that runs the evaluations for all models supported by this repo.
Run it by giving it as the agent option to the
leaderboard/leaderboard/leaderboard_evaluator.py file
"""

import os
from copy import deepcopy

import cv2
import carla
from collections import deque

import torch
import torch.nn.functional as F
import numpy as np
import math

from leaderboard.autoagents import autonomous_agent
from model import LidarCenterNet
from config import GlobalConfig
from data import CARLA_Data
from nav_planner import RoutePlanner
from nav_planner import extrapolate_waypoint_route

from filterpy.kalman import MerweScaledSigmaPoints
from filterpy.kalman import UnscentedKalmanFilter as UKF
from scipy.optimize import fsolve

from scenario_logger import ScenarioLogger
import transfuser_utils as t_u
import v2x_features

import pathlib
import jsonpickle
import jsonpickle.ext.numpy as jsonpickle_numpy
import ujson  # Like json but faster
import gzip
import pickle
import time

jsonpickle_numpy.register_handlers()
jsonpickle.set_encoder_options('json', sort_keys=True, indent=4)
# Configure pytorch for maximum performance
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.allow_tf32 = True


# Leaderboard function that selects the class used as agent.
def get_entry_point():
  return 'SensorAgent'


def strtobool(v):
  return str(v).lower() in ('yes', 'y', 'true', 't', '1', 'True')


class SensorAgent(autonomous_agent.AutonomousAgent):
  """
    Main class that runs the agents with the run_step function
    """

  def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
    """Sets up the agent. route_index is for logging purposes"""
    torch.cuda.empty_cache()
    self.IS_BENCH2DRIVE = strtobool(os.environ.get('IS_BENCH2DRIVE', 'False'))
    print('IS_BENCH2DRIVE: ', self.IS_BENCH2DRIVE)
    self.track = autonomous_agent.Track.MAP if os.environ.get(
        'CHALLENGE_TRACK_CODENAME') == 'MAP' else autonomous_agent.Track.SENSORS
    if self.IS_BENCH2DRIVE:
      self.config_path = path_to_conf_file.split('+')[0]
    else:
      self.config_path = path_to_conf_file

    self.step = -1
    self.initialized = False
    self.device = torch.device('cuda:0')

    # Load the config saved during training
    with open(os.path.join(self.config_path, 'config.json'), 'rt', encoding='utf-8') as f:
      json_config = f.read()

    loaded_config = jsonpickle.decode(json_config)

    # Generate new config for the case that it has new variables.
    self.config = GlobalConfig()
    # Overwrite all properties that were set in the saved config.
    self.config.__dict__.update(loaded_config.__dict__)

    # For models supporting different output modalities we select which one to use here.
    # 0: Waypoints
    # 1: Path + Target Speed

    self.uncertainty_weight = int(os.environ.get('UNCERTAINTY_WEIGHT', 1))
    print('Uncertainty weighting?: ', self.uncertainty_weight)
    self.tuned_aim_distance = int(os.environ.get('TUNED_AIM_DISTANCE', 0))
    print('TUNED_AIM_DISTANCE for wp rep?: ', self.tuned_aim_distance)
    direct = os.environ.get('DIRECT', 1)
    self.config.inference_direct_controller = int(direct)
    print('Direct control prediction?: ', direct)
    self.stop_after_meter = int(os.environ.get('STOP_AFTER_METER', -1))
    print('STOP_AFTER_METER: ', self.stop_after_meter)

    # If set to true, will generate visualizations at SAVE_PATH
    self.config.debug = int(os.environ.get('DEBUG_CHALLENGE', 0)) == 1

    self.compile = int(os.environ.get('COMPILE', 0)) == 1

    self.config.brake_uncertainty_threshold = float(
        os.environ.get('UNCERTAINTY_THRESHOLD', self.config.brake_uncertainty_threshold))
    print('Brake uncertainty threshold: ', self.config.brake_uncertainty_threshold)

    # Classification networks are known to be overconfident which leads to them braking a bit too late in our case.
    # Reducing the driving speed slightly counteracts that.
    if int(os.environ.get('SLOWER', 0)):
      print(f'Reduce target speeds during evaluation by factor {self.config.slower_factor}.')
      self.inference_target_speeds = [self.config.slower_factor * speed for speed in self.config.target_speeds]
    else:
      print('No speed reduction during inference.')
      self.inference_target_speeds = self.config.target_speeds

    if self.config.tp_attention:
      self.tp_attention_buffer = []

    # Stop signs can be occluded with our camera setup. This buffer remembers them until cleared.
    # Very useful on the LAV benchmark
    self.stop_sign_controller = int(os.environ.get('STOP_CONTROL', 1))
    print('Use stop sign controller:', self.stop_sign_controller)
    if self.stop_sign_controller:
      # There can be max 1 stop sign affecting the ego
      self.stop_sign_buffer = deque(maxlen=1)
      self.clear_stop_sign = 0  # Counter if we recently cleared a stop sign

    # Load model files
    self.nets = []
    self.model_count = 0  # Counts how many models are in our ensemble
    for file in os.listdir(self.config_path):
      if file.endswith('.pth') and file.startswith('model'):
        self.model_count += 1
        print(os.path.join(self.config_path, file))
        net = LidarCenterNet(self.config)
        if self.config.sync_batch_norm:
          # Model was trained with Sync. Batch Norm.
          # Need to convert it otherwise parameters will load wrong.
          net = torch.nn.SyncBatchNorm.convert_sync_batchnorm(net)
        state_dict = torch.load(os.path.join(self.config_path, file), map_location=self.device)
        net.load_state_dict(state_dict, strict=True)
        net.cuda(device=self.device)
        net.eval()

        if self.config.compile or self.compile:
          net = torch.compile(net, mode=self.config.compile_mode)

        if getattr(self.config, 'use_bridgedrive', 0) and os.environ.get('BD_ZERO_LAST_Y', '') != '':
          # BridgeDrive reference quirk (y of the last checkpoint forced to 0 at every ODE step): 1 = as the released
          # code / config.json, 0 = off. Offline (2026-10-16) the quirk costs 0.149 vs 0.034 m ADE; closed loop decides.
          net.bridgedrive_head.zero_last_y = bool(int(os.environ['BD_ZERO_LAST_Y']))
          print(f"BridgeDrive: zero_last_y overridden by BD_ZERO_LAST_Y -> {net.bridgedrive_head.zero_last_y}", flush=True)
        if getattr(self.config, 'use_bridgedrive', 0):
          print(f"BridgeDrive head: anchors {tuple(net.bridgedrive_head.plan_anchor.shape)}, steps {net.bridgedrive_head.step_num}, "
                f"zero_last_y {net.bridgedrive_head.zero_last_y}, swap_xy {net.bridgedrive_head.diff_decoder[0].cross_bev_attention.swap_xy}", flush=True)
        if os.environ.get('LAT_MIN_LOOKAHEAD', '') != '':
          # fix B (user 2026-10-26): floor on the lateral controller's checkpoint index; same value for every model it is used with
          net.lateral_pid_controller.min_lookahead = int(os.environ['LAT_MIN_LOOKAHEAD'])
        print(f"Lateral controller: min lookahead index {net.lateral_pid_controller.min_lookahead} "
              f"({'LAT_MIN_LOOKAHEAD' if os.environ.get('LAT_MIN_LOOKAHEAD', '') != '' else 'config default'}; 0 = TF++ as released)", flush=True)
        self.nets.append(net)

    # Availability router (V2X_ROUTE_THRESH > 0): a second, V2X-free model that takes over on frames where too few of
    # the surrounding vehicles are sending state. Deployment form of "graceful degradation" -- no retraining involved.
    self.base_nets = []
    self.route_thresh = float(os.environ.get('V2X_ROUTE_THRESH', 0.0))
    self.route_window = int(os.environ.get('V2X_ROUTE_WINDOW', 20))
    self.v2x_avail = deque(maxlen=self.route_window)
    self.v2x_oracle_avail = deque(maxlen=self.route_window)
    self.route_to_base = False
    self.route_base_frames = 0
    base_ckpt = os.environ.get('V2X_BASE_CKPT', '')
    if self.route_thresh > 0.0 and base_ckpt:
      with open(os.path.join(base_ckpt, 'config.json'), 'rt', encoding='utf-8') as f:
        base_cfg = GlobalConfig()
        base_cfg.__dict__.update(jsonpickle.decode(f.read()).__dict__)
      for k in ('inference_direct_controller', 'brake_uncertainty_threshold', 'debug'):   # the env-driven overrides setup applies above
        setattr(base_cfg, k, getattr(self.config, k))
      assert not getattr(base_cfg, 'use_v2x', 0), 'V2X_BASE_CKPT must be a V2X-free model (use_v2x=0)'
      for file in sorted(os.listdir(base_ckpt)):
        if file.endswith('.pth') and file.startswith('model'):
          net = LidarCenterNet(base_cfg)
          if base_cfg.sync_batch_norm:
            net = torch.nn.SyncBatchNorm.convert_sync_batchnorm(net)
          net.load_state_dict(torch.load(os.path.join(base_ckpt, file), map_location=self.device), strict=True)
          net.cuda(device=self.device)
          net.eval()
          self.base_nets.append(net)
      assert len(self.base_nets) == 1, f'expected exactly one model_*.pth in {base_ckpt}, found {len(self.base_nets)}'
      if os.environ.get('V2X_ROUTE_DENOM', 'oracle') == 'detected':
        assert self.config.detect_boxes and self.stop_sign_controller, \
            'V2X_ROUTE_DENOM=detected needs the detection head to run every frame (detect_boxes=1 and STOP_CONTROL=1)'
      print(f"V2X availability router ON: base={base_ckpt} thresh={self.route_thresh} window={self.route_window} "
            f"denom={os.environ.get('V2X_ROUTE_DENOM', 'oracle')}")

    # Self-tokens (V2X_SELF=1): the ego's own vehicle detections, tracked over frames, fill the token set wherever no
    # message arrived (see v2x_features.SelfTokenTracker). V2X_SELF_SPEED: track (deployable, default) | gt (diagnostic:
    # speed of the nearest true vehicle within 2.5 m, privileged) | zero. The diagnostics below compare every self-token
    # with the simulator's ground truth -- logging only, never fed to the model.
    # V2X_SELF_MIN_HITS (default 5): detections a track needs before it emits a token (see SelfTokenTracker.min_hits).
    # V2X_SELF_DUMP=<dir>: write the per-step ego pose, ground truth and detections for tools/v2x_selftoken_replay.py.
    self.v2x_self = None
    if os.environ.get('V2X_RADIUS', '') != '':   # inference-only override of the message radius (training used config.v2x_radius)
      print(f"V2X: message radius overridden by V2X_RADIUS -> {float(os.environ['V2X_RADIUS'])} m (config {self.config.v2x_radius})", flush=True)
    if int(os.environ.get('V2X_SELF', 0)):
      assert getattr(self.config, 'use_v2x', 0), 'V2X_SELF needs a token model (use_v2x=1)'
      assert self.config.detect_boxes and self.stop_sign_controller, \
          'V2X_SELF needs the detection head every frame (detect_boxes=1 and STOP_CONTROL=1, the default)'
      self.v2x_self = v2x_features.SelfTokenTracker(dt=self.config.carla_frame_rate,
                                                     gate=float(os.environ.get('V2X_SELF_GATE', 2.5)),
                                                     max_miss=int(os.environ.get('V2X_SELF_MAX_MISS', 2)),
                                                     min_hits=int(os.environ.get('V2X_SELF_MIN_HITS', 5)))
      self.v2x_self_speed = os.environ.get('V2X_SELF_SPEED', 'track')
      self.v2x_self_dump = [] if os.environ.get('V2X_SELF_DUMP') else None
      assert self.v2x_self_speed in ('track', 'gt', 'zero'), self.v2x_self_speed
      self.v2x_self_diag = dict(frames=0, tokens=0, matched=0, pos_err=[], spd_err=[], yaw_err=[], yaw_flip=0, added=0,
                                suppressed=0, vis_gt=0, vis_covered=0, hid_gt=0, hid_covered=0, kept_self_frames=0)
      print(f"V2X self-tokens ON: speed={self.v2x_self_speed} gate={self.v2x_self.gate} max_miss={self.v2x_self.max_miss} "
            f"min_hits={self.v2x_self.min_hits} "
            f"dt={self.v2x_self.dt}", flush=True)
    self.v2x_ego_pose = None

    self.stuck_detector = 0
    self.force_move = 0

    self.bb_buffer = deque(maxlen=1)
    self.commands = deque(maxlen=2)
    self.commands.append(4)
    self.commands.append(4)
    self.target_point_prev = [1e5, 1e5, 1e5]
    # CL_MIN_HOLD_M=<m> (default 0 = off): keep a lane-change command (CHANGELANELEFT / RIGHT) for at least this many metres
    # of ego travel after it first appears, overriding LANEFOLLOW / STRAIGHT; a turn or the opposite lane change ends it.
    # Reason: the sparse plan marks a lane change with two points ~1-4 m apart, and the window ends at the next sparse
    # point; when a junction entry follows right after, the model sees the command for only ~6 m (0.65 s), while lane-change
    # windows in the training data last 5-6 s (median). Depends only on the route and the ego's odometry, not the model.
    self.cl_min_hold_m = float(os.environ.get('CL_MIN_HOLD_M', 0))
    self.cl_hold_cmd, self.cl_hold_travel, self.cl_hold_prev_pos = None, 0.0, None
    self.cl_hold_overriding = False
    # CL_TP_LOOKAHEAD_M=<m> (default 0 = off; needs CL_MIN_HOLD_M): while the hold above is overriding (the raw lane-change
    # window ended before CL_MIN_HOLD_M), a sparse target point farther than this is replaced by the point this many metres
    # ahead along the leaderboard's dense route (given to every agent by set_global_plan). Reason: on those routes the
    # lane-change points and a junction entry sit within ~4 m, so the near target point in the new lane lasts 0.65 s and
    # then jumps to ~55 m, a distance the models barely react to.
    self.cl_tp_lookahead_m = float(os.environ.get('CL_TP_LOOKAHEAD_M', 0))
    assert self.cl_tp_lookahead_m <= 0 or self.cl_min_hold_m > 0, 'CL_TP_LOOKAHEAD_M needs CL_MIN_HOLD_M'
    # LAT_CL_FLOOR=<idx> (default off; user 2026-10-26, after the global fix B lost on junction turns): the lateral
    # controller's checkpoint-index floor applies only within LAT_CL_FLOOR_M metres (default 20) of ego travel after a
    # lane-change command (CHANGELANELEFT / RIGHT) appears; elsewhere the floor is LAT_MIN_LOOKAHEAD / config (0 = released).
    # The command fed to the model is not changed. Depends only on the route and the ego's odometry, not the model.
    self.lat_cl_floor = int(os.environ.get('LAT_CL_FLOOR', 0))
    self.lat_cl_floor_m = float(os.environ.get('LAT_CL_FLOOR_M', 20))
    self.lat_cl_travel, self.lat_cl_prev_pos = None, None   # None = no lane-change window open
    self.lat_floor_default = [n.lateral_pid_controller.min_lookahead for n in self.nets]
    print(f"Lane-change-only lateral floor: {f'ON, index {self.lat_cl_floor} for {self.lat_cl_floor_m} m' if self.lat_cl_floor > 0 else 'off'}", flush=True)
    print(f"Lane-change command hold: {'ON, ' + str(self.cl_min_hold_m) + ' m' if self.cl_min_hold_m > 0 else 'off'}; "
          f"target-point lookahead: {'ON, ' + str(self.cl_tp_lookahead_m) + ' m' if self.cl_tp_lookahead_m > 0 else 'off'}",
          flush=True)

    # Filtering
    self.ego_model = EgoModel(dt=self.config.carla_frame_rate)
    self.points = MerweScaledSigmaPoints(n=4, alpha=0.00001, beta=2, kappa=0, subtract=residual_state_x)
    # Still uses the leaderboard 1.0 bicycle model for the unscented kalman filter
    self.ukf = UKF(dim_x=4,
                   dim_z=4,
                   fx=bicycle_model_forward,
                   hx=measurement_function_hx,
                   dt=self.config.carla_frame_rate,
                   points=self.points,
                   x_mean_fn=state_mean,
                   z_mean_fn=measurement_mean,
                   residual_x=residual_state_x,
                   residual_z=residual_measurement_h)

    # State noise, same as measurement because we
    # initialize with the first measurement later
    self.ukf.P = np.diag([0.5, 0.5, 0.000001, 0.000001])
    # Measurement noise
    self.ukf.R = np.diag([0.5, 0.5, 0.000000000000001, 0.000000000000001])
    self.ukf.Q = np.diag([0.0001, 0.0001, 0.001, 0.001])  # Model noise
    # Used to set the filter state equal the first measurement
    self.filter_initialized = False
    # Stores the last filtered positions of the ego vehicle. Need at least 2 for LiDAR 10 Hz realignment
    self.state_log = deque(maxlen=max((self.config.lidar_seq_len * self.config.data_save_freq), 2))

    #Temporal LiDAR
    self.lidar_buffer = deque(maxlen=self.config.lidar_seq_len * self.config.data_save_freq)

    self.lidar_last = None

    # Forced stopping
    if self.stop_after_meter > 0:
      self.meters_travelled = 0

    self.data = CARLA_Data(root=[], config=self.config, shared_dict=None)

    # Path to where visualizations and other debug output gets stored
    self.save_path = os.environ.get('SAVE_PATH', None)

    # Logger that generates logs used for infraction replay in the results_parser.
    if self.save_path is not None and route_index is not None:
      self.save_path = pathlib.Path(self.save_path) / route_index
      pathlib.Path(self.save_path).mkdir(parents=True, exist_ok=True)

      self.lon_logger = ScenarioLogger(
          save_path=self.save_path,
          route_index=route_index,
          logging_freq=self.config.logging_freq,
          log_only=True,
          route_only=False,  # with vehicles
          roi=self.config.logger_region_of_interest,
      )
    else:
      self.save_path = None

    self.metric_info = {}

  def _init(self):
    # The CARLA leaderboard does not expose the lat lon reference value of the GPS which make it impossible to use the
    # GPS because the scale is not known. In the past this was not an issue since the reference was constant 0.0
    # But town 13 has a different value in CARLA 0.9.15. The following code, adapted from Bench2DriveZoo estimates the
    # lat, lon reference values by abusing the fact that the leaderboard exposes the route plan also in CARLA
    # coordinates. The GPS plan is compared to the CARLA coordinate plan to estimate the reference point / scale
    # of the GPS. It seems to work reasonably well, so we use this workaround for now.
    try:
      locx, locy = self._global_plan_world_coord[0][0].location.x, self._global_plan_world_coord[0][0].location.y
      lon, lat = self._global_plan[0][0]['lon'], self._global_plan[0][0]['lat']
      earth_radius_equa = 6378137.0  # Constant from CARLA leaderboard GPS simulation

      def equations(variables):
        x, y = variables
        eq1 = (lon * math.cos(x * math.pi / 180.0) - (locx * x * 180.0) / (math.pi * earth_radius_equa) -
               math.cos(x * math.pi / 180.0) * y)
        eq2 = (math.log(math.tan(
            (lat + 90.0) * math.pi / 360.0)) * earth_radius_equa * math.cos(x * math.pi / 180.0) + locy -
               math.cos(x * math.pi / 180.0) * earth_radius_equa * math.log(math.tan((90.0 + x) * math.pi / 360.0)))
        return [eq1, eq2]

      initial_guess = [0.0, 0.0]
      solution = fsolve(equations, initial_guess)
      self.lat_ref, self.lon_ref = solution[0], solution[1]
    except Exception as e:
      print(e, flush=True)
      self.lat_ref, self.lon_ref = 0.0, 0.0

    # During setup() not everything is available yet, so this _init is a second setup in run_step()
    if self.save_path is not None:
      # Privileged map access for logging and visualizations. Turned off during normal evaluation.
      from srunner.scenariomanager.carla_data_provider import CarlaDataProvider  # pylint: disable=locally-disabled, import-outside-toplevel
      from nav_planner import interpolate_trajectory  # pylint: disable=locally-disabled, import-outside-toplevel
      self.world_map = CarlaDataProvider.get_map()
      trajectory = [item[0].location for item in self._global_plan_world_coord]
      self.dense_route, _ = interpolate_trajectory(self.world_map, trajectory)  # privileged

      self._waypoint_planner = RoutePlanner(self.config.log_route_planner_min_distance,
                                            self.config.route_planner_max_distance, self.lat_ref, self.lon_ref)
      self._waypoint_planner.set_route(self.dense_route, True)

      vehicle = CarlaDataProvider.get_hero_actor()
      self.lon_logger.ego_vehicle = vehicle
      self.lon_logger.world = vehicle.get_world()

      self.nets[0].init_visualization()

    self._route_planner = RoutePlanner(self.config.route_planner_min_distance, self.config.route_planner_max_distance,
                                       self.lat_ref, self.lon_ref)
    self._route_planner.set_route(self._global_plan, True)
    if self.cl_tp_lookahead_m > 0:
      self.cl_dense = np.array([self._route_planner.convert_gps_to_carla(np.array([p['lat'], p['lon'], p['z']]))[:2]
                                for p, _ in self._plan_gps_HACK])
      self.cl_dense_idx = 0
    self.initialized = True

  def v2x_states(self, lidar=None):
    """States of the connected vehicles in the ego frame, using the same relative transform as the recorded training boxes.
    Inference-time message model, all via environment variables (defaults = training condition):
      V2X_RATE            penetration (hash-gated per actor id; default config.v2x_rate)
      V2X_TOKENS          all | hidden | visible   (hidden = <= V2X_HIDDEN_PTS ego-lidar hits in the vehicle's box, default 5)
      V2X_HIDDEN_LIDAR    full (default since 2026-10-13: 360-degree cloud, as the training num_points) | half (historical:
                          current half sweep only -- the hid / vis / rndhid / rndvis runs before fork commit of 10/13 used it)
      V2X_POS_NOISE       Gaussian position noise on the reported state (m);  V2X_VEL_NOISE (m/s)
      V2X_DROP            per-message loss probability per frame
      V2X_LATENCY_FRAMES  use each vehicle's state from N frames ago (20 Hz -> 4 frames = 200 ms); not yet received -> no token
      V2X_RANDOMIZE       none | all | hidden | visible: that subset keeps its token but is rotated about the ego by a
                          per-actor constant angle (present and plausible, but not where the vehicle is)
      V2X_SEED            seed of the noise / drop generator and of the randomisation angles (default 0)
      V2X_BUCKET_SALT     1: the penetration hash also takes V2X_SEED, so each eval seed silences a different set of vehicles
                          (default 0 = historical hash; existing results were produced with 0)
      V2X_ROUTE_DENOM     oracle (default): availability = sending / vehicles present within radius (needs ground truth)
                          detected: availability = sending / (sending + ego-detected vehicles from the previous frame that
                          match no received message within V2X_MATCH_DIST m, default 2.5) -- deployable, biased upward"""
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider  # pylint: disable=import-outside-toplevel
    ego = CarlaDataProvider.get_hero_actor()
    ego_tf = ego.get_transform()
    ego_matrix = np.array(ego_tf.get_matrix())
    ego_yaw = np.deg2rad(ego_tf.rotation.yaw)
    env = os.environ
    latency = int(env.get('V2X_LATENCY_FRAMES', 0))
    if not hasattr(self, 'v2x_hist'):
      self.v2x_hist = {}
      self.v2x_rng = np.random.default_rng(int(env.get('V2X_SEED', 0)))
    live = {}
    for actor in CarlaDataProvider.get_all_actors().filter('vehicle.*'):
      if actor.id == ego.id:
        continue
      tf = actor.get_transform()
      vel = actor.get_velocity()
      ext = actor.bounding_box.extent
      live[actor.id] = (actor.id, np.array(tf.get_matrix()), np.deg2rad(tf.rotation.yaw),
                        math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2), 2.0 * ext.x, (ext.x, ext.y, ext.z))
    vehicles = []
    if latency > 0:   # each vehicle's message arrives `latency` frames late; the ego pose used for the transform is current
      for aid, rec in live.items():
        self.v2x_hist.setdefault(aid, deque(maxlen=latency + 1)).append(rec)
      for aid in list(self.v2x_hist):
        if aid not in live:
          del self.v2x_hist[aid]
      for aid, hist in self.v2x_hist.items():
        rec = v2x_features.select_delayed(hist, latency)
        if rec is not None:
          vehicles.append(rec)
    else:
      vehicles = list(live.values())
    rate = float(env.get('V2X_RATE', self.config.v2x_rate))
    self.v2x_ego_pose = (ego_matrix, ego_yaw)        # the frame the detections of THIS step will be expressed in
    extra = None
    if self.v2x_self is not None:
      extra = self.v2x_self_tokens(ego_matrix, ego_yaw, live, lidar)
      if self.v2x_self_dump is not None:   # V2X_SELF_DUMP: raw per-frame record for offline tracker replay (tools/v2x_selftoken_replay.py)
        self.v2x_self_dump.append(dict(step=self.step, ego_matrix=ego_matrix, ego_yaw=ego_yaw, dets=None,
                                       gt=[(r[0], r[1], r[2], r[3], r[4], r[5]) for r in live.values()]))
    stats = {}
    states, mask = v2x_features.coop_states_from_world(
        ego_matrix, ego_yaw, vehicles, k=self.config.v2x_k, rate=rate, radius=float(env.get('V2X_RADIUS', self.config.v2x_radius)),
        relative_transform=t_u.get_relative_transform, lidar=lidar,
        hidden_pts=int(env.get('V2X_HIDDEN_PTS', getattr(self.config, 'v2x_hidden_pts', 5))), tokens=env.get('V2X_TOKENS', 'all'),
        pos_noise=float(env.get('V2X_POS_NOISE', 0.0)), vel_noise=float(env.get('V2X_VEL_NOISE', 0.0)),
        drop=float(env.get('V2X_DROP', 0.0)), rng=self.v2x_rng,
        randomize=env.get('V2X_RANDOMIZE', 'none'), salt=int(env.get('V2X_SEED', 0)),
        bucket_salt=int(env.get('V2X_SEED', 0)) if int(env.get('V2X_BUCKET_SALT', 0)) else 0, stats=stats,
        extra_tokens=extra, extra_match_dist=float(env.get('V2X_MATCH_DIST', 2.5)))
    self.v2x_stats = stats
    if self.v2x_self is not None:
      self.v2x_self_diag['added'] += stats['self_added']
      self.v2x_self_diag['suppressed'] += stats['self_suppressed']
      self.v2x_self_diag['kept_self_frames'] += int(stats['self_added'] > 0)
    denom = env.get('V2X_ROUTE_DENOM', 'oracle')
    if denom == 'detected':
      # deployable proxy: ego-perceived cars (class 0) from the previous frame that match no received message
      det_xy = [(bb[0], bb[1]) for bb in (self.bb_buffer[-1] if len(self.bb_buffer) else []) if int(bb[7]) in (0, 4)]   # car, emergency vehicle
      unmatched = v2x_features.unmatched_detections(stats['sender_xy'], det_xy, float(env.get('V2X_MATCH_DIST', 2.5)))
      stats['unmatched_det'] = unmatched
      if stats['sending'] + unmatched > 0:
        self.v2x_avail.append(stats['sending'] / (stats['sending'] + unmatched))
    elif stats.get('in_radius', 0) > 0:    # oracle: senders / vehicles present; a frame where nobody sends records 0, not nothing
      self.v2x_avail.append(stats['sending'] / stats['in_radius'])
    if stats.get('in_radius', 0) > 0:      # always log the oracle ratio too, so proxy and oracle can be compared per frame
      self.v2x_oracle_avail.append(stats['sending'] / stats['in_radius'])
    if self.step % 200 == 0:
      print(f"v2x step {self.step}: rate={rate} tokens={env.get('V2X_TOKENS', 'all')} randomize={env.get('V2X_RANDOMIZE', 'none')} "
            f"latency={latency} noise={env.get('V2X_POS_NOISE', 0)}/{env.get('V2X_VEL_NOISE', 0)} drop={env.get('V2X_DROP', 0)} | "
            f"vehicles {stats.get('total')} in-radius {stats.get('in_radius')} sending {stats.get('sending')} hidden {stats.get('hidden')} "
            f"kept {stats.get('kept')} randomized {stats.get('randomized')}"
            + (f" | router[{env.get('V2X_ROUTE_DENOM', 'oracle')}]: avail {sum(self.v2x_avail)/max(len(self.v2x_avail),1):.2f} "
               f"(oracle {sum(self.v2x_oracle_avail)/max(len(self.v2x_oracle_avail),1):.2f}, unmatched-det {stats.get('unmatched_det', '-')}) thresh {self.route_thresh} "
               f"-> {'BASE' if self.route_to_base else 'plug-in'} (base frames {self.route_base_frames}/{self.step + 1})"
               if self.base_nets else "")
            + (f" | self: in {stats.get('self_in')} added {stats.get('self_added')} suppressed {stats.get('self_suppressed')}; "
               + self.v2x_self_summary() if self.v2x_self is not None else ""), flush=True)
    return states.to(self.device), mask.to(self.device)

  def v2x_self_tokens(self, ego_matrix, ego_yaw, live, lidar):
    """Self-tokens for this step from the tracker (detections up to the previous step), plus ground-truth diagnostics."""
    toks = self.v2x_self.tokens(ego_matrix, ego_yaw, self.step)
    d = self.v2x_self_diag
    d['frames'] += 1
    # ground truth of this step, ego frame (privileged; diagnostics and the V2X_SELF_SPEED=gt mode only)
    gt = []
    for rec in live.values():
      rel = t_u.get_relative_transform(ego_matrix, rec[1])
      gt.append((float(rel[0]), float(rel[1]), v2x_features.wrap_angle(rec[2] - ego_yaw), float(rec[3]), rel, rec[5]))
    out = []
    for (x, y, ryaw, spd, length, _) in toks:
      j, dmin = -1, 1e9
      for i, g in enumerate(gt):
        dd = math.hypot(g[0] - x, g[1] - y)
        if dd < dmin:
          j, dmin = i, dd
      d['tokens'] += 1
      if j >= 0 and dmin <= 2.5:
        g = gt[j]
        d['matched'] += 1
        d['pos_err'].append(dmin); d['spd_err'].append(spd - g[3])
        ye = abs(v2x_features.wrap_angle(ryaw - g[2])); d['yaw_err'].append(ye); d['yaw_flip'] += int(ye > math.pi / 2)
        if self.v2x_self_speed == 'gt':
          spd = g[3]
      if self.v2x_self_speed == 'zero':
        spd = 0.0
      out.append((x, y, ryaw, spd, length))
    # coverage: true vehicles inside the detection range, split by ego-lidar visibility (> V2X_HIDDEN_PTS hits = visible)
    hidden_pts = int(os.environ.get('V2X_HIDDEN_PTS', getattr(self.config, 'v2x_hidden_pts', 5)))
    for g in gt:
      if not (self.config.min_x < g[0] < self.config.max_x and self.config.min_y < g[1] < self.config.max_y):
        continue
      covered = any(math.hypot(t[0] - g[0], t[1] - g[1]) <= 2.5 for t in toks)
      npts = v2x_features.points_in_box(np.asarray(g[4][:3], dtype=np.float64), g[2], g[5], lidar)
      key = 'hid' if 0 <= npts <= hidden_pts else 'vis'
      d[key + '_gt'] += 1; d[key + '_covered'] += int(covered)
    return out

  def v2x_self_summary(self):
    d = self.v2x_self_diag
    med = lambda v, q=50: float(np.percentile(v, q)) if len(v) else float('nan')
    return (f"frames {d['frames']} tokens {d['tokens']} matched {d['matched'] / max(d['tokens'], 1):.3f} "
            f"pos_err med {med(d['pos_err']):.2f} p90 {med(d['pos_err'], 90):.2f} m; "
            f"spd_err med {med(d['spd_err']):+.2f} |p90| {med(np.abs(d['spd_err']), 90):.2f} m/s; "
            f"yaw_err med {np.degrees(med(d['yaw_err'])):.1f} deg flip {d['yaw_flip']}; "
            f"recall vis {d['vis_covered'] / max(d['vis_gt'], 1):.3f} hid {d['hid_covered'] / max(d['hid_gt'], 1):.3f}; "
            f"added {d['added']} suppressed {d['suppressed']} frames-with-self {d['kept_self_frames']}; "
            f"tracker heading flips {self.v2x_self.n_flipped}")

  def sensors(self):
    sensors = [{
        'type': 'sensor.camera.rgb',
        'x': self.config.camera_pos[0],
        'y': self.config.camera_pos[1],
        'z': self.config.camera_pos[2],
        'roll': self.config.camera_rot_0[0],
        'pitch': self.config.camera_rot_0[1],
        'yaw': self.config.camera_rot_0[2],
        'width': self.config.camera_width,
        'height': self.config.camera_height,
        'fov': self.config.camera_fov,
        'id': 'rgb_front'
    }, {
        'type': 'sensor.other.imu',
        'x': 0.0,
        'y': 0.0,
        'z': 0.0,
        'roll': 0.0,
        'pitch': 0.0,
        'yaw': 0.0,
        'sensor_tick': self.config.carla_frame_rate,
        'id': 'imu'
    }, {
        'type': 'sensor.other.gnss',
        'x': 0.0,
        'y': 0.0,
        'z': 0.0,
        'roll': 0.0,
        'pitch': 0.0,
        'yaw': 0.0,
        'sensor_tick': 0.01,
        'id': 'gps'
    }, {
        'type': 'sensor.speedometer',
        'reading_frequency': self.config.carla_fps,
        'id': 'speed'
    }]
    # Don't set up LiDAR for camera only approaches
    if self.config.backbone not in ('aim'):
      sensors.append({
          'type': 'sensor.lidar.ray_cast',
          'x': self.config.lidar_pos[0],
          'y': self.config.lidar_pos[1],
          'z': self.config.lidar_pos[2],
          'roll': self.config.lidar_rot[0],
          'pitch': self.config.lidar_rot[1],
          'yaw': self.config.lidar_rot[2],
          'id': 'lidar'
      })

    return sensors

  @torch.inference_mode()  # Turns off gradient computation
  def tick(self, input_data):
    """Pre-processes sensor data and runs the Unscented Kalman Filter"""
    rgb = []
    for camera_pos in ['front']:
      rgb_cam = 'rgb_' + camera_pos
      camera = input_data[rgb_cam][1][:, :, :3]

      # Also add jpg artifacts at test time, because the training data was saved as jpg.
      _, compressed_image_i = cv2.imencode('.jpg', camera)
      camera = cv2.imdecode(compressed_image_i, cv2.IMREAD_UNCHANGED)

      rgb_pos = cv2.cvtColor(camera, cv2.COLOR_BGR2RGB)
      rgb_pos = t_u.crop_array(self.config, rgb_pos)

      # Switch to pytorch channel first order
      rgb_pos = np.transpose(rgb_pos, (2, 0, 1))
      rgb.append(rgb_pos)
    rgb = np.concatenate(rgb, axis=1)
    rgb = torch.from_numpy(rgb).to(self.device, dtype=torch.float32).unsqueeze(0)

    gps_pos = self._route_planner.convert_gps_to_carla(input_data['gps'][1])
    speed = input_data['speed'][1]['speed']
    compass = t_u.preprocess_compass(input_data['imu'][1][-1])

    result = {
        'rgb': rgb,
        'compass': compass,
    }

    if self.config.backbone not in ('aim'):
      result['lidar'] = t_u.lidar_to_ego_coordinate(self.config, input_data['lidar'])

    if not self.filter_initialized:
      # apply ukf only to x and y coordinates, append z coordinate afterwards
      self.ukf.x = np.array([gps_pos[0], gps_pos[1], t_u.normalize_angle(compass), speed])
      self.filter_initialized = True

    self.ukf.predict(steer=self.control.steer, throttle=self.control.throttle, brake=self.control.brake)
    self.ukf.update(np.array([gps_pos[0], gps_pos[1], t_u.normalize_angle(compass), speed]))
    filtered_state = self.ukf.x
    self.state_log.append(filtered_state)
    result['gps'] = filtered_state[0:2]

    waypoint_route = self._route_planner.run_step(np.append(filtered_state[0:2], gps_pos[2]))

    if len(waypoint_route) > 2:
      target_point, far_command = waypoint_route[1]
      target_point_next, _ = waypoint_route[2]
    elif len(waypoint_route) > 1:
      target_point, far_command = waypoint_route[1]
      target_point_next = target_point
    else:
      target_point, far_command = waypoint_route[0]
      target_point_next = target_point

    if (target_point != self.target_point_prev).all():
      self.target_point_prev = target_point
      self.commands.append(far_command.value)

    command = self.commands[-2]
    if self.cl_min_hold_m > 0:
      command = self.hold_lane_change_command(command, result['gps'])
    if self.cl_tp_lookahead_m > 0 and self.cl_hold_overriding and \
        np.linalg.norm(np.asarray(target_point[:2]) - result['gps']) > self.cl_tp_lookahead_m:
      target_point = self.dense_route_lookahead(result['gps'])
    if self.lat_cl_floor > 0:
      self.lane_change_floor(self.commands[-2], result['gps'])
    one_hot_command = t_u.command_to_one_hot(command)
    result['command'] = torch.from_numpy(one_hot_command[np.newaxis]).to(self.device, dtype=torch.float32)

    ego_target_point = t_u.inverse_conversion_2d(target_point[:2], result['gps'], result['compass'])  # original

    ego_target_point = torch.from_numpy(ego_target_point[np.newaxis]).to(self.device, dtype=torch.float32)

    result['target_point'] = ego_target_point

    if (self.config.two_tp_input or getattr(self.config, 'v2xs_status_kv', 0)):
      ego_target_point_next = t_u.inverse_conversion_2d(target_point_next[:2], result['gps'], result['compass'])
      ego_target_point_next = torch.from_numpy(ego_target_point_next[np.newaxis]).to(self.device, dtype=torch.float32)
      result['target_point_next'] = ego_target_point_next

    result['speed'] = torch.FloatTensor([speed]).to(self.device, dtype=torch.float32)

    if self.save_path is not None:
      pass
      waypoint_route = self._waypoint_planner.run_step(np.append(result['gps'], gps_pos[2]))
      waypoint_route = extrapolate_waypoint_route(waypoint_route, self.config.route_points)
      route = np.array([[node[0][0], node[0][1]] for node in waypoint_route])[:self.config.route_points]
      self.lon_logger.log_step(route)

    return result

  def lane_change_floor(self, raw_command, gps):
    """LAT_CL_FLOOR (see setup). raw_command: the agent's command before any hold; gps: filtered ego position."""
    pos = np.asarray(gps[:2], dtype=np.float64)
    if self.lat_cl_travel is not None and self.lat_cl_prev_pos is not None:
      self.lat_cl_travel += float(np.linalg.norm(pos - self.lat_cl_prev_pos))
      if self.lat_cl_travel >= self.lat_cl_floor_m and raw_command not in (5, 6):
        self.lat_cl_travel = None
    if raw_command in (5, 6) and self.lat_cl_travel is None and getattr(self, 'lat_cl_raw_prev', None) not in (5, 6):
      self.lat_cl_travel = 0.0   # window opens at the onset of a lane-change command
    self.lat_cl_raw_prev = raw_command
    self.lat_cl_prev_pos = pos
    active = self.lat_cl_travel is not None
    for net, base in zip(self.nets, self.lat_floor_default):
      net.lateral_pid_controller.min_lookahead = max(base, self.lat_cl_floor) if active else base
    if active != getattr(self, 'lat_cl_active_prev', False):
      print(f"LAT_CL_FLOOR {'on' if active else 'off'} step {self.step}", flush=True)
      self.lat_cl_active_prev = active

  def hold_lane_change_command(self, command, gps):
    """CL_MIN_HOLD_M (see setup). command: RoadOption value (5 / 6 = lane change left / right, 3 = STRAIGHT,
    4 = LANEFOLLOW); gps: filtered ego position (CARLA x, y)."""
    pos = np.asarray(gps[:2], dtype=np.float64)
    if self.cl_hold_prev_pos is not None:
      self.cl_hold_travel += float(np.linalg.norm(pos - self.cl_hold_prev_pos))
    self.cl_hold_prev_pos = pos
    self.cl_hold_overriding = False
    if command in (5, 6):
      if command != self.cl_hold_cmd:
        self.cl_hold_cmd, self.cl_hold_travel = command, 0.0
      return command
    if self.cl_hold_cmd is not None and command in (3, 4) and self.cl_hold_travel < self.cl_min_hold_m:
      self.cl_hold_overriding = True
      return self.cl_hold_cmd
    self.cl_hold_cmd = None
    return command

  def dense_route_lookahead(self, gps):
    """CL_TP_LOOKAHEAD_M (see setup): the dense-route point CL_TP_LOOKAHEAD_M metres along the route ahead of the ego's
    nearest dense point (searched forward from the last one, so progress is monotonic). Returns CARLA (x, y, 0)."""
    d, i0 = self.cl_dense, self.cl_dense_idx
    seg = d[i0:i0 + 100] if i0 > 0 else d   # first call: whole route (the hold can start anywhere)
    i = i0 + int(np.argmin(np.linalg.norm(seg - np.asarray(gps[:2]), axis=1)))
    self.cl_dense_idx = i
    acc = 0.0
    while i + 1 < len(d) and acc < self.cl_tp_lookahead_m:
      acc += float(np.linalg.norm(d[i + 1] - d[i]))
      i += 1
    return np.array([d[i][0], d[i][1], 0.0])

  def _v2xs_dump_step(self, net, tick_data, lidar_bev, velocity, coop_states, coop_mask, pred_checkpoint):
    """V2XS_DUMP=<dir>: per-step record of the V2XState head's inputs / gate for LOCAL's closed-loop consistency check
    (MIYABI 10/18 22:13, items 1-6). Every 100th step also stores the full model inputs for an offline recompute."""
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider  # pylint: disable=import-outside-toplevel
    if not hasattr(self, '_v2xs_records'):
      self._v2xs_records, self._v2xs_inputs = [], []
    v = net._v2xs
    ego = CarlaDataProvider.get_hero_actor()
    em = np.array(ego.get_transform().get_matrix())
    vehicles = []
    for a in CarlaDataProvider.get_all_actors().filter('vehicle.*'):
      if a.id == ego.id:
        continue
      r = em[:3, :3].T @ (np.array(a.get_transform().get_matrix())[:3, 3] - em[:3, 3])
      vehicles.append((float(r[0]), float(r[1])))
    f16 = lambda t: t.detach().float().cpu().numpy().astype(np.float16)
    self._v2xs_records.append(dict(step=self.step, gate=f16(v['gate'][0]), state=v['state'][0].detach().float().cpu().numpy(),
                                   occupancy=f16(v['occupancy'][0]), attention=f16(v['attention'][0]),
                                   target_point=tick_data['target_point'][0].detach().cpu().numpy(), speed=float(velocity.item()),
                                   command=tick_data['command'][0].detach().cpu().numpy(), vehicles=vehicles,
                                   checkpoint=pred_checkpoint[0].detach().float().cpu().numpy()))
    if self.step % 100 == 0 and len(self._v2xs_inputs) < 5:
      cpu = lambda t: None if t is None else t.detach().cpu()
      self._v2xs_inputs.append(dict(step=self.step, rgb=cpu(tick_data['rgb']), lidar_bev=cpu(lidar_bev),
                                    target_point=cpu(tick_data['target_point']),
                                    target_point_next=cpu(tick_data.get('target_point_next')), ego_vel=cpu(velocity),
                                    command=cpu(tick_data['command']), coop_states=cpu(coop_states), coop_mask=cpu(coop_mask),
                                    checkpoint=cpu(pred_checkpoint)))

  @torch.inference_mode()  # Turns off gradient computation
  def run_step(self, input_data, timestamp, sensors=None):  # pylint: disable=locally-disabled, unused-argument
    self.step += 1

    if not self.initialized:
      self._init()
      control = carla.VehicleControl(steer=0.0, throttle=0.0, brake=1.0)
      self.control = control
      tick_data = self.tick(input_data)
      if self.config.backbone not in ('aim'):
        self.lidar_last = deepcopy(tick_data['lidar'])
      return control

    # Need to run this every step for GPS filtering
    tick_data = self.tick(input_data)

    lidar_indices = []
    for i in range(self.config.lidar_seq_len):
      lidar_indices.append(i * self.config.data_save_freq)

    #Current position of the car
    ego_x = self.state_log[-1][0]
    ego_y = self.state_log[-1][1]
    ego_theta = self.state_log[-1][2]

    ego_x_last = self.state_log[-2][0]
    ego_y_last = self.state_log[-2][1]
    ego_theta_last = self.state_log[-2][2]

    # We only get half a LiDAR at every time step. Aligns the last half into the current coordinate frame.
    if self.config.backbone not in ('aim'):
      lidar_last = self.align_lidar(self.lidar_last, ego_x_last, ego_y_last, ego_theta_last, ego_x, ego_y, ego_theta)

    # Updates stop boxes by vehicle movement converting past predictions into the current frame.
    if self.stop_sign_controller:
      self.update_stop_box(self.stop_sign_buffer, ego_x_last, ego_y_last, ego_theta_last, ego_x, ego_y, ego_theta)

    if self.config.backbone not in ('aim'):
      lidar_current = deepcopy(tick_data['lidar'])
      lidar_full = np.concatenate((lidar_current, lidar_last), axis=0)

      self.lidar_buffer.append(lidar_full)

    if self.config.backbone not in ('aim'):
      # We wait until we have sufficient LiDARs
      if len(self.lidar_buffer) < (self.config.lidar_seq_len * self.config.data_save_freq):
        self.lidar_last = deepcopy(tick_data['lidar'])
        tmp_control = carla.VehicleControl(0.0, 0.0, 1.0)
        self.control = tmp_control

        return tmp_control

    if self.config.backbone in ('aim'):  # Image only method
      # Dummy data
      lidar_bev = torch.zeros((1, 1 + int(self.config.use_ground_plane), self.config.lidar_resolution_height,
                               self.config.lidar_resolution_width)).to(self.device, dtype=torch.float32)
    else:
      # Voxelize LiDAR and stack temporal frames
      lidar_bev = []
      # prepare LiDAR input
      for i in lidar_indices:
        lidar_point_cloud = deepcopy(self.lidar_buffer[-(i + 1)])

        # For single frame there is no point in realignment. The state_log index will also differ.
        if self.config.realign_lidar and self.config.lidar_seq_len > 1:
          # Position of the car when the LiDAR was collected
          curr_x = self.state_log[i][0]
          curr_y = self.state_log[i][1]
          curr_theta = self.state_log[i][2]

          # Voxelize to BEV for NN to process
          lidar_point_cloud = self.align_lidar(lidar_point_cloud, curr_x, curr_y, curr_theta, ego_x, ego_y, ego_theta)

        lidar_histogram = self.data.lidar_to_histogram_features(lidar_point_cloud,
                                                                use_ground_plane=self.config.use_ground_plane)

        lidar_histogram = torch.from_numpy(lidar_histogram).unsqueeze(0).to(self.device, dtype=torch.float32)
        lidar_bev.append(lidar_histogram)

        lidar_bev = torch.cat(lidar_bev, dim=1)

    if self.config.backbone not in ('aim'):
      self.lidar_last = deepcopy(tick_data['lidar'])

    # prepare velocity input
    gt_velocity = tick_data['speed']
    velocity = gt_velocity.reshape(1, 1)  # used by transfuser

    compute_debug_output = self.config.debug and (self.save_path is not None)

    # new checkpoint lookahead: calculate which checkpoint to use for control
    speed = gt_velocity.item()

    if self.stop_after_meter > 0:
      dt = self.config.carla_frame_rate
      self.meters_travelled = self.meters_travelled + speed * dt

    # V2XState plug-in: connected vehicles' ground-truth states from the simulator (privileged, by design of the premise)
    coop_states = coop_mask = None
    if getattr(self.config, 'use_v2x', 0) or getattr(self.config, 'use_v2x_bev', 0):
      # Lidar for the hidden/visible filter. The training flag (num_points in boxes/*.json.gz) is counted on the 360-degree
      # cloud (data_agent.py: current half + aligned last half). tick_data['lidar'] is only the current HALF sweep (lidar
      # 10 Hz, sim 20 Hz), so before 2026-10-13 roughly half of the visible vehicles had 0 hits every frame and were
      # flagged hidden, alternating with the scanned side. V2X_HIDDEN_LIDAR=half reproduces that historical behaviour.
      hid_lidar = tick_data.get('lidar')
      if os.environ.get('V2X_HIDDEN_LIDAR', 'full') == 'full' and self.config.backbone not in ('aim'):
        hid_lidar = lidar_full
      coop_states, coop_mask = self.v2x_states(lidar=hid_lidar)
    if getattr(self.config, 'use_v2x_bev', 0):   # late fusion: the same message model, rasterised into the lidar BEV channels
      raster = v2x_features.rasterize_states(coop_states, coop_mask, self.config.min_x, self.config.max_x, self.config.min_y, self.config.max_y,
                                             self.config.pixels_per_meter, getattr(self.config, 'v2x_bev_width', 2.0))
      lidar_bev = torch.cat((lidar_bev, raster.to(lidar_bev.dtype)), dim=1)
      if not getattr(self.config, 'use_v2x', 0):
        coop_states = coop_mask = None        # tokens are not part of this model; the states entered through the raster only

    # availability router: on frames where too few vehicles are sending, run the V2X-free base model instead
    nets = self.nets
    if self.base_nets:
      self.route_to_base = v2x_features.route_use_base(self.v2x_avail, self.route_thresh)
      if self.route_to_base:
        nets = self.base_nets
        self.route_base_frames += 1

    # forward pass
    pred_wps = []
    pred_target_speeds = []
    pred_checkpoints = []
    bounding_boxes = []
    wp_selected = None
    for i in range(len(nets)):
      if self.config.backbone in ('transFuser', 'aim', 'bev_encoder'):
        pred_wp, \
        pred_target_speed, \
        pred_checkpoint, \
        pred_semantic, \
        pred_bev_semantic, \
        pred_depth, \
        pred_bb_features,\
        attention_weights,\
        pred_wp_1,\
        selected_path = nets[i].forward(
          rgb=tick_data['rgb'],
          lidar_bev=lidar_bev,
          target_point=tick_data['target_point'],
          target_point_next=tick_data['target_point_next'] if (self.config.two_tp_input or getattr(self.config, 'v2xs_status_kv', 0)) else None,
          ego_vel=velocity,
          command=tick_data['command'],
          coop_states=coop_states,
          coop_mask=coop_mask)
        if i == 0 and os.environ.get('V2XS_DUMP') and getattr(nets[i], '_v2xs', None) is not None:
          self._v2xs_dump_step(nets[i], tick_data, lidar_bev, velocity, coop_states, coop_mask, pred_checkpoint)
        # Only convert bounding boxes when they are used.
        if self.config.detect_boxes and (compute_debug_output or self.config.backbone in ('aim') or
                                         self.stop_sign_controller):
          pred_bounding_box = nets[i].convert_features_to_bb_metric(pred_bb_features)
        else:
          pred_bounding_box = None
      else:
        raise ValueError('The chosen vision backbone does not exist. The options are: transFuser, aim, bev_encoder')

      if self.config.use_wp_gru:
        if self.config.multi_wp_output:
          wp_selected = 0
          if F.sigmoid(selected_path)[0].item() > 0.5:
            wp_selected = 1
            pred_wps.append(pred_wp_1)
          else:
            pred_wps.append(pred_wp)
        else:
          pred_wps.append(pred_wp)
      if self.config.use_controller_input_prediction:
        pred_target_speeds.append(F.softmax(pred_target_speed[0], dim=0))
        pred_checkpoints.append(pred_checkpoint[0])

      bounding_boxes.append(pred_bounding_box)

    # Average the predictions from ensembles
    if self.config.detect_boxes and (compute_debug_output or self.config.backbone in ('aim') or
                                     self.stop_sign_controller):
      # We average bounding boxes by using non-maximum suppression on the set of all detected boxes.
      bbs_vehicle_coordinate_system = t_u.non_maximum_suppression(bounding_boxes, self.config.iou_treshold_nms)

      self.bb_buffer.append(bbs_vehicle_coordinate_system)
      if self.v2x_self is not None and self.v2x_ego_pose is not None:
        self.v2x_self.update(bbs_vehicle_coordinate_system, self.v2x_ego_pose[0], self.v2x_ego_pose[1], self.step)
        if self.v2x_self_dump and self.v2x_self_dump[-1]['step'] == self.step:
          self.v2x_self_dump[-1]['dets'] = [np.asarray(bb, dtype=np.float64) for bb in bbs_vehicle_coordinate_system]
    else:
      bbs_vehicle_coordinate_system = None

    if self.stop_sign_controller:
      stop_for_stop_sign = self.stop_sign_controller_step(gt_velocity.item())

    if self.config.tp_attention:
      self.tp_attention_buffer.append(attention_weights[2])

    if self.config.use_wp_gru:
      self.pred_wp = torch.stack(pred_wps, dim=0).mean(dim=0)

    # calculate target speed scalar from model predictions
    if self.config.use_controller_input_prediction:
      pred_target_speed_ensemble = torch.stack(pred_target_speeds,
                                               dim=0).mean(dim=0)  # average across ensemble models' prediction

      if self.uncertainty_weight:
        uncertainty = pred_target_speed_ensemble.detach().cpu().numpy()
        if uncertainty[0] > self.config.brake_uncertainty_threshold:
          pred_target_speed_scalar = self.inference_target_speeds[0]
        else:
          pred_target_speed_scalar = sum(uncertainty * self.inference_target_speeds)
      else:
        pred_target_speed_index = torch.argmax(pred_target_speed_ensemble)
        pred_target_speed_scalar = self.inference_target_speeds[pred_target_speed_index]

    # Visualize the output of the last model
    if compute_debug_output:
      if self.config.use_controller_input_prediction:
        prob_target_speed = F.softmax(pred_target_speed, dim=1)
      else:
        prob_target_speed = pred_target_speed

      self.nets[0].visualize_model(
          self.save_path,
          self.step,
          tick_data['rgb'],
          lidar_bev,
          tick_data['target_point'],
          pred_wp,
          target_point_next=tick_data['target_point_next'] if self.config.two_tp_input else None,
          pred_semantic=pred_semantic,
          pred_bev_semantic=pred_bev_semantic,
          pred_depth=pred_depth,
          pred_checkpoint=pred_checkpoint,
          pred_speed=prob_target_speed,
          pred_target_speed_scalar=pred_target_speed_scalar,
          pred_bb=bbs_vehicle_coordinate_system,
          gt_speed=gt_velocity,
          gt_wp=pred_wp_1,
          wp_selected=wp_selected)

    if self.config.inference_direct_controller and self.config.use_controller_input_prediction:
      pred_checkpoints = torch.stack(pred_checkpoints, dim=0).mean(dim=0).detach().cpu().numpy()
      steer, throttle, brake = self.nets[0].control_pid_direct(pred_checkpoints, pred_target_speed_scalar, gt_velocity)
    elif self.config.use_wp_gru and not self.config.inference_direct_controller:
      steer, throttle, brake = self.nets[0].control_pid(self.pred_wp,
                                                        gt_velocity,
                                                        tuned_aim_distance=bool(self.tuned_aim_distance))
    else:
      raise ValueError('An output representation was chosen that was not trained.')

    # 0.1 is just an arbitrary low number to threshold when the car is stopped
    if gt_velocity < 0.1:
      self.stuck_detector += 1
    else:
      self.stuck_detector = 0

    # Restart mechanism in case the car got stuck. Not used a lot anymore but doesn't hurt to keep it.
    if self.stuck_detector > self.config.stuck_threshold:
      self.force_move = self.config.creep_duration

    if self.force_move > 0:
      emergency_stop = False
      if self.config.backbone not in ('aim'):
        # safety check
        safety_box = deepcopy(self.lidar_buffer[-1])

        # z-axis
        safety_box = safety_box[safety_box[..., 2] > self.config.safety_box_z_min]
        safety_box = safety_box[safety_box[..., 2] < self.config.safety_box_z_max]

        # y-axis
        safety_box = safety_box[safety_box[..., 1] > self.config.safety_box_y_min]
        safety_box = safety_box[safety_box[..., 1] < self.config.safety_box_y_max]

        # x-axis
        safety_box = safety_box[safety_box[..., 0] > self.config.safety_box_x_min]
        safety_box = safety_box[safety_box[..., 0] < self.config.safety_box_x_max]
        emergency_stop = (len(safety_box) > 0)  # Checks if the List is empty

      if not emergency_stop:
        print('Detected agent being stuck. Step: ', self.step)
        throttle = max(self.config.creep_throttle, throttle)
        brake = False
        self.force_move -= 1
      else:
        print('Creeping stopped by safety box. Step: ', self.step)
        throttle = 0.0
        brake = True
        self.force_move = self.config.creep_duration

    if self.stop_sign_controller:
      if stop_for_stop_sign:
        throttle = 0.0
        brake = True

    if self.stop_after_meter > 0 and self.meters_travelled > self.stop_after_meter:
      print(f'Stopping after {self.stop_after_meter} meters.')
      throttle = 0.0
      brake = True

    control = carla.VehicleControl(steer=float(steer), throttle=float(throttle), brake=float(brake))

    if self.IS_BENCH2DRIVE:
      # TODO doesn't seem to work
      metric_info = self.get_metric_info()
      self.metric_info[self.step] = metric_info
      if self.save_path is not None and self.step % 1 == 0:
        with open(self.save_path / 'metric_info.json', 'w') as outfile:
          ujson.dump(self.metric_info, outfile, indent=4)

    # CARLA will not let the car drive in the initial frames.
    # We set the action to brake so that the filter does not get confused.
    if self.step < self.config.inital_frames_delay:
      self.control = carla.VehicleControl(0.0, 0.0, 1.0)
    else:
      self.control = control

    return control

  def stop_sign_controller_step(self, ego_speed):
    """Checks whether the car is intersecting with one of the detected stop signs"""
    if self.clear_stop_sign > 0:
      self.clear_stop_sign -= 1

    if len(self.bb_buffer) < 1:
      return False
    stop_sign_stop_predicted = False
    extent = carla.Vector3D(self.config.ego_extent_x, self.config.ego_extent_y, self.config.ego_extent_z)
    origin = carla.Location(x=0.0, y=0.0, z=0.0)

    car_box = carla.BoundingBox(origin, extent)

    for bb in self.bb_buffer[-1]:
      if bb[7] == 3:  # Stop sign detected
        self.stop_sign_buffer.append(bb)

    if len(self.stop_sign_buffer) > 0:
      # Check if we need to stop
      stop_box = self.stop_sign_buffer[0]
      stop_origin = carla.Location(x=stop_box[0], y=stop_box[1], z=0.0)
      stop_extent = carla.Vector3D(stop_box[2], stop_box[3], 1.0)
      stop_carla_box = carla.BoundingBox(stop_origin, stop_extent)
      stop_carla_box.rotation = carla.Rotation(0.0, np.rad2deg(stop_box[4]), 0.0)

      if t_u.check_obb_intersection(stop_carla_box, car_box) and self.clear_stop_sign <= 0:
        if ego_speed > 0.01:
          stop_sign_stop_predicted = True
        else:
          # We have cleared the stop sign
          stop_sign_stop_predicted = False
          self.stop_sign_buffer.pop()
          # Stop signs don't come in herds, so we know we don't need to clear one for a while.
          self.clear_stop_sign = 100

    if len(self.stop_sign_buffer) > 0:
      # Remove boxes that are too far away
      if np.linalg.norm(self.stop_sign_buffer[0][:2]) > abs(self.config.max_x):
        self.stop_sign_buffer.pop()

    return stop_sign_stop_predicted

  def bb_detected_in_front_of_vehicle(self, ego_speed):
    if len(self.bb_buffer) < 1:  # We only start after we have 4 time steps.
      return False

    collision_predicted = False

    extent = carla.Vector3D(self.config.ego_extent_x, self.config.ego_extent_y, self.config.ego_extent_z)

    # Safety box
    bremsweg = ((ego_speed.cpu().numpy().item() * 3.6) / 10.0)**2 / 2.0  # Bremsweg formula for emergency break
    safety_x = np.clip(bremsweg + 1.0, a_min=2.0, a_max=4.0)  # plus one meter is the car.

    center_safety_box = carla.Location(x=safety_x, y=0.0, z=1.0)

    safety_bounding_box = carla.BoundingBox(center_safety_box, extent)
    safety_bounding_box.rotation = carla.Rotation(0.0, 0.0, 0.0)

    for bb in self.bb_buffer[-1]:
      # We just give them some arbitrary height. Does not matter
      bb_extent_z = 1.0
      loc_local = carla.Location(bb[0], bb[1], 0.0)
      extent_det = carla.Vector3D(bb[2], bb[3], bb_extent_z)
      bb_local = carla.BoundingBox(loc_local, extent_det)
      bb_local.rotation = carla.Rotation(0.0, np.rad2deg(bb[4]).item(), 0.0)

      if t_u.check_obb_intersection(safety_bounding_box, bb_local):
        collision_predicted = True

    return collision_predicted

  def align_lidar(self, lidar, x, y, orientation, x_target, y_target, orientation_target):
    pos_diff = np.array([x_target, y_target, 0.0]) - np.array([x, y, 0.0])
    rot_diff = t_u.normalize_angle(orientation_target - orientation)

    # Rotate difference vector from global to local coordinate system.
    rotation_matrix = np.array([[np.cos(orientation_target), -np.sin(orientation_target), 0.0],
                                [np.sin(orientation_target),
                                 np.cos(orientation_target), 0.0], [0.0, 0.0, 1.0]])
    pos_diff = rotation_matrix.T @ pos_diff

    return t_u.algin_lidar(lidar, pos_diff, rot_diff)

  def update_stop_box(self, boxes, x, y, orientation, x_target, y_target, orientation_target):
    pos_diff = np.array([x_target, y_target]) - np.array([x, y])
    rot_diff = t_u.normalize_angle(orientation_target - orientation)

    # Rotate difference vector from global to local coordinate system.
    rotation_matrix = np.array([[np.cos(orientation_target), -np.sin(orientation_target)],
                                [np.sin(orientation_target), np.cos(orientation_target)]])
    pos_diff = rotation_matrix.T @ pos_diff

    # Rotation matrix in local coordinate system
    local_rot_matrix = np.array([[np.cos(rot_diff), -np.sin(rot_diff)], [np.sin(rot_diff), np.cos(rot_diff)]])

    for _, box_pred in enumerate(boxes):
      box_pred[:2] = (local_rot_matrix.T @ (box_pred[:2] - pos_diff).T).T
      box_pred[4] = t_u.normalize_angle(box_pred[4] - rot_diff)

  def destroy(self, results=None):  # pylint: disable=locally-disabled, unused-argument
    """
    Gets called after a route finished.
    The leaderboard client doesn't properly clear up the agent after the route finishes so we need to do it here.
    Also writes logging files to disk.
    """
    if self.save_path is not None:
      self.lon_logger.dump_to_json()
      if len(self.nets[0].speed_histogram) > 0:
        with gzip.open(self.save_path / 'target_speeds.json.gz', 'wt', encoding='utf-8') as f:
          ujson.dump(self.nets[0].speed_histogram, f, indent=4)

      if self.config.tp_attention:
        if len(self.tp_attention_buffer) > 0:
          print('Average TP attention: ', sum(self.tp_attention_buffer) / len(self.tp_attention_buffer))
          with gzip.open(self.save_path / 'tp_attention.json.gz', 'wt', encoding='utf-8') as f:
            ujson.dump(self.tp_attention_buffer, f, indent=4)

        del self.tp_attention_buffer

    if os.environ.get('V2XS_DUMP') and getattr(self, '_v2xs_records', None):
      d = pathlib.Path(os.environ['V2XS_DUMP']); d.mkdir(parents=True, exist_ok=True)
      tag = time.strftime('%Y%m%d_%H%M%S') + f'_{os.getpid()}'
      with gzip.open(d / f'v2xs_{tag}.pkl.gz', 'wb') as fh:
        pickle.dump(self._v2xs_records, fh)
      torch.save(self._v2xs_inputs, d / f'v2xs_inputs_{tag}.pt')

    if getattr(self, 'v2x_self', None) is not None:
      print('V2X_SELF_SUMMARY ' + self.v2x_self_summary(), flush=True)
      if self.v2x_self_dump:
        dump_dir = pathlib.Path(os.environ['V2X_SELF_DUMP']); dump_dir.mkdir(parents=True, exist_ok=True)
        with gzip.open(dump_dir / f'selfdump_{time.strftime("%Y%m%d_%H%M%S")}_{os.getpid()}.pkl.gz', 'wb') as f:
          pickle.dump(self.v2x_self_dump, f)

    del self.nets
    del self.config
    del self.metric_info


# Filter Functions
def bicycle_model_forward(x, dt, steer, throttle, brake):
  # Kinematic bicycle model.
  # Numbers are the tuned parameters from World on Rails
  front_wb = -0.090769015
  rear_wb = 1.4178275

  steer_gain = 0.36848336
  brake_accel = -4.952399
  throt_accel = 0.5633837

  locs_0 = x[0]
  locs_1 = x[1]
  yaw = x[2]
  speed = x[3]

  if brake:
    accel = brake_accel
  else:
    accel = throt_accel * throttle

  wheel = steer_gain * steer

  beta = math.atan(rear_wb / (front_wb + rear_wb) * math.tan(wheel))
  next_locs_0 = locs_0.item() + speed * math.cos(yaw + beta) * dt
  next_locs_1 = locs_1.item() + speed * math.sin(yaw + beta) * dt
  next_yaws = yaw + speed / rear_wb * math.sin(beta) * dt
  next_speed = speed + accel * dt
  next_speed = next_speed * (next_speed > 0.0)  # Fast ReLU

  next_state_x = np.array([next_locs_0, next_locs_1, next_yaws, next_speed])

  return next_state_x


def measurement_function_hx(vehicle_state):
  '''
    For now we use the same internal state as the measurement state
    :param vehicle_state: VehicleState vehicle state variable containing
                          an internal state of the vehicle from the filter
    :return: np array: describes the vehicle state as numpy array.
                       0: pos_x, 1: pos_y, 2: rotatoion, 3: speed
    '''
  return vehicle_state


def state_mean(state, wm):
  '''
    We use the arctan of the average of sin and cos of the angle to calculate
    the average of orientations.
    :param state: array of states to be averaged. First index is the timestep.
    :param wm:
    :return:
    '''
  x = np.zeros(4)
  sum_sin = np.sum(np.dot(np.sin(state[:, 2]), wm))
  sum_cos = np.sum(np.dot(np.cos(state[:, 2]), wm))
  x[0] = np.sum(np.dot(state[:, 0], wm))
  x[1] = np.sum(np.dot(state[:, 1], wm))
  x[2] = math.atan2(sum_sin, sum_cos)
  x[3] = np.sum(np.dot(state[:, 3], wm))

  return x


def measurement_mean(state, wm):
  '''
  We use the arctan of the average of sin and cos of the angle to
  calculate the average of orientations.
  :param state: array of states to be averaged. First index is the
  timestep.
  '''
  x = np.zeros(4)
  sum_sin = np.sum(np.dot(np.sin(state[:, 2]), wm))
  sum_cos = np.sum(np.dot(np.cos(state[:, 2]), wm))
  x[0] = np.sum(np.dot(state[:, 0], wm))
  x[1] = np.sum(np.dot(state[:, 1], wm))
  x[2] = math.atan2(sum_sin, sum_cos)
  x[3] = np.sum(np.dot(state[:, 3], wm))

  return x


def residual_state_x(a, b):
  y = a - b
  y[2] = t_u.normalize_angle(y[2])
  return y


def residual_measurement_h(a, b):
  y = a - b
  y[2] = t_u.normalize_angle(y[2])
  return y


class EgoModel:
  """
      Kinematic bicycle model describing the motion of a car given it's state and
      action. Tuned parameters are taken from World on Rails.
      """

  def __init__(self, dt, ego_vehicle_model=True):
    self.dt = dt  # the following numbers are optimized for dt=1./20. = 20 FPS

    self.ego_vehicle_model = ego_vehicle_model

    # Kinematic bicycle model. Numbers are the tuned parameters from World
    # on Rails
    self.front_wb = -0.090769015
    self.rear_wb = 1.4178275
    self.steer_gain = 0.36848336
    self.brake_accel = -4.952399
    self.throt_accel = 0.5633837

    # Numbers are tuned parameters for the polynomial equations below using
    # a dataset where the car drives on a straight highway, accelerates to
    # 80 km/h and brakes to 0 km/h
    self.throt_values = np.array([
        9.63873001e-01, 4.37535692e-04, -3.80192912e-01, 1.74950069e+00, 9.16787414e-02, -7.05461530e-02,
        -1.05996152e-03, 6.71079346e-04
    ])
    self.brake_values = np.array([
        9.31711370e-03, 8.20967431e-02, -2.83832427e-03, 5.06587474e-05, -4.90357228e-07, 2.44419284e-09,
        -4.91381935e-12
    ])

  def forward(self, locs, yaws, spds, acts):
    # Kinematic bicycle model. Numbers are the tuned parameters from World
    # on Rails
    steer = acts[..., 0:1].item()
    throt = acts[..., 1:2].item()
    brake = acts[..., 2:3].astype(np.uint8)

    wheel = self.steer_gain * steer

    beta = math.atan(self.rear_wb / (self.front_wb + self.rear_wb) * math.tan(wheel))
    yaws = yaws.item()
    spds = spds.item()
    next_locs_0 = locs[0].item() + spds * math.cos(yaws + beta) * self.dt
    next_locs_1 = locs[1].item() + spds * math.sin(yaws + beta) * self.dt
    next_yaws = yaws + spds / self.rear_wb * math.sin(beta) * self.dt

    if self.ego_vehicle_model:
      if brake:
        spds = spds * 3.6
        features = np.array([spds, spds**2, spds**3, spds**4, spds**5, spds**6, spds**7]).T

        next_spds = (features @ self.brake_values).item() / 3.6
      else:
        throttle = np.clip(throt, 0., 1.0)
        # for a throttle value < 0.3 the car doesn't accelerate and the polynomial model below breaks
        if throttle < 0.3:
          next_spds = spds
        else:
          spds = spds * 3.6
          features = np.array([
              spds, spds**2, throttle, throttle**2, spds * throttle, spds * throttle**2, spds**2 * throttle,
              spds**2 * throttle**2
          ]).T

          next_spds = (features @ self.throt_values).item() / 3.6
    else:
      if brake:
        next_spds = spds + self.brake_accel * self.dt
      else:
        next_spds = spds + self.throt_accel * self.dt

    next_spds = max(0, next_spds)

    next_locs = np.array([next_locs_0, next_locs_1, locs[2]])
    next_yaws = np.array(next_yaws)
    next_spds = np.array(next_spds)

    return next_locs, next_yaws, next_spds
