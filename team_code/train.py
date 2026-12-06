'''
Training script for training transFuser and related models.
Usage:
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
torchrun --nnodes=1 --nproc_per_node=2 --max_restarts=0 --rdzv_id=1234576890 --rdzv_backend=c10d
train.py --logdir /path/to/logdir --root_dir /path/to/dataset_root/ --id exp_000 --cpu_cores 8
'''

import argparse
import json
import os
import pathlib
import datetime
import random
import jsonpickle
import jsonpickle.ext.numpy as jsonpickle_numpy
from collections import defaultdict

from tqdm import tqdm
import numpy as np
import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader
import v2x_features
from torch.utils.tensorboard import SummaryWriter
from torch.distributed.elastic.multiprocessing.errors import record
from torch.distributed.optim import ZeroRedundancyOptimizer
import torch.multiprocessing as mp
if os.environ.get('TORCH_SHARING_STRATEGY'):  # e.g. file_system: avoids fd exhaustion with many DataLoader workers
  mp.set_sharing_strategy(os.environ['TORCH_SHARING_STRATEGY'])
from diskcache import Cache
import torchmetrics

from config import GlobalConfig
from model import LidarCenterNet
from data import CARLA_Data
from plant import PlanT

jsonpickle_numpy.register_handlers()
jsonpickle.set_encoder_options('json', sort_keys=True, indent=4)

# On some systems it is necessary to increase the limit on open file descriptors.
try:
  import resource
  rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
  resource.setrlimit(resource.RLIMIT_NOFILE, (4096, rlimit[1]))
except (ModuleNotFoundError, ImportError) as e:
  print(e)


@record  # Records error and tracebacks in case of failure
def main():
  torch.cuda.empty_cache()

  # Loads the default values for the argparse so we have only one default
  config = GlobalConfig()

  parser = argparse.ArgumentParser()
  parser.add_argument('--id', type=str, default=config.id, help='Unique experiment identifier.')
  parser.add_argument('--epochs', type=int, default=config.epochs, help='Number of train epochs.')
  parser.add_argument('--lr', type=float, default=config.lr, help='Learning rate.')
  parser.add_argument('--batch_size',
                      type=int,
                      default=config.batch_size,
                      help='Batch size for one GPU. When training with multiple GPUs the effective'
                      ' batch size will be batch_size*num_gpus')
  parser.add_argument('--logdir', type=str, required=True, help='Directory to log data and models to.')
  parser.add_argument('--load_file',
                      type=str,
                      default=config.load_file,
                      help='Model to load for initialization.'
                      'Expects the full path with ending /path/to/model.pth '
                      'Optimizer files are expected to exist in the same directory')
  parser.add_argument('--setting',
                      type=str,
                      default=config.setting,
                      help='What training setting to use. Options: '
                      'all: Train on all towns no validation data. '
                      '13_withheld: Do not train on Town 13. '
                      '12_only: Only trains with data from Town 12 '
                      'Withheld data is used for validation')
  parser.add_argument('--root_dir', type=str, required=True, nargs='+', help='Root directory of your training data')
  parser.add_argument('--schedule_reduce_epoch_01',
                      type=int,
                      default=config.schedule_reduce_epoch_01,
                      help='Epoch at which to reduce the lr by a factor of 10 the first '
                      'time. Only used with --schedule 1')
  parser.add_argument('--schedule_reduce_epoch_02',
                      type=int,
                      default=config.schedule_reduce_epoch_02,
                      help='Epoch at which to reduce the lr by a factor of 10 the second '
                      'time. Only used with --schedule 1')
  parser.add_argument('--backbone',
                      type=str,
                      default=config.backbone,
                      help='Which fusion backbone to use. Options: transFuser, aim, bev_encoder')
  parser.add_argument(
      '--image_architecture',
      type=str,
      default=config.image_architecture,
      help='Which architecture to use for the image branch. resnet34, regnety_032, hf-hub:apple/mobileclip_s0_timm etc.'
      'All options of the TIMM lib can be used but some might need adjustments to the backbone.')
  parser.add_argument('--lidar_architecture',
                      type=str,
                      default=config.lidar_architecture,
                      help='Which architecture to use for the lidar branch. Tested: resnet34, regnety_032.'
                      'Has the special video option video_resnet18 and video_swin_tiny.')
  parser.add_argument('--use_v2x', type=int, default=config.use_v2x,
                      help='V2XState plug-in: append cooperative vehicle state tokens to the decoder memory (0/1).')
  parser.add_argument('--v2x_k', type=int, default=config.v2x_k, help='Number of cooperative vehicle slots.')
  parser.add_argument('--v2x_rate', type=float, default=config.v2x_rate,
                      help='Penetration rate applied during training (hash-gated per actor id).')
  parser.add_argument('--v2x_rate_dropout', type=int, default=config.v2x_rate_dropout,
                      help='1: random per-sample penetration during training (rate 0 with prob v2x_p_zero, else U(0,1]).')
  parser.add_argument('--v2x_p_zero', type=float, default=config.v2x_p_zero, help='P(rate = 0) under v2x_rate_dropout.')
  parser.add_argument('--use_v2x_aux', type=int, default=config.use_v2x_aux,
                      help='Scheme C: auxiliary hidden-hazard head trained only on samples that received tokens.')
  parser.add_argument('--v2x_occ_weight', type=float, default=config.v2x_occ_weight,
                      help='Scheme C: loss weight for frames with a hidden connected hazard while the expert slows down (1 = off).')
  parser.add_argument('--v2x_hidden_pts', type=int, default=config.v2x_hidden_pts, help='<= this many lidar points -> hidden.')
  parser.add_argument('--v2x_occ_weight_all', type=float, default=config.v2x_occ_weight_all,
                      help='Scheme C: extra loss weight on every frame with a connected hidden hazard (1 = off).')
  parser.add_argument('--use_obj_query_tokens', type=int, default=config.use_obj_query_tokens,
                      help='1: LEAD-style implicit object-query tokens (no radar) in the decoder memory (HANDOVER 10947).')
  parser.add_argument('--obj_query_lr_mult', type=float, default=1.0, help='lr multiplier of the obj_query.* parameters (own param group).')
  parser.add_argument('--obj_query_radius', type=float, default=config.obj_query_radius, help='Label radius (m) of the object queries.')
  parser.add_argument('--use_v2x_aux_reg', type=int, default=config.use_v2x_aux_reg,
                      help='Scheme C+: regress the nearest connected hidden hazard state (only knowable from the token).')
  parser.add_argument('--v2x_dual_head', type=int, default=config.v2x_dual_head,
                      help='Scheme D: separate target-speed head for frames with cooperation (routed by the coop mask).')
  parser.add_argument('--v2x_vis_dropout', type=int, default=config.v2x_vis_dropout,
                      help='Scheme D3: drop tokens of sensor-visible vehicles at random, never those of hidden vehicles.')
  parser.add_argument('--v2x_vis_keep', type=float, default=config.v2x_vis_keep, help='Keep probability for visible-vehicle tokens.')
  parser.add_argument('--v2x_hazard_range', type=float, default=config.v2x_hazard_range, help='hazard range ahead (m).')
  parser.add_argument('--v2x_teacher_plugin', type=str, default=config.v2x_teacher_plugin,
                      help='Scheme R: run dir of the frozen co-trained plug-in; token samples get KD to it at the same gated tokens.')
  parser.add_argument('--v2x_teacher_base', type=str, default=config.v2x_teacher_base,
                      help='Scheme R: run dir of the frozen base; zero-token samples get KD to it instead of the imitation planning loss.')
  parser.add_argument('--v2x_kd_T', type=float, default=config.v2x_kd_T, help='Scheme R: distillation temperature (target speed).')
  parser.add_argument('--v2x_kd_w', type=float, default=config.v2x_kd_w, help='Scheme R: weight of each KD term, relative to the planning losses.')
  parser.add_argument('--save_every', type=int, default=0, help='>0: also keep model/optimizer files every N epochs (monitoring).')
  parser.add_argument('--keep_epochs', type=str, default='', help="extra epochs whose model/optimizer/scheduler/scaler files are kept, ':'-separated, e.g. '22:26' (HANDOVER 11080)")
  parser.add_argument('--use_bridgedrive', type=int, default=config.use_bridgedrive,
                      help='BridgeDrive: anchor-guided diffusion-bridge checkpoint head instead of the GRU (post-train from a base checkpoint).')
  parser.add_argument('--bridgedrive_anchor_path', type=str, default=config.bridgedrive_anchor_path)
  parser.add_argument('--bridgedrive_stats_path', type=str, default=config.bridgedrive_stats_path)
  parser.add_argument('--bridgedrive_step_num', type=int, default=config.bridgedrive_step_num)
  parser.add_argument('--use_v2xstate_head', type=int, default=config.use_v2xstate_head,
                      help='Original V2XState planner (spatial basis attention) as the checkpoint head instead of the GRU (post-train from a base checkpoint).')
  parser.add_argument('--v2xstate_basis_source', type=str, default=config.v2xstate_basis_source, choices=['state', 'feature', 'concat'])
  parser.add_argument('--v2xstate_mask_weight', type=float, default=config.v2xstate_mask_weight)
  parser.add_argument('--v2xstate_gate_weight', type=float, default=config.v2xstate_gate_weight)
  parser.add_argument('--use_v2xs_planner', type=int, default=config.use_v2xs_planner,
                      help='V2XState planner v2 (HANDOVER 15041): replaces the trunk decoder; tokens when use_v2x.')
  parser.add_argument('--v2xs_splat_sigma', type=float, default=config.v2xs_splat_sigma)
  parser.add_argument('--v2xs_traj_decoder', type=str, default=config.v2xs_traj_decoder, choices=['direct', 'gru'],
                      help="'gru' = HANDOVER 15428 F3: traj_points queries -> TF++'s target-point GRU + cumulative sum.")
  parser.add_argument('--v2xs_context_kv', type=int, default=config.v2xs_context_kv,
                      help='HANDOVER 15428 F1 on TF++: fused_features in the V2XState planner decoder K/V.')
  parser.add_argument('--v2xs_status_kv', type=int, default=config.v2xs_status_kv,
                      help='HANDOVER 15428 F2 on TF++: next target point in the V2XState planner decoder K/V.')
  parser.add_argument('--use_v2x_bev', type=int, default=config.use_v2x_bev,
                      help='Late fusion: rasterise the received vehicle states into extra lidar-BEV channels (input level, no decoder tokens).')
  parser.add_argument('--v2x_freeze_base', type=int, default=config.v2x_freeze_base,
                      help='Training-mode study: train only the token encoder (coop_*); everything else frozen and in eval mode.')
  parser.add_argument('--v2x_shuffle_train', type=int, default=config.v2x_shuffle_train,
                      help='Content control: training tokens rolled by one sample within the batch (another frame).')
  parser.add_argument('--v2x_plugin_lr_mult', type=float, default=config.v2x_plugin_lr_mult,
                      help='lr multiplier of the token encoder (coop_*) parameter group.')
  parser.add_argument('--tfm_reinit_planner', type=int, default=config.tfm_reinit_planner,
                      help='Perturbed start: re-initialise the planning decoder after loading the base (not on resume).')
  parser.add_argument('--tfm_mem_drop_p', type=float, default=config.tfm_mem_drop_p,
                      help='Modality dropout (training only): probability of hiding one BEV block from the planning decoder.')
  parser.add_argument('--tfm_mem_drop_lo', type=float, default=config.tfm_mem_drop_lo)
  parser.add_argument('--tfm_mem_drop_hi', type=float, default=config.tfm_mem_drop_hi)
  parser.add_argument('--use_v2x_adapter', type=int, default=config.use_v2x_adapter,
                      help='Scheme A: frozen-base residual adapter on the planning queries; only v2x_adapter.* is trained.')
  parser.add_argument('--v2x_adapter_layers', type=int, default=config.v2x_adapter_layers)
  parser.add_argument('--v2x_adapter_heads', type=int, default=config.v2x_adapter_heads)
  parser.add_argument('--v2x_adapter_ffn', type=int, default=config.v2x_adapter_ffn)
  parser.add_argument('--use_velocity',
                      type=int,
                      default=config.use_velocity,
                      help='Whether to use the velocity input. Expected values are 0:False, 1:True')
  parser.add_argument('--n_layer',
                      type=int,
                      default=config.n_layer,
                      help='Number of transformer layers used in the transfuser')
  parser.add_argument('--val_every', type=int, default=config.val_every, help='At which epoch frequency to validate.')
  parser.add_argument('--sync_batch_norm',
                      type=int,
                      default=config.sync_batch_norm,
                      help='0: Compute batch norm for each GPU independently, 1: Synchronize batch norms across GPUs.')
  parser.add_argument('--zero_redundancy_optimizer',
                      type=int,
                      default=config.zero_redundancy_optimizer,
                      help='0: Normal AdamW Optimizer, 1: Use zero-redundancy Optimizer to reduce memory footprint.')
  parser.add_argument('--use_disk_cache',
                      type=int,
                      default=config.use_disk_cache,
                      help='0: Do not cache the dataset 1: Cache the dataset on the disk pointed to by the SCRATCH '
                      'environment variable. Useful if the dataset is stored on shared slow filesystem and can be '
                      'temporarily stored on faster SSD storage on the compute node.')
  parser.add_argument('--lidar_seq_len',
                      type=int,
                      default=config.lidar_seq_len,
                      help='How many temporal frames in the LiDAR to use. 1 equals single timestep.')
  parser.add_argument('--realign_lidar',
                      type=int,
                      default=int(config.realign_lidar),
                      help='Whether to realign the temporal LiDAR frames, to all lie in the same coordinate frame.')
  parser.add_argument('--use_ground_plane',
                      type=int,
                      default=int(config.use_ground_plane),
                      help='Whether to use the ground plane of the LiDAR. Only affects methods using the LiDAR.')
  parser.add_argument('--use_controller_input_prediction',
                      type=int,
                      default=int(config.use_controller_input_prediction),
                      help='Whether to classify target speeds and regress a path as output representation.')
  parser.add_argument('--use_wp_gru',
                      type=int,
                      default=int(config.use_wp_gru),
                      help='Whether to predict the waypoint output representation.')
  parser.add_argument('--pred_len', type=int, default=config.pred_len, help='Number of waypoints the model predicts')
  parser.add_argument('--estimate_class_distributions',
                      type=int,
                      default=int(config.estimate_class_distributions),
                      help='# Whether to estimate the weights to re-balance CE loss, or use the config default.')
  parser.add_argument('--use_focal_loss',
                      type=int,
                      default=int(config.use_focal_loss),
                      help='# Whether to use focal loss instead of cross entropy for target speed classification.')
  parser.add_argument('--use_cosine_schedule',
                      type=int,
                      default=int(config.use_cosine_schedule),
                      help='Whether to use a cyclic cosine learning rate schedule instead of the linear one.')
  parser.add_argument('--augment',
                      type=int,
                      default=int(config.augment),
                      help='# Whether to use rotation and translation augmentation')
  parser.add_argument('--use_plant',
                      type=int,
                      default=int(config.use_plant),
                      help='If true trains a privileged PlanT model, otherwise a sensorimotor agent like TF++')
  parser.add_argument('--learn_origin',
                      type=int,
                      default=int(config.learn_origin),
                      help='Whether to learn the origin of the waypoints or use 0/0')
  parser.add_argument('--local_rank',
                      type=int,
                      default=int(config.local_rank),
                      help='Local rank for launch with torch.launch. Default = -999 means not used.')
  parser.add_argument('--train_sampling_rate',
                      type=int,
                      default=int(config.train_sampling_rate),
                      help='Rate at which the dataset is sub-sampled during training.'
                      'Should be an odd number ideally ending with 1 or 5, because of the LiDAR sweeps alternating '
                      'every frame')
  parser.add_argument('--use_amp',
                      type=int,
                      default=int(config.use_amp),
                      help='Currently amp produces inf gradients. DO NOT USE!.'
                      'Whether to use automatic mixed precision with fp16 during training.')
  parser.add_argument('--use_grad_clip',
                      type=int,
                      default=int(config.use_grad_clip),
                      help='Whether to clip the gradients during training.')
  parser.add_argument('--use_color_aug',
                      type=int,
                      default=int(config.use_color_aug),
                      help='Whether to use color augmentation on the images.')
  parser.add_argument('--use_semantic',
                      type=int,
                      default=int(config.use_semantic),
                      help='Whether to use semantic segmentation as auxiliary loss')
  parser.add_argument('--use_depth',
                      type=int,
                      default=int(config.use_depth),
                      help='Whether to use depth prediction as auxiliary loss for training.')
  parser.add_argument('--detect_boxes',
                      type=int,
                      default=int(config.detect_boxes),
                      help='Whether to use the bounding box auxiliary task.')
  parser.add_argument('--use_bev_semantic',
                      type=int,
                      default=int(config.use_bev_semantic),
                      help='Whether to use bev semantic segmentation as auxiliary loss for training.')
  parser.add_argument('--estimate_semantic_distribution',
                      type=int,
                      default=int(config.estimate_semantic_distribution),
                      help='Whether to estimate the weights to rebalance the semantic segmentation loss by class.'
                      'This is extremely slow.')
  parser.add_argument('--use_discrete_command',
                      type=int,
                      default=int(config.use_discrete_command),
                      help='Whether the discrete command is an input for the model.')
  parser.add_argument('--gru_hidden_size',
                      type=int,
                      default=int(config.gru_hidden_size),
                      help='Number of features used in the hidden size of the GRUs')
  parser.add_argument('--use_cutout',
                      type=int,
                      default=int(config.use_cutout),
                      help='Whether to use the cutout data augmentation technique.')
  parser.add_argument('--add_features',
                      type=int,
                      default=int(config.add_features),
                      help='Whether to add (or concatenate) the features at the end of the backbone.')
  parser.add_argument('--freeze_backbone',
                      type=int,
                      default=int(config.freeze_backbone),
                      help='Freezes the encoder and auxiliary heads. Should be used when loading a already trained '
                      'model. Can be used for fine-tuning or multi-stage training.')
  parser.add_argument('--learn_multi_task_weights',
                      type=int,
                      default=int(config.learn_multi_task_weights),
                      help='Whether to learn the multi-task weights according to https://arxiv.org/abs/1705.07115.')
  parser.add_argument('--transformer_decoder_join',
                      type=int,
                      default=int(config.transformer_decoder_join),
                      help='Whether to use a transformer decoder instead of global average pool + MLP for planning.')
  parser.add_argument('--bev_down_sample_factor',
                      type=int,
                      default=int(config.bev_down_sample_factor),
                      help='Factor (int) by which the bev auxiliary tasks are down-sampled.')
  parser.add_argument('--perspective_downsample_factor',
                      type=int,
                      default=int(config.perspective_downsample_factor),
                      help='Factor (int) by which the perspective auxiliary tasks are down-sampled.')
  parser.add_argument('--gru_input_size',
                      type=int,
                      default=int(config.gru_input_size),
                      help='Number of channels in the InterFuser GRU input and Transformer decoder.'
                      'Must be divisible by number of heads (8)')
  parser.add_argument('--num_repetitions',
                      type=int,
                      default=int(config.num_repetitions),
                      help='Our dataset consists of x repetitions of the same routes. '
                      'This specifies how many repetitions we will train with. Max 3, Min 1.')
  parser.add_argument('--bev_grid_height_downsample_factor',
                      type=int,
                      default=int(config.bev_grid_height_downsample_factor),
                      help='Ratio by which the height size of the voxel grid in BEV decoder are larger than width '
                      'and depth. Value should be >= 1. Larger values uses less gpu memory. '
                      'Only relevant for the bev_encoder backbone.')
  parser.add_argument('--wp_dilation',
                      type=int,
                      default=int(config.wp_dilation),
                      help='Factor by which the wp are dilated compared to full CARLA 20 FPS')
  parser.add_argument('--use_tp',
                      type=int,
                      default=int(config.use_tp),
                      help='Whether to use the target point as input to the network.')
  parser.add_argument('--continue_epoch',
                      type=int,
                      default=int(config.continue_epoch),
                      help='Whether to continue the training from the loaded epoch or from 0.')
  parser.add_argument('--max_height_lidar',
                      type=float,
                      default=float(config.max_height_lidar),
                      help='Points higher than this threshold are removed from the LiDAR.')
  parser.add_argument('--smooth_route',
                      type=int,
                      default=int(config.smooth_route),
                      help='Whether to smooth the route points with linear interpolation.')
  parser.add_argument('--use_speed_weights',
                      type=int,
                      default=int(config.use_speed_weights),
                      help='Whether to weight target speed classes.')
  parser.add_argument('--max_num_bbs',
                      type=int,
                      default=int(config.max_num_bbs),
                      help='Maximum number of bounding boxes our system can detect.')
  parser.add_argument('--use_optim_groups',
                      type=int,
                      default=int(config.use_optim_groups),
                      help='Whether to use optimizer groups to exclude some parameters from weight decay')
  parser.add_argument('--weight_decay',
                      type=float,
                      default=float(config.weight_decay),
                      help='Weight decay coefficient used during training')
  parser.add_argument('--use_label_smoothing',
                      type=int,
                      default=int(config.use_label_smoothing),
                      help='Whether to use label smoothing in the classification losses. '
                      'Not working as intended when combined with use_speed_weights.')
  parser.add_argument('--cpu_cores',
                      type=int,
                      required=True,
                      help='How many cpu cores are available on the machine.'
                      'The code will spawn a thread for each cpu.')
  parser.add_argument('--tp_attention',
                      type=int,
                      default=int(config.tp_attention),
                      help='Adds a TP at the TF decoder and computes it with attention visualization. '
                      'Only compatible with transformer decoder.')
  parser.add_argument('--multi_wp_output',
                      type=int,
                      default=int(config.multi_wp_output),
                      help='Predict 2 WP outputs and select between them. '
                      'Only compatible with use_wp=1, transformer_decoder_join=1')
  parser.add_argument('--seed',
                      type=int,
                      default=None,
                      help='Specify a torch seed for reproducible model initialization. '
                      'Training will still not be reproducible because of non-deterministic PyTorch operations.')
  parser.add_argument('--crop_image',
                      type=int,
                      default=int(config.crop_image),
                      help='Whether to crop the image to the dimensions specified in the config.')
  parser.add_argument('--input_path_to_target_speed_network',
                      type=int,
                      default=int(config.input_path_to_target_speed_network),
                      help='Whether to input the predicted checkpoints to the target speed network.')
  parser.add_argument('--predict_checkpoint_len',
                      type=int,
                      default=int(config.predict_checkpoint_len),
                      help='Number of checkpoints to be predicted by the GRU in the disentangled output '
                      'representation.')
  parser.add_argument('--max_x',
                      type=int,
                      default=int(config.max_x),
                      help='BEV range in front of the vehicle in meters')
  parser.add_argument('--crop_bev_height_only_from_behind',
                      type=int,
                      default=int(config.crop_bev_height_only_from_behind),
                      help='If true, cuts BEV off behind the vehicle. If False, cuts off front and back symetrically')
  parser.add_argument('--lidar_resolution_height',
                      type=int,
                      default=int(config.lidar_resolution_height),
                      help='Height of the lidar bev frame (change together with max_x)')
  parser.add_argument('--dataset_cache_name',
                      type=str,
                      default='dataset_cache',
                      help='Name of the temporary folder for dataet caching. Important to use this when running '
                      'multiple trainings with different input data')
  parser.add_argument('--cosine_t0',
                      type=int,
                      default=int(config.cosine_t0),
                      help='Multiplier for the cosine learning rate schedule.')
  parser.add_argument('--compile',
                      type=int,
                      default=int(config.compile),
                      help='Whether to use torch.compile on the model. Not necessarily faster with TF.')
  parser.add_argument('--compile_mode',
                      type=str,
                      default=str(config.compile_mode),
                      help='compile mode for torch compile')

  args = parser.parse_args()
  args.logdir = os.path.join(args.logdir, args.id)

  if args.seed is not None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

  if bool(args.use_disk_cache):
    # NOTE: This is specific to our cluster setup where the data is stored on slow storage.
    # During training, we cache the dataset on the fast storage of the local compute nodes.
    # Adapt to your cluster setup as needed. Important initialize the parallel threads from torch run to the
    # same folder (so they can share the cache).
    tmp_folder = str(os.environ.get('SCRATCH', '/tmp'))
    tmp_folder = tmp_folder + '/' + args.dataset_cache_name
    print('Tmp folder for dataset cache: ', tmp_folder)
    shared_dict = Cache(directory=tmp_folder, size_limit=int(768 * 1024**3))
  else:
    shared_dict = None

  # Use torchrun for starting because it has proper error handling. Local rank will be set automatically
  rank = int(os.environ['RANK'])  # Rank across all processes
  if args.local_rank == -999:  # For backwards compatibility
    local_rank = int(os.environ['LOCAL_RANK'])  # Rank on Node
  else:
    local_rank = int(args.local_rank)
  world_size = int(os.environ['WORLD_SIZE'])  # Number of processes
  print(f'RANK, LOCAL_RANK and WORLD_SIZE in environ: {rank}/{local_rank}/{world_size}')

  device = torch.device(f'cuda:{local_rank}')

  torch.distributed.init_process_group(backend='nccl',
                                       init_method='env://',
                                       world_size=world_size,
                                       rank=rank,
                                       timeout=datetime.timedelta(minutes=15))

  ngpus_per_node = torch.cuda.device_count()
  ncpus_per_node = args.cpu_cores
  num_workers = int(ncpus_per_node / ngpus_per_node)
  print('Rank:', rank, 'Device:', device, 'Num GPUs on node:', ngpus_per_node, 'Num CPUs on node:', ncpus_per_node,
        'Num workers:', num_workers)
  torch.cuda.device(device)
  # We want the highest performance
  torch.backends.cuda.matmul.allow_tf32 = True
  torch.backends.cudnn.benchmark = True
  torch.backends.cudnn.deterministic = False
  torch.backends.cudnn.allow_tf32 = True

  # Configure config. Converts all arguments into config attributes
  config.initialize(**vars(args))

  config.debug = int(os.environ.get('DEBUG_CHALLENGE', 0))
  # Before normalizing we need to set the losses we don't use to 0
  if config.use_plant:
    config.detailed_loss_weights['loss_semantic'] = 0.0
    config.detailed_loss_weights['loss_bev_semantic'] = 0.0
    config.detailed_loss_weights['loss_depth'] = 0.0
    config.detailed_loss_weights['loss_center_heatmap'] = 0.0
    config.detailed_loss_weights['loss_wh'] = 0.0
    config.detailed_loss_weights['loss_offset'] = 0.0
    config.detailed_loss_weights['loss_yaw_class'] = 0.0
    config.detailed_loss_weights['loss_yaw_res'] = 0.0
    config.detailed_loss_weights['loss_velocity'] = 0.0
    config.detailed_loss_weights['loss_brake'] = 0.0
  else:
    config.detailed_loss_weights['loss_forcast'] = 0.0

  if not config.use_controller_input_prediction:
    config.detailed_loss_weights['loss_target_speed'] = 0.0
    config.detailed_loss_weights['loss_checkpoint'] = 0.0

  if not config.use_wp_gru:
    config.detailed_loss_weights['loss_wp'] = 0.0

  if not config.use_semantic:
    config.detailed_loss_weights['loss_semantic'] = 0.0

  if not config.use_bev_semantic:
    config.detailed_loss_weights['loss_bev_semantic'] = 0.0

  if not config.use_depth:
    config.detailed_loss_weights['loss_depth'] = 0.0

  if not config.detect_boxes:
    config.detailed_loss_weights['loss_center_heatmap'] = 0.0
    config.detailed_loss_weights['loss_wh'] = 0.0
    config.detailed_loss_weights['loss_offset'] = 0.0
    config.detailed_loss_weights['loss_yaw_class'] = 0.0
    config.detailed_loss_weights['loss_yaw_res'] = 0.0
    config.detailed_loss_weights['loss_velocity'] = 0.0
    config.detailed_loss_weights['loss_brake'] = 0.0

  # Not possible to predicted in a principled way from a single frame
  if config.lidar_seq_len == 1 and config.seq_len == 1:
    config.detailed_loss_weights['loss_velocity'] = 0.0
    config.detailed_loss_weights['loss_brake'] = 0.0

  if config.freeze_backbone:
    config.detailed_loss_weights['loss_semantic'] = 0.0
    config.detailed_loss_weights['loss_bev_semantic'] = 0.0
    config.detailed_loss_weights['loss_depth'] = 0.0
    config.detailed_loss_weights['loss_center_heatmap'] = 0.0
    config.detailed_loss_weights['loss_wh'] = 0.0
    config.detailed_loss_weights['loss_offset'] = 0.0
    config.detailed_loss_weights['loss_yaw_class'] = 0.0
    config.detailed_loss_weights['loss_yaw_res'] = 0.0
    config.detailed_loss_weights['loss_velocity'] = 0.0
    config.detailed_loss_weights['loss_brake'] = 0.0

  if config.multi_wp_output:
    config.detailed_loss_weights['loss_selection'] = 1.0
  if config.use_bridgedrive:   # the diffusion head supervises the checkpoints (reference: raw weights 1.0 each, normalised with the rest)
    config.detailed_loss_weights['loss_ddbm_reg'] = 1.0
    config.detailed_loss_weights['loss_ddbm_cls'] = 1.0
    config.detailed_loss_weights['loss_checkpoint'] = 0.0
  if getattr(config, 'use_v2xstate_head', 0) or getattr(config, 'use_v2xs_planner', 0):   # original V2XState aux losses, relative to loss_checkpoint 1.0 (normalised with the rest)
    config.detailed_loss_weights['loss_v2xs_mask'] = float(config.v2xstate_mask_weight)
    config.detailed_loss_weights['loss_v2xs_gate'] = float(config.v2xstate_gate_weight)
  # Auxiliary V2X losses only count when their head exists; otherwise their 1.0 entries would shrink every other weight
  # through the normaliser below (fork 776a079, which trained tfpp_base_000 / tfpp_v2x_000, did not have these keys).
  if not getattr(config, 'use_v2x_aux', 0):
    config.detailed_loss_weights['loss_hidden_hazard'] = 0.0
  if not getattr(config, 'use_v2x_aux_reg', 0):
    config.detailed_loss_weights['loss_hidden_reg'] = 0.0
  if not getattr(config, 'use_obj_query_tokens', 0):
    config.detailed_loss_weights['loss_obj_query'] = 0.0
  assert not (getattr(config, 'use_obj_query_tokens', 0) and config.use_v2x), 'use_obj_query_tokens and use_v2x are mutually exclusive'
  if not (config.use_v2x and getattr(config, 'v2x_dual_head', 0)):
    config.detailed_loss_weights['loss_target_speed_sensor'] = 0.0

  if args.learn_multi_task_weights:
    for k in config.detailed_loss_weights:
      if config.detailed_loss_weights[k] > 0.0:
        config.detailed_loss_weights[k] = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32, requires_grad=True))
      else:
        # These losses we don't train
        config.detailed_loss_weights[k] = None
    # Convert to pytorch dictionary for proper parameter handling
    config.detailed_loss_weights = torch.nn.ParameterDict(config.detailed_loss_weights)
  else:
    # Normalize loss weights.
    factor = 1.0 / sum(config.detailed_loss_weights.values())
    for k in config.detailed_loss_weights:
      config.detailed_loss_weights[k] = config.detailed_loss_weights[k] * factor
    if config.v2x_teacher_plugin or config.v2x_teacher_base:   # scheme R: same normalised scale as loss_target_speed / loss_checkpoint
      for k in ('loss_kd_tok_ts', 'loss_kd_tok_ck', 'loss_kd_zero_ts', 'loss_kd_zero_ck'):
        config.detailed_loss_weights[k] = float(args.v2x_kd_w) * factor

  # Data, configures config. Create before the model
  train_set = CARLA_Data(root=config.data_roots,
                         config=config,
                         estimate_class_distributions=config.estimate_class_distributions,
                         estimate_sem_distribution=config.estimate_semantic_distribution,
                         shared_dict=shared_dict,
                         rank=rank,
                         validation=False)

  if args.setting != 'all':
    val_set = CARLA_Data(root=config.data_roots, config=config, shared_dict=shared_dict, rank=rank, validation=True)
  else:
    val_set = None

  if rank == 0:
    print('Target speed weights: ', config.target_speed_weights, flush=True)
    print('Angle weights: ', config.angle_weights, flush=True)
    print(f'Seed: {args.seed}', flush=True)
    print(f'config.crop_image: {config.crop_image}', flush=True)
    print(f'config.cropped_height: {config.cropped_height}', flush=True)
    print(f'config.cropped_width: {config.cropped_width}', flush=True)

  # Create model and optimizers
  if config.use_plant:
    model = PlanT(config)
  else:
    model = LidarCenterNet(config)

  # Register loss weights as parameters of the model if we learn them
  if args.learn_multi_task_weights:
    for k in config.detailed_loss_weights:
      if config.detailed_loss_weights[k] is not None:
        model.register_parameter(name='weight_' + k, param=config.detailed_loss_weights[k])
  model.cuda(device=device)

  start_epoch = 0  # Epoch to continue training from
  fresh_sd = {k: v.detach().clone() for k, v in model.state_dict().items()} if getattr(config, 'tfm_reinit_planner', 0) else None
  if not args.load_file is None:
    # Load checkpoint
    print('=============load=================')
    # Add +1 because the epoch before that was already trained
    load_name = str(pathlib.Path(args.load_file).stem)
    if args.continue_epoch:
      start_epoch = int(''.join(filter(str.isdigit, load_name))) + 1
    sd_load = torch.load(args.load_file, map_location=device)
    if getattr(config, 'use_v2x_bev', 0):   # fine-tuning a V2X-free base into the late-fusion model: pad the lidar stem, new channels start at zero
      sd_load, padded = model.adapt_state_dict_for_bev_fusion(sd_load)
      if rank == 0:
        print('use_v2x_bev: zero-padded raster input channels in', padded)
    load_res = model.load_state_dict(sd_load, strict=False)
    if rank == 0:   # strict=False: show what did not load (a fresh plug-in on a base checkpoint: only coop_* missing)
      print(f'load_state_dict: missing {len(load_res.missing_keys)} {load_res.missing_keys[:12]} | '
            f'unexpected {len(load_res.unexpected_keys)} {load_res.unexpected_keys[:12]}', flush=True)

  if getattr(config, 'tfm_reinit_planner', 0) and not args.continue_epoch:   # perturbed start; a resume keeps the trained decoder
    assert args.load_file, 'tfm_reinit_planner needs a base checkpoint'
    from model import reset_planner   # pylint: disable=import-outside-toplevel
    reset = reset_planner(model, fresh_sd)
    if rank == 0:
      print(f'tfm_reinit_planner: reset {len(reset)} planning-decoder tensors to fresh init', flush=True)
  if float(getattr(config, 'tfm_mem_drop_p', 0.0)) > 0:
    assert config.transformer_decoder_join and config.use_controller_input_prediction and not config.tp_attention \
        and not config.use_wp_gru and not getattr(config, 'v2x_dual_head', 0) and not getattr(config, 'use_v2x_adapter', 0), \
        'tfm_mem_drop_p is implemented on the plain checkpoint-decoder path only'
  del fresh_sd
  if getattr(config, 'use_v2x_adapter', 0):   # scheme A: everything but the adapter is the frozen base model
    for n_, p_ in model.named_parameters():
      p_.requires_grad_(n_.startswith('v2x_adapter.'))
  if getattr(config, 'v2x_freeze_base', 0):   # training-mode study, frozen tier: only the token encoder learns
    assert config.use_v2x and not getattr(config, 'use_v2x_adapter', 0) and args.load_file, 'v2x_freeze_base needs use_v2x and a base checkpoint'
    for n_, p_ in model.named_parameters():
      p_.requires_grad_(n_.startswith('coop_'))
  if config.freeze_backbone:
    model.backbone.requires_grad_(False)

    if config.detect_boxes:
      model.head.requires_grad_(False)

    if config.use_semantic:
      model.semantic_decoder.requires_grad_(False)

    if config.use_bev_semantic:
      model.bev_semantic_decoder.requires_grad_(False)

    if config.use_depth:
      model.depth_decoder.requires_grad_(False)

  # Synchronizing the Batch Norms increases the Batch size with which they are compute by *num_gpus
  if bool(args.sync_batch_norm):
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
  find_unused_parameters = False
  if config.use_plant or config.use_bridgedrive:   # BridgeDrive: layer-0 regression branch and the reg-stack cls branches get no gradient (as in the reference)
    find_unused_parameters = True
  if getattr(config, 'use_v2xstate_head', 0) and config.v2xstate_basis_source == 'feature':   # state_to_feature unused
    find_unused_parameters = True
  model = torch.nn.parallel.DistributedDataParallel(model,
                                                    device_ids=None,
                                                    output_device=None,
                                                    broadcast_buffers=False,
                                                    find_unused_parameters=find_unused_parameters)

  if config.use_optim_groups:
    params = model.module.create_optimizer_groups(config.weight_decay)
  else:
    params = model.parameters()
  if float(getattr(config, 'v2x_plugin_lr_mult', 1.0)) != 1.0:   # token encoder in its own group (the scheduler scales both)
    assert not config.use_optim_groups   # ZeroRedundancyOptimizer takes param-group dicts as well
    named = list(model.module.named_parameters())
    params = [{'params': [p_ for n_, p_ in named if not n_.startswith('coop_')]},
              {'params': [p_ for n_, p_ in named if n_.startswith('coop_')], 'lr': args.lr * float(config.v2x_plugin_lr_mult)}]
    assert len(params[1]['params']) > 0, 'v2x_plugin_lr_mult: no coop_* parameters'
  if float(getattr(config, 'obj_query_lr_mult', 1.0)) != 1.0:   # implicit object queries in their own group (SGDR scales it too)
    assert not config.use_optim_groups and float(getattr(config, 'v2x_plugin_lr_mult', 1.0)) == 1.0
    named = list(model.module.named_parameters())
    params = [{'params': [p_ for n_, p_ in named if not n_.startswith('obj_query.')]},
              {'params': [p_ for n_, p_ in named if n_.startswith('obj_query.')], 'lr': args.lr * float(config.obj_query_lr_mult)}]
    assert len(params[1]['params']) > 0, 'obj_query_lr_mult: no obj_query.* parameters'

  if args.compile:
    model = torch.compile(model, mode=args.compile_mode)
    print('Compiled model')

  if bool(args.zero_redundancy_optimizer):
    # Saves GPU memory during DDP training
    optimizer = ZeroRedundancyOptimizer(params, optimizer_class=optim.AdamW, lr=args.lr, amsgrad=True)
  else:
    optimizer = optim.AdamW(params, lr=args.lr, amsgrad=True)

  if not args.load_file is None and not config.freeze_backbone and args.continue_epoch:
    optimizer.load_state_dict(torch.load(args.load_file.replace('model_', 'optimizer_'), map_location=device))

  model_parameters = filter(lambda p: p.requires_grad, model.parameters())
  num_params = sum(np.prod(p.size()) for p in model_parameters)
  if rank == 0:
    print('Total trainable parameters: ', num_params)

  g_cuda = torch.Generator(device='cpu')
  g_cuda.manual_seed(torch.initial_seed())

  sampler_train = torch.utils.data.distributed.DistributedSampler(train_set,
                                                                  shuffle=True,
                                                                  num_replicas=world_size,
                                                                  rank=rank,
                                                                  drop_last=True)
  dataloader_train = DataLoader(train_set,
                                sampler=sampler_train,
                                batch_size=args.batch_size,
                                worker_init_fn=seed_worker,
                                generator=g_cuda,
                                num_workers=num_workers,
                                pin_memory=False,
                                persistent_workers=num_workers > 0,  # avoid the per-epoch worker respawn storm (D2/D3 died at epoch starts)
                                drop_last=True)

  if args.setting != 'all':
    sampler_val = torch.utils.data.distributed.DistributedSampler(val_set,
                                                                  shuffle=True,
                                                                  num_replicas=world_size,
                                                                  rank=rank,
                                                                  drop_last=True)
    dataloader_val = DataLoader(val_set,
                                sampler=sampler_val,
                                batch_size=args.batch_size,
                                worker_init_fn=seed_worker,
                                generator=g_cuda,
                                num_workers=num_workers,
                                pin_memory=False,
                                persistent_workers=num_workers > 0,  # avoid the per-epoch worker respawn storm (D2/D3 died at epoch starts)
                                drop_last=True)
  else:
    sampler_val, dataloader_val = None, None

  # Create logdir
  if ((not os.path.isdir(args.logdir)) and (rank == 0)):
    print('Created dir:', args.logdir, rank)
    os.makedirs(args.logdir, exist_ok=True)

  # We only need one process to log the losses
  if rank == 0:
    writer = SummaryWriter(log_dir=args.logdir)
    # Log args
    with open(os.path.join(args.logdir, 'args.txt'), 'w', encoding='utf-8') as f:
      json.dump(args.__dict__, f, indent=2)

    json_config = jsonpickle.encode(config)
    with open(os.path.join(args.logdir, 'config.json'), 'w') as f2:
      f2.write(json_config)
  else:
    writer = None

  if config.use_cosine_schedule:
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer,
                                                                     T_0=config.cosine_t0,
                                                                     T_mult=config.cosine_t_mult)
  else:
    milestones = [args.schedule_reduce_epoch_01, args.schedule_reduce_epoch_02]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=config.multi_step_lr_decay)
  scaler = torch.amp.GradScaler(device, enabled=bool(config.use_amp))
  if not args.load_file is None and not config.freeze_backbone:
    if args.continue_epoch:
      scheduler.load_state_dict(torch.load(args.load_file.replace('model_', 'scheduler_'), map_location=device))
      scaler.load_state_dict(torch.load(args.load_file.replace('model_', 'scaler_'), map_location=device))

  trainer = Engine(model=model,
                   optimizer=optimizer,
                   dataloader_train=dataloader_train,
                   dataloader_val=dataloader_val,
                   args=args,
                   config=config,
                   writer=writer,
                   device=device,
                   rank=rank,
                   world_size=world_size,
                   cur_epoch=start_epoch,
                   scheduler=scheduler,
                   scaler=scaler)

  trainer.teachers = {}
  for role, run_dir in (('plugin', config.v2x_teacher_plugin), ('base', config.v2x_teacher_base)):
    if run_dir:   # frozen, eval, perception heads skipped at forward time (planning outputs only)
      with open(os.path.join(run_dir, 'config.json'), 'rt', encoding='utf-8') as f:
        t_cfg = GlobalConfig(); t_cfg.__dict__.update(jsonpickle.decode(f.read()).__dict__)
      t_ck = sorted(fn for fn in os.listdir(run_dir) if fn.startswith('model_') and fn.endswith('.pth'))[-1]
      t_net = LidarCenterNet(t_cfg)
      if t_cfg.sync_batch_norm:
        t_net = torch.nn.SyncBatchNorm.convert_sync_batchnorm(t_net)
      t_net.load_state_dict(torch.load(os.path.join(run_dir, t_ck), map_location='cpu'), strict=True)
      t_cfg.use_semantic = t_cfg.use_bev_semantic = t_cfg.use_depth = t_cfg.detect_boxes = 0
      t_net.to(device).eval().requires_grad_(False)
      assert bool(getattr(t_cfg, 'use_v2x', 0)) == (role == 'plugin'), f'teacher {role} has use_v2x={getattr(t_cfg, "use_v2x", 0)}'
      trainer.teachers[role] = t_net
      if rank == 0:
        print(f'scheme R teacher {role}: {run_dir}/{t_ck} (strict load, frozen)')

  for epoch in range(trainer.cur_epoch, args.epochs):
    print(f'Epoch {epoch}, learning rate: ', scheduler.get_last_lr())
    # Update the seed depending on the epoch so that the distributed
    # sampler will use different shuffles across different epochs
    sampler_train.set_epoch(epoch)

    trainer.train()
    torch.cuda.empty_cache()

    if ((args.setting != 'all') and (epoch % args.val_every == 0)):
      trainer.validate()
      torch.cuda.empty_cache()

    if not config.use_cosine_schedule:
      scheduler.step()

    if bool(args.zero_redundancy_optimizer):
      # To save the whole optimizer we need to gather it on GPU 0.
      optimizer.consolidate_state_dict(0)
    if rank == 0:
      trainer.save()

    trainer.cur_epoch += 1


class Engine(object):
  """
    Engine that runs training.
    """

  def __init__(self,
               model,
               optimizer,
               dataloader_train,
               dataloader_val,
               args,
               config,
               writer,
               device,
               scheduler,
               scaler,
               rank=0,
               world_size=1,
               cur_epoch=0):
    self.cur_epoch = cur_epoch
    self.bestval_epoch = cur_epoch
    self.train_loss = []
    self.val_loss = []
    self.bestval = 1e10
    self.model = model
    self.optimizer = optimizer
    self.dataloader_train = dataloader_train
    self.dataloader_val = dataloader_val
    self.args = args
    self.config = config
    self.writer = writer
    self.device = device
    self.rank = rank
    self.world_size = world_size
    self.step = 0
    self.vis_save_path = self.args.logdir + r'/visualizations'
    self.scheduler = scheduler
    self.iters_per_epoch = len(self.dataloader_train)
    self.scaler = scaler

    if self.config.debug:
      pathlib.Path(self.vis_save_path).mkdir(parents=True, exist_ok=True)

    self.detailed_loss_weights = config.detailed_loss_weights

  def kd_losses(self, tok_sel, rgb, lidar, target_point, target_point_next, ego_vel, command, coop_states, coop_mask, s_ts, s_ck):
    """Scheme R distillation on the planning heads (target-speed logits at temperature T, checkpoints L1).
    Token samples -> frozen co-trained plug-in at the SAME gated tokens; zero-token samples -> frozen base. Each teacher
    only runs on its own subset. An empty subset contributes an exact zero (still attached to the graph for DDP)."""
    T = float(self.config.v2x_kd_T); out = {}
    for name, sel, role in (('tok', tok_sel, 'plugin'), ('zero', ~tok_sel, 'base')):
      teacher = self.teachers.get(role)
      if teacher is None or not bool(sel.any()):
        out[f'loss_kd_{name}_ts'] = 0.0 * s_ts.sum(); out[f'loss_kd_{name}_ck'] = 0.0 * s_ck.sum()
        continue
      kw = dict(rgb=rgb[sel], lidar_bev=lidar[sel], target_point=target_point[sel], ego_vel=ego_vel[sel], command=command[sel],
                target_point_next=target_point_next[sel] if (self.config.two_tp_input or getattr(self.config, 'v2xs_status_kv', 0)) else None)
      if role == 'plugin':
        kw.update(coop_states=coop_states[sel], coop_mask=coop_mask[sel])
      with torch.no_grad():
        t_out = teacher(**kw)
      t_ts, t_ck = t_out[1].float().detach(), t_out[2].float().detach()
      st_, sc_ = s_ts[sel].float(), s_ck[sel].float()
      out[f'loss_kd_{name}_ts'] = F.kl_div(F.log_softmax(st_ / T, 1), F.softmax(t_ts / T, 1), reduction='batchmean') * T * T
      out[f'loss_kd_{name}_ck'] = (sc_ - t_ck).abs().mean()
    return out

  def load_data_compute_loss(self, data, validation=False):
    # Validation = True will compute additional metrics not used for optimization
    # Load data used in both methods
    future_bounding_box_label = None
    if self.config.detect_boxes or self.config.use_plant:
      bounding_box_label = data['bounding_boxes'].to(self.device, dtype=torch.float32)
      if not self.config.use_plant:
        bb_center_heatmap = data['center_heatmap'].to(self.device, dtype=torch.float32)
        bb_wh = data['wh'].to(self.device, dtype=torch.float32)
        bb_yaw_class = data['yaw_class'].to(self.device, dtype=torch.long)
        bb_yaw_res = data['yaw_res'].to(self.device, dtype=torch.float32)
        bb_offset = data['offset'].to(self.device, dtype=torch.float32)
        bb_velocity = data['velocity'].to(self.device, dtype=torch.float32)
        bb_brake_target = data['brake_target'].to(self.device, dtype=torch.long)
        bb_pixel_weight = data['pixel_weight'].to(self.device, dtype=torch.float32)
        bb_avg_factor = data['avg_factor'].to(self.device, dtype=torch.float32)
      else:
        future_bounding_box_label = data['future_bounding_boxes'].to(self.device, dtype=torch.long)
    else:
      bounding_box_label = None
      bb_center_heatmap = None
      bb_wh = None
      bb_yaw_class = None
      bb_yaw_res = None
      bb_offset = None
      bb_velocity = None
      bb_brake_target = None
      bb_pixel_weight = None
      bb_avg_factor = None

    if self.config.use_wp_gru:
      ego_waypoint = data['ego_waypoints'].to(self.device, dtype=torch.float32)
    else:
      ego_waypoint = None

    target_point = data['target_point'].to(self.device, dtype=torch.float32)
    target_point_next = data['target_point_next'].to(self.device, dtype=torch.float32)
    command = data['command'].to(self.device, dtype=torch.float32)

    ego_vel = data['speed'].to(self.device, dtype=torch.float32).unsqueeze(1)

    if self.config.use_twohot_target_speeds:
      target_speed = data['target_speed_twohot'].to(self.device, dtype=torch.float32)
    else:
      target_speed = data['target_speed'].to(self.device, dtype=torch.long)

    # Load model specific data and execute model
    if self.config.use_plant:
      checkpoint = data['route'][:, :self.config.num_route_points].to(self.device, dtype=torch.float32)
      light_hazard = data['light'].to(self.device, dtype=torch.int32).unsqueeze(1)
      stop_hazard = data['stop_sign'].to(self.device, dtype=torch.int32).unsqueeze(1)
      junction = data['junction'].to(self.device, dtype=torch.int32).unsqueeze(1)
      route = data['route'][:, :self.config.num_route_points].to(self.device, dtype=torch.float32)

      pred_wp, pred_target_speed, \
      pred_checkpoint, pred_future_bounding_box = self.model(bounding_boxes=bounding_box_label,
                                    route=route,
                                    target_point=target_point,
                                    light_hazard=light_hazard,
                                    stop_hazard=stop_hazard,
                                    junction=junction,
                                    velocity=ego_vel)
    elif self.args.backbone in ('transFuser', 'aim', 'bev_encoder'):
      checkpoint = data['route'][:, :self.config.predict_checkpoint_len].to(self.device, dtype=torch.float32)
      rgb = data['rgb'].to(self.device, dtype=torch.float32)
      if self.config.use_semantic:
        semantic_label = data['semantic'].to(self.device, dtype=torch.long)
      else:
        semantic_label = None
      if self.config.use_bev_semantic:
        bev_semantic_label = data['bev_semantic'].to(self.device, dtype=torch.long)
      else:
        bev_semantic_label = None
      if self.config.use_depth:
        depth_label = data['depth'].to(self.device, dtype=torch.float32)
      else:
        depth_label = None
      if self.config.lidar_seq_len > 1:
        lidar = data['temporal_lidar'].to(self.device, dtype=torch.float32)
      else:
        lidar = data['lidar'].to(self.device, dtype=torch.float32)

      coop_states = coop_mask = None
      objq_state = objq_mask = None
      if getattr(self.config, 'use_obj_query_tokens', 0):
        objq_state = data['objq_state'].to(self.device, dtype=torch.float32)
        objq_mask = data['objq_mask'].to(self.device, dtype=torch.float32)
      occ_sample_weight = aux_label = aux_mask = aux_reg_label = aux_reg_mask = ts_sensor_mask = None
      if getattr(self.config, 'use_v2x_bev', 0):   # late fusion: raster of the received states appended to the lidar BEV (penetration 1 in training)
        bev_states = data['coop_states'].to(self.device, dtype=torch.float32); bev_mask = data['coop_mask'].to(self.device, dtype=torch.float32)
        raster = v2x_features.rasterize_states(bev_states, bev_mask, self.config.min_x, self.config.max_x, self.config.min_y, self.config.max_y,
                                               self.config.pixels_per_meter, self.config.v2x_bev_width)
        lidar = torch.cat((lidar, raster), dim=1)
      if self.config.use_v2x:
        coop_states = data['coop_states'].to(self.device, dtype=torch.float32)
        coop_mask = data['coop_mask'].to(self.device, dtype=torch.float32)
        if getattr(self.config, 'v2x_vis_dropout', 0) and not validation:
          coop_states, coop_mask = v2x_features.apply_visibility_dropout(coop_states, coop_mask, data['coop_hidden'].to(self.device),
                                                                          keep_visible=self.config.v2x_vis_keep)
          rates = torch.ones(coop_mask.shape[0], device=self.device)   # every vehicle is connected; only its token may be withheld
        elif self.config.v2x_rate_dropout and not validation:
          coop_states, coop_mask, rates = v2x_features.apply_random_rate(coop_states, coop_mask, data['coop_bucket'].to(self.device),
                                                                         p_zero=self.config.v2x_p_zero)
        else:
          coop_states, coop_mask = v2x_features.apply_rate(coop_states, coop_mask, data['coop_bucket'].to(self.device),
                                                           self.config.v2x_rate)
          rates = torch.full((coop_mask.shape[0],), float(self.config.v2x_rate), device=self.device)
        # scheme C: a CONNECTED (kept) vehicle that the ego's lidar does not see and that is a moving hazard ahead
        occ_conn = ((coop_mask * data['coop_hidden'].to(self.device) * data['coop_hazard'].to(self.device)).sum(1) > 0).float()
        w_all = getattr(self.config, 'v2x_occ_weight_all', 1.0)
        if (self.config.v2x_occ_weight > 1.0 or w_all > 1.0) and not validation:
          w = 1.0 + (self.config.v2x_occ_weight - 1.0) * occ_conn * data['slowdown'].to(self.device, dtype=torch.float32) \
                  + (w_all - 1.0) * occ_conn
          occ_sample_weight = w / w.mean()
        if self.config.use_v2x_aux:
          aux_label = occ_conn
          aux_mask = (rates > 0).float()
        if getattr(self.config, 'use_v2x_aux_reg', 0):
          # nearest (slots are distance-sorted) connected hidden hazard: its normalised [x, y, vx, vy] from the token itself
          cand = coop_mask * data['coop_hidden'].to(self.device) * data['coop_hazard'].to(self.device)       # (bs, K)
          first = torch.argmax(cand, dim=1)                                                                    # first slot with cand == 1 (or 0 if none)
          aux_reg_label = coop_states[torch.arange(coop_states.shape[0], device=self.device), first, :4]
          aux_reg_mask = (cand.sum(1) > 0).float()
        if getattr(self.config, 'v2x_dual_head', 0) and not validation:
          # the sensor head is supervised on every frame exactly once: rate-0 frames through the routed output,
          # token-bearing frames through the second (null-token) decoder pass
          ts_sensor_mask = (coop_mask.sum(1) > 0).float()
        kd_on = bool(getattr(self, 'teachers', None)) and not validation
        if kd_on:   # scheme R: imitation planning loss on token samples only; zero-token samples are supervised by the base teacher
          tok_sel = coop_mask.sum(1) > 0
          w_tok = tok_sel.float()
          occ_sample_weight = w_tok / w_tok.mean().clamp(min=1e-6)
      pred_wp,\
      pred_target_speed,\
      pred_checkpoint,\
      pred_semantic, \
      pred_bev_semantic, \
      pred_depth, \
      pred_bounding_box, _, \
      pred_wp_1, \
      selected_path = self.model(rgb=rgb,
                          lidar_bev=lidar,
                          target_point=target_point,
                          ego_vel=ego_vel,
                          command=command,
                          target_point_next=target_point_next if (self.config.two_tp_input or getattr(self.config, 'v2xs_status_kv', 0)) else None,
                          coop_states=coop_states,
                          coop_mask=coop_mask,
                          also_sensor_only=bool(getattr(self.config, 'v2x_dual_head', 0)) and not validation,
                          checkpoint_label=checkpoint if getattr(self.config, 'use_bridgedrive', 0) else None)
    else:
      raise ValueError('The chosen vision backbone does not exist. The options are: transFuser, aim, bev_encoder')

    compute_loss = self.model.module.compute_loss
    visualize_model = self.model.module.visualize_model

    if self.config.use_plant:
      losses = compute_loss(pred_wp=pred_wp,
                            pred_target_speed=pred_target_speed,
                            pred_checkpoint=pred_checkpoint,
                            pred_future_bounding_box=pred_future_bounding_box,
                            waypoint_label=ego_waypoint,
                            target_speed_label=target_speed,
                            checkpoint_label=checkpoint,
                            future_bounding_box_label=future_bounding_box_label)
    else:
      losses = compute_loss(pred_wp=pred_wp,
                            pred_target_speed=pred_target_speed,
                            pred_checkpoint=pred_checkpoint,
                            pred_semantic=pred_semantic,
                            pred_bev_semantic=pred_bev_semantic,
                            pred_depth=pred_depth,
                            pred_bounding_box=pred_bounding_box,
                            waypoint_label=ego_waypoint,
                            target_speed_label=target_speed,
                            checkpoint_label=checkpoint,
                            semantic_label=semantic_label,
                            bev_semantic_label=bev_semantic_label,
                            depth_label=depth_label,
                            center_heatmap_label=bb_center_heatmap,
                            wh_label=bb_wh,
                            yaw_class_label=bb_yaw_class,
                            yaw_res_label=bb_yaw_res,
                            offset_label=bb_offset,
                            velocity_label=bb_velocity,
                            brake_target_label=bb_brake_target,
                            pixel_weight_label=bb_pixel_weight,
                            avg_factor_label=bb_avg_factor,
                            pred_wp_1=pred_wp_1,
                            selected_path=selected_path,
                            sample_weight=occ_sample_weight,
                            aux_label=aux_label,
                            aux_mask=aux_mask,
                            aux_reg_label=aux_reg_label,
                            aux_reg_mask=aux_reg_mask,
                            ts_sensor_mask=ts_sensor_mask,
                            objq_state=objq_state,
                            objq_mask=objq_mask)
      if self.config.use_v2x and not validation and getattr(self, 'teachers', None):
        losses.update(self.kd_losses(tok_sel, rgb, lidar, target_point, target_point_next, ego_vel, command, coop_states, coop_mask,
                                     pred_target_speed, pred_checkpoint))

    # Compute metrics for logging
    metrics = {}
    if validation:
      if self.config.use_semantic and not self.config.use_plant:
        ss_miou = torchmetrics.functional.jaccard_index(pred_semantic,
                                                        semantic_label,
                                                        task='multiclass',
                                                        num_classes=self.config.num_semantic_classes).item()
        metrics['semantic_miou'] = ss_miou
      if self.config.use_bev_semantic and not self.config.use_plant:
        valid_bev_pixels = self.model.module.valid_bev_pixels

        visible_bev_semantic_label = valid_bev_pixels.squeeze(1).int() * bev_semantic_label
        # Set 0 class to ignore index -1
        visible_bev_semantic_label = (valid_bev_pixels.squeeze(1).int() - 1) + visible_bev_semantic_label

        bev_ss_miou = torchmetrics.functional.jaccard_index(pred_bev_semantic,
                                                            visible_bev_semantic_label,
                                                            task='multiclass',
                                                            ignore_index=-1,
                                                            num_classes=self.config.num_bev_semantic_classes).item()
        metrics['bev_semantic_miou'] = bev_ss_miou

    self.step += 1
    # Debug visualizations
    if self.config.debug and (self.step % self.config.train_debug_save_freq == 0) and \
        (self.vis_save_path is not None) and not self.config.use_plant:
      with torch.no_grad():
        if self.config.detect_boxes:
          pred_bounding_box = self.model.module.convert_features_to_bb_metric(pred_bounding_box)
        else:
          pred_bounding_box = None

        visualize_model(self.vis_save_path,
                        self.step,
                        rgb,
                        lidar,
                        target_point,
                        pred_wp,
                        target_point_next=target_point_next if self.config.two_tp_input else None,
                        pred_semantic=pred_semantic,
                        pred_bev_semantic=pred_bev_semantic,
                        pred_depth=pred_depth,
                        pred_checkpoint=pred_checkpoint,
                        pred_speed=F.softmax(pred_target_speed, dim=1) if pred_target_speed is not None else None,
                        pred_bb=pred_bounding_box,
                        gt_wp=ego_waypoint,
                        gt_bbs=bounding_box_label,
                        gt_checkpoints=checkpoint,
                        gt_bev_semantic=bev_semantic_label,
                        gt_speed=ego_vel)

    return losses, metrics

  def train(self):
    self.model.train()
    if getattr(self.config, 'v2x_freeze_base', 0):   # frozen tier: BN statistics and dropout of the base stay as trained
      for n_, m_ in self.model.module.named_modules():   # RNNs stay in train mode: cudnn has no eval-mode backward (single-layer
        if n_ and not n_.startswith('coop_') and not isinstance(m_, torch.nn.RNNBase):   # GRU, no dropout -> same output)
          m_.training = False

    num_batches = 0
    loss_epoch = 0.0
    detailed_losses_epoch = {key: 0.0 for key in self.detailed_loss_weights}
    self.optimizer.zero_grad(set_to_none=False)

    # Train loop
    for i, data in enumerate(tqdm(self.dataloader_train, disable=self.rank != 0)):

      with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=bool(self.config.use_amp)):
        losses, _ = self.load_data_compute_loss(data, validation=False)
        loss = torch.zeros(1, dtype=torch.float32, device=self.device)

        for key, value in losses.items():
          if self.config.learn_multi_task_weights:
            precision = torch.exp(-self.detailed_loss_weights[key])
            loss += precision * value + self.detailed_loss_weights[key]
            detailed_losses_epoch[key] += float(precision * value + self.detailed_loss_weights[key])
          else:
            loss += self.detailed_loss_weights[key] * value
            detailed_losses_epoch[key] += float(self.detailed_loss_weights[key] * float(value.item()))

      self.scaler.scale(loss).backward()

      if self.config.use_grad_clip:
        # Unscales the gradients of optimizers assigned params in-place
        self.scaler.unscale_(self.optimizer)
        # Since the gradients of optimizers assigned params are now unscaled, we can clip as usual.
        torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                       max_norm=int(self.config.grad_clip_max_norm),
                                       error_if_nonfinite=True)

      self.scaler.step(self.optimizer)
      self.scaler.update()
      self.optimizer.zero_grad(set_to_none=True)

      num_batches += 1
      loss_epoch += float(loss.item())

      if self.config.use_cosine_schedule:
        self.scheduler.step(self.cur_epoch + i / self.iters_per_epoch)

    self.optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()

    self.log_losses(loss_epoch, detailed_losses_epoch, num_batches, '')

  @torch.inference_mode()
  def validate(self):
    self.model.eval()

    num_batches = 0
    loss_epoch = 0.0
    detailed_val_losses_epoch = defaultdict(float)

    # Evaluation loop loop
    for data in tqdm(self.dataloader_val, disable=self.rank != 0):
      losses, metrics = self.load_data_compute_loss(data, validation=True)

      loss = torch.zeros(1, dtype=torch.float32, device=self.device)

      for key, value in losses.items():
        if self.config.learn_multi_task_weights:
          precision = torch.exp(-self.detailed_loss_weights[key])
          loss += precision * value + self.detailed_loss_weights[key]
          # We log the unweighted validation loss for comparability
          detailed_val_losses_epoch[key] += float(value)
        else:
          loss += self.detailed_loss_weights[key] * value
          detailed_val_losses_epoch[key] += float(self.detailed_loss_weights[key] * float(value.item()))

      for key, value in metrics.items():
        detailed_val_losses_epoch[key] += float(value)

      num_batches += 1
      loss_epoch += float(loss.item())

      del losses
      del metrics

    self.log_losses(loss_epoch, detailed_val_losses_epoch, num_batches, 'val_')

  def log_losses(self, loss_epoch, detailed_losses_epoch, num_batches, prefix=''):
    # Collecting the losses from all GPUs has led to issues.
    # I simply log the loss from GPU 0 for now they should be similar.
    if self.rank == 0:
      self.writer.add_scalar(prefix + 'loss_total', loss_epoch / num_batches, self.cur_epoch)

      for key, value in detailed_losses_epoch.items():
        self.writer.add_scalar(prefix + key, value / num_batches, self.cur_epoch)

  def save(self):

    model_file = os.path.join(self.args.logdir, f'model_{self.cur_epoch:04d}.pth')
    optimizer_file = os.path.join(self.args.logdir, f'optimizer_{self.cur_epoch:04d}.pth')
    scaler_file = os.path.join(self.args.logdir, f'scaler_{self.cur_epoch:04d}.pth')
    scheduler_file = os.path.join(self.args.logdir, f'scheduler_{self.cur_epoch:04d}.pth')

    # The parallel weights are named differently with the module.
    # We remove that, so that we can load the model with the same code.
    torch.save(self.model.module.state_dict(), model_file)

    torch.save(self.optimizer.state_dict(), optimizer_file)
    torch.save(self.scaler.state_dict(), scaler_file)
    torch.save(self.scheduler.state_dict(), scheduler_file)

    # Remove last epochs files to avoid accumulating storage
    if self.cur_epoch > 0:
      keep_prev_epoch = False
      if self.config.use_cosine_schedule:
        # We want to keep the model files that correspond to a minimum in the SGDR learning rate schedule
        # (skipping the first two)
        keep_epochs = [
            sum([self.config.cosine_t0 * self.config.cosine_t_mult**i for i in range(n)]) for n in range(3, 10)
        ]  # == [7, 15, 31, 63, 127, 255, 511]
        if self.cur_epoch in keep_epochs:
          # so we keep the models from the end of the epochs number 6, 14, 30
          # (epoch number 6 means it's the 7th epoch because we count from)
          keep_prev_epoch = True
      if getattr(self.args, 'save_every', 0) and self.cur_epoch % int(self.args.save_every) == 0:
        keep_prev_epoch = True   # epoch cur_epoch-1 is a monitoring checkpoint (every save_every epochs)
      if str(self.cur_epoch - 1) in [e for e in str(getattr(self.args, 'keep_epochs', '')).replace(',', ':').split(':') if e]:
        keep_prev_epoch = True   # requested late checkpoint for later resumes
      last_model_file = os.path.join(self.args.logdir, f'model_{self.cur_epoch - 1:04d}.pth')
      last_optimizer_file = os.path.join(self.args.logdir, f'optimizer_{self.cur_epoch - 1:04d}.pth')
      last_scaler_file = os.path.join(self.args.logdir, f'scaler_{self.cur_epoch - 1:04d}.pth')
      last_scheduler_file = os.path.join(self.args.logdir, f'scheduler_{self.cur_epoch - 1:04d}.pth')
      if not keep_prev_epoch:
        if os.path.isfile(last_model_file):
          os.remove(last_model_file)
        if os.path.isfile(last_optimizer_file):
          os.remove(last_optimizer_file)
        if os.path.isfile(last_scaler_file):
          os.remove(last_scaler_file)
        if os.path.isfile(last_scheduler_file):
          os.remove(last_scheduler_file)


# We need to seed the workers individually otherwise random processes in the
# dataloader return the same values across workers!
def seed_worker(worker_id):  # pylint: disable=locally-disabled, unused-argument
  worker_seed = (torch.initial_seed()) % 2**32  # this is different across workers, but not gpus when setting args.seed
  rank = int(os.environ['RANK'])
  # if args.seed is not None, torch.initial_seed is the same across different gpus, so we need to combine it with the
  # rank to get different rng seeds on different gpus. multiply with 1000 because the last digit is already
  # incremented across workers
  worker_seed = worker_seed + rank * 1000
  torch.manual_seed(worker_seed)
  np.random.seed(worker_seed)
  random.seed(worker_seed)
  print(
      f'Rank: {rank}, Worker id: {worker_id}, torch.inital_seed(): {torch.initial_seed()}, worker_seed: {worker_seed}')


if __name__ == '__main__':
  # Select how the threads in the data loader are spawned
  available_start_methods = mp.get_all_start_methods()
  if 'fork' in available_start_methods:
    mp.set_start_method('fork')
  # Available on all OS.
  elif 'spawn' in available_start_methods:
    mp.set_start_method('spawn')
  elif 'forkserver' in available_start_methods:
    mp.set_start_method('forkserver')
  print('Start method of multiprocessing:', mp.get_start_method())

  main()
