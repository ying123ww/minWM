#!/usr/bin/env python3
"""
Build camera-aware LMDB from WorldPlayGen data for Wan + PRoPE training.

Input:
    - input_json:  preencode_input.json with [image_path, caption, pose_json_path, pose_str]
    - video_dir:   {index}_{pose_str}/gen.mp4 (77 frames, 480x832)

Output LMDB keys (same format as build_dl3dv_lmdb.py):
    latents    -- (N, 20, 16, 60, 104) float16   Wan VAE latent
    prompts    -- (N,) str                        caption text
    intrinsics -- (N, 4) float32                  [fx/W, fy/H, cx/W, cy/H]
    poses      -- (N, 20, 7) float32              [tx,ty,tz, qx,qy,qz,qw]

Each 77-frame video -> 1 segment -> 20 latent frames.
Memory-safe: each rank streams to its own LMDB shard, rank 0 merges at end.

Usage:
    torchrun --nproc_per_node=8 build_worldplaygen_lmdb.py \
        --input_json /path/to/preencode_input.json \
        --video_dir  /path/to/videos \
        --output_dir /path/to/output_lmdb \
        --vae_path   wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth
"""

import argparse, json, os, re, shutil, time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import lmdb, numpy as np, torch, torch.nn.functional as F
from scipy.spatial.transform import Rotation
from tqdm import tqdm

# Wan VAE import (bypass wan/__init__ to avoid diffusers->torchao chain)
import importlib.util as _ilu
_vae_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "..", "wan", "modules", "vae.py")
_spec = _ilu.spec_from_file_location("wan_vae", _vae_path)
_vae_mod = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_vae_mod)
_video_vae = _vae_mod._video_vae

MAX_FRAMES = 77
N_LATENT = (MAX_FRAMES - 1) // 4 + 1  # 20
# bytes per sample for LMDB map_size estimation
PER_SAMPLE_BYTES = 20 * 16 * 60 * 104 * 2 + 4 * 4 + 20 * 7 * 4 + 2000
SHARD_SCHEMA_VERSION = "2"

try:
    import decord; decord.bridge.set_bridge("torch"); USE_DECORD = True
except ImportError:
    USE_DECORD = False; import cv2

def load_video_frames(video_path, target_h=480, target_w=832):
    """Load all 77 frames from video, resize, return [C, F, H, W] in [-1, 1]."""
    if USE_DECORD:
        vr = decord.VideoReader(video_path)
        if len(vr) < MAX_FRAMES:
            return None
        frames = vr.get_batch(list(range(MAX_FRAMES)))
        if isinstance(frames, torch.Tensor):
            frames = frames.numpy()
        elif hasattr(frames, "asnumpy"):
            frames = frames.asnumpy()
        tensor = torch.from_numpy(frames).float().permute(3, 0, 1, 2)
    else:
        cap = cv2.VideoCapture(video_path)
        buf = []
        for fi in range(MAX_FRAMES):
            ret, frame = cap.read()
            if not ret:
                cap.release()
                return None
            buf.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        tensor = torch.from_numpy(np.stack(buf)).float().permute(3, 0, 1, 2)
    if tensor.shape[2] != target_h or tensor.shape[3] != target_w:
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=(tensor.shape[1], target_h, target_w),
            mode="trilinear", align_corners=False,
        ).squeeze(0)
    tensor = (tensor / 255.0 - 0.5) * 2.0
    return tensor


def _rot_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_y(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _generate_camera_trajectory_local(motions):
    """Generate c2w 4x4 matrices from a list of motion dicts.

    Exact copy of HY-WorldPlay/hyvideo/generate_custom_trajectory.py to ensure
    poses match the .pt pipeline (preencode_generated_wdplay.py).
    """
    poses = []
    T = np.eye(4)
    poses.append(T.copy())
    for move in motions:
        if "yaw" in move:
            T[:3, :3] = T[:3, :3] @ _rot_y(move["yaw"])
        if "pitch" in move:
            T[:3, :3] = T[:3, :3] @ _rot_x(move["pitch"])
        forward = move.get("forward", 0.0)
        if forward != 0:
            T[:3, 3] += T[:3, :3] @ np.array([0, 0, forward])
        right = move.get("right", 0.0)
        if right != 0:
            T[:3, 3] += T[:3, :3] @ np.array([right, 0, 0])
        third_yaw = move.get("third_yaw", 0.0)
        if third_yaw != 0:
            theta = -third_yaw
            C = np.array([[1, 0, 0, 0], [0, 1, 0, 0],
                          [0, 0, 1, -1.0], [0, 0, 0, 1]])
            c_origin = C.copy()
            R_y = np.array([[np.cos(theta), 0, np.sin(theta)],
                            [0, 1, 0],
                            [-np.sin(theta), 0, np.cos(theta)]])
            C[:3, :3] = C[:3, :3] @ R_y
            C[:3, 3] = R_y @ C[:3, 3]
            T = T @ (np.linalg.inv(c_origin) @ C)
        poses.append(T.copy())
    return poses


def _parse_pose_string(pose_string):
    """Parse pose string like 'down-4, up-4, w-4, a-7' into motions list.

    Exact copy of preencode_generated_wdplay.py to ensure alignment.
    """
    forward_speed = 0.08
    yaw_speed = np.deg2rad(3)
    pitch_speed = np.deg2rad(3)
    motions = []
    for cmd in [c.strip() for c in pose_string.split(",")]:
        if not cmd:
            continue
        parts = cmd.split("-")
        action = parts[0].strip()
        num_frames = int(float(parts[1].strip()))
        for _ in range(num_frames):
            if action == "w":
                motions.append({"forward": forward_speed})
            elif action == "s":
                motions.append({"forward": -forward_speed})
            elif action == "a":
                motions.append({"right": -forward_speed})
            elif action == "d":
                motions.append({"right": forward_speed})
            elif action == "up":
                motions.append({"pitch": pitch_speed})
            elif action == "down":
                motions.append({"pitch": -pitch_speed})
            elif action == "left":
                motions.append({"yaw": -yaw_speed})
            elif action == "right":
                motions.append({"yaw": yaw_speed})
            else:
                raise ValueError(f"Unknown action: {action}")
    return motions


def poses_from_pose_str(pose_str):
    """Convert pose_str to (intrinsics, poses) matching the .pt pipeline.

    Regenerates c2w from pose_str via generate_camera_trajectory_local,
    then inverts to w2c. This is the same code path as
    preencode_generated_wdplay.py:poses_from_pose_str.

    Returns:
        intrinsics: (4,) float32 — [fx_norm, fy_norm, cx_norm, cy_norm]
        poses:      (N_LATENT, 7) float32 — [tx,ty,tz, qx,qy,qz,qw] w2c
    """
    motions = _parse_pose_string(pose_str)
    c2w_list = _generate_camera_trajectory_local(motions)
    assert len(c2w_list) >= N_LATENT, (
        f"pose_str '{pose_str}' produces {len(c2w_list)} frames, need {N_LATENT}")

    # Intrinsics: WorldPlayGen default (1920x1080, f~969.7)
    fx_norm = 969.6969696969696 / 1920.0
    fy_norm = 969.6969696969696 / 1080.0
    intrinsics = np.array([fx_norm, fy_norm, 0.5, 0.5], dtype=np.float32)

    # Poses: c2w → w2c → [tx,ty,tz, qx,qy,qz,qw]
    poses = np.zeros((N_LATENT, 7), dtype=np.float32)
    for i in range(N_LATENT):
        c2w = np.array(c2w_list[i])
        w2c = np.linalg.inv(c2w)
        poses[i, :3] = w2c[:3, 3]
        poses[i, 3:] = Rotation.from_matrix(w2c[:3, :3]).as_quat()

    return intrinsics, poses


def pose_str_to_dir_suffix(pose_str):
    return re.sub(r'[^a-z0-9]', '', pose_str.lower().replace(' ', ''))

class WanVAE:
    def __init__(self, vae_path, device, precision="fp32",
                 compile_vae=False):
        self.device = device
        self.precision = precision
        mean = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517,
                1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497,
                0.2503, -0.2921]
        std = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052,
               2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253,
               2.8251, 1.9160]
        self.mean = torch.tensor(mean, dtype=torch.float32, device=device)
        self.std = torch.tensor(std, dtype=torch.float32, device=device)
        self.scale = [self.mean, 1.0 / self.std]
        self.model = _video_vae(
            pretrained_path=vae_path, z_dim=16
        ).eval().requires_grad_(False).to(device)
        self.encode_impl = self.model.encode
        if compile_vae:
            self.encode_impl = torch.compile(
                self.model.encode, mode="reduce-overhead", dynamic=False
            )

    @torch.inference_mode()
    def encode(self, pixel):
        pixel = pixel.to(self.device)
        autocast_context = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.precision == "bf16" else nullcontext()
        )
        with autocast_context:
            z = self.encode_impl(pixel, self.scale).float()
        z = z.permute(0, 2, 1, 3, 4)  # (1,16,F,H,W) -> (1,F,16,H,W)
        return z.half()


def _prepare_item(item, target_h, target_w):
    try:
        video_tensor = load_video_frames(item["video_path"], target_h, target_w)
        if video_tensor is None:
            raise ValueError("video has fewer than 77 frames")
        intrinsics, poses = poses_from_pose_str(item["pose_str"])
        return video_tensor, intrinsics, poses, None
    except Exception as exc:
        return None, None, None, exc


def _prefetch_items(indexed_items, target_h, target_w, workers, depth):
    """Yield prepared items in input order with a bounded decode queue."""
    if workers == 0:
        for shard_idx, item in indexed_items:
            start = time.perf_counter()
            prepared = _prepare_item(item, target_h, target_w)
            yield shard_idx, item, *prepared, time.perf_counter() - start
        return

    iterator = iter(indexed_items)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = []
        for _ in range(depth):
            try:
                shard_idx, item = next(iterator)
            except StopIteration:
                break
            pending.append((
                shard_idx,
                item,
                executor.submit(_prepare_item, item, target_h, target_w),
            ))

        while pending:
            shard_idx, item, future = pending.pop(0)
            wait_start = time.perf_counter()
            prepared = future.result()
            wait_seconds = time.perf_counter() - wait_start
            try:
                next_idx, next_item = next(iterator)
                pending.append((
                    next_idx,
                    next_item,
                    executor.submit(
                        _prepare_item, next_item, target_h, target_w
                    ),
                ))
            except StopIteration:
                pass
            yield shard_idx, item, *prepared, wait_seconds


def _batched(iterable, batch_size):
    batch = []
    for value in iterable:
        batch.append(value)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _profile_region(profiler, name):
    if profiler is None:
        return nullcontext()
    return torch.profiler.record_function(name)


def _make_trace_handler(profile_dir, rank):
    def handler(profiler):
        os.makedirs(profile_dir, exist_ok=True)
        trace_path = os.path.join(
            profile_dir, f"rank{rank}_vae_trace.json"
        )
        table_path = os.path.join(
            profile_dir, f"rank{rank}_cuda_ops.txt"
        )
        profiler.export_chrome_trace(trace_path)
        table = profiler.key_averages(
            group_by_input_shape=True
        ).table(sort_by="self_cuda_time_total", row_limit=80)
        with open(table_path, "w") as output:
            output.write(table)
            output.write("\n")
        print(f"Profiler trace: {trace_path}")
        print(f"Profiler CUDA table: {table_path}")
    return handler


def _record_exists(txn, index):
    return all(
        txn.get(f"{name}_{index}_data".encode()) is not None
        for name in ("latents", "prompts", "intrinsics", "poses")
    )


def _get_resume_state(env):
    """Return committed output count, next shard index, and error count."""
    with env.begin() as txn:
        count_raw = txn.get(b"__count__")
        next_raw = txn.get(b"__next_shard_index__")
        errors_raw = txn.get(b"__errors__")
        if count_raw is not None and next_raw is not None:
            return (
                int(count_raw.decode()),
                int(next_raw.decode()),
                int(errors_raw.decode()) if errors_raw is not None else 0,
            )

        count = 0
        while _record_exists(txn, count):
            count += 1
        return count, count, 0


def _ensure_resume_compatible(env, count, precision, target_h, target_w):
    """Refuse to mix incompatible encoder settings inside one shard."""
    expected = {
        b"__precision__": precision,
        b"__target_h__": str(target_h),
        b"__target_w__": str(target_w),
    }
    with env.begin() as txn:
        stored = {key: txn.get(key) for key in expected}

    if count and stored[b"__precision__"] is None:
        # Shards created by the original encoder were FP32 at 480x832.
        if precision != "fp32" or (target_h, target_w) != (480, 832):
            raise ValueError(
                "legacy shard contains FP32 480x832 records; resume with "
                "--precision fp32 --target_h 480 --target_w 832, or use a "
                "fresh output directory"
            )

    for key, expected_value in expected.items():
        raw_value = stored[key]
        if raw_value is not None and raw_value.decode() != expected_value:
            raise ValueError(
                f"resume setting mismatch for {key.decode()}: shard has "
                f"{raw_value.decode()!r}, requested {expected_value!r}"
            )

    with env.begin(write=True) as txn:
        txn.put(b"__schema_version__", SHARD_SCHEMA_VERSION.encode())
        for key, value in expected.items():
            txn.put(key, value.encode())


def _commit_records(env, records, count, next_shard_index, errors,
                    first_shape, encoder_mode="eager_fp32"):
    with env.begin(write=True) as txn:
        for offset, (item, latent, intrinsics, poses) in enumerate(records):
            output_idx = count + offset
            txn.put(f"latents_{output_idx}_data".encode(), latent.tobytes())
            txn.put(f"prompts_{output_idx}_data".encode(),
                    item["caption"].encode())
            txn.put(f"intrinsics_{output_idx}_data".encode(),
                    intrinsics.tobytes())
            txn.put(f"poses_{output_idx}_data".encode(), poses.tobytes())
            txn.put(f"encoder_modes_{output_idx}_data".encode(),
                    encoder_mode.encode())

        new_count = count + len(records)
        txn.put(b"__count__", str(new_count).encode())
        txn.put(b"__next_shard_index__", str(next_shard_index).encode())
        txn.put(b"__errors__", str(errors).encode())
        if first_shape:
            txn.put(b"__lat_shape__",
                    " ".join(map(str, first_shape[0])).encode())
            txn.put(b"__intr_shape__",
                    " ".join(map(str, first_shape[1])).encode())
            txn.put(b"__poses_shape__",
                    " ".join(map(str, first_shape[2])).encode())
    return new_count


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input_json", required=True)
    p.add_argument("--video_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--vae_path",
                   default="wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")
    p.add_argument("--target_h", type=int, default=480)
    p.add_argument("--target_w", type=int, default=832)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--decode_workers", type=int, default=2)
    p.add_argument("--prefetch_depth", type=int, default=4)
    p.add_argument("--lmdb_commit_interval", type=int, default=32)
    p.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--max_samples", type=int, default=-1)
    p.add_argument(
        "--profile_active_batches", type=int, default=0,
        help=(
            "profile this many rank-0 batches after one wait and one warmup "
            "batch; disabled by default"
        ),
    )
    p.add_argument("--profile_dir", default="logs/profiling/wan_lmdb")
    p.add_argument(
        "--compile_vae", action="store_true",
        help="compile the VAE encode method with torch.compile",
    )
    return p.parse_args()

def main():
    args = parse_args()

    # Distributed setup
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        import torch.distributed as dist, datetime
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl",
                                timeout=datetime.timedelta(hours=4))
        global_rank = dist.get_rank()
    else:
        global_rank = 0
    device = torch.device(f"cuda:{local_rank}")

    # Load input JSON
    with open(args.input_json) as f:
        data_list = json.load(f)
    if global_rank == 0:
        print(f"Loaded {len(data_list)} entries from {args.input_json}")

    # Build video paths and validate
    valid_list = []
    for i, entry in enumerate(data_list):
        suffix = pose_str_to_dir_suffix(entry["pose_str"])
        vp = os.path.join(args.video_dir, f"{i:06d}_{suffix}", "gen.mp4")
        if os.path.exists(vp):
            valid_list.append({
                "index": i, "video_path": vp,
                "pose_str": entry["pose_str"],
                "caption": entry["caption"],
            })
    if global_rank == 0:
        print(f"Valid videos: {len(valid_list)} / {len(data_list)}")
    if args.max_samples > 0:
        valid_list = valid_list[:args.max_samples]

    for name in ("batch_size", "prefetch_depth", "lmdb_commit_interval"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be >= 1")
    if args.decode_workers < 0:
        raise ValueError("decode_workers must be >= 0")
    if args.profile_active_batches < 0:
        raise ValueError("profile_active_batches must be >= 0")

    # Shard across GPUs
    if world_size > 1:
        per_gpu = (len(valid_list) + world_size - 1) // world_size
        shard = valid_list[global_rank * per_gpu:(global_rank + 1) * per_gpu]
    else:
        shard = valid_list
    print(
        f"GPU{local_rank}: {len(shard)} samples, batch={args.batch_size}, "
        f"decode_workers={args.decode_workers}, precision={args.precision}, "
        f"compile_vae={args.compile_vae}"
    )
    encoder_mode = (
        f"{'compiled' if args.compile_vae else 'eager'}_{args.precision}"
    )

    # Each rank streams into its own LMDB shard (no memory buildup)
    os.makedirs(args.output_dir, exist_ok=True)
    rank_dir = os.path.join(args.output_dir, f".rank_{global_rank}")
    os.makedirs(rank_dir, exist_ok=True)
    rank_map = int(len(shard) * PER_SAMPLE_BYTES * 1.3) + 100_000_000
    rank_env = lmdb.open(rank_dir, map_size=rank_map, subdir=True)

    count, next_shard_index, errors = _get_resume_state(rank_env)
    _ensure_resume_compatible(
        rank_env, count, args.precision, args.target_h, args.target_w
    )
    if next_shard_index > len(shard):
        raise ValueError(
            f"resume index {next_shard_index} exceeds shard size {len(shard)}"
        )
    if next_shard_index:
        print(
            f"GPU{local_rank}: resuming at shard index {next_shard_index}, "
            f"{count} records already committed"
        )

    first_shape = None
    if count:
        first_shape = (
            (N_LATENT, 16, args.target_h // 8, args.target_w // 8),
            (4,),
            (N_LATENT, 7),
        )

    vae = None
    if next_shard_index < len(shard):
        vae = WanVAE(
            args.vae_path, device, precision=args.precision,
            compile_vae=args.compile_vae,
        )
        torch.cuda.reset_peak_memory_stats(device)

    indexed_items = enumerate(
        shard[next_shard_index:], start=next_shard_index
    )
    prepared_items = _prefetch_items(
        indexed_items,
        args.target_h,
        args.target_w,
        args.decode_workers,
        args.prefetch_depth,
    )

    pending_records = []
    pending_items = 0
    exposed_input_wait = 0.0
    gpu_seconds = 0.0
    gpu_batch_timings = []
    lmdb_seconds = 0.0
    processed_this_run = 0
    t0 = time.perf_counter()
    pbar = tqdm(
        total=len(shard), initial=next_shard_index,
        desc=f"GPU{local_rank}", disable=(global_rank != 0),
        dynamic_ncols=True,
    )
    profiler = None
    if args.profile_active_batches > 0 and global_rank == 0:
        profiler = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(
                wait=1, warmup=1, active=args.profile_active_batches,
                repeat=1,
            ),
            on_trace_ready=_make_trace_handler(
                args.profile_dir, global_rank
            ),
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        )
        profiler.start()

    for prepared_batch in _batched(prepared_items, args.batch_size):
        exposed_input_wait += sum(value[-1] for value in prepared_batch)
        valid_batch = []
        for shard_idx, item, video_tensor, intrinsics, poses, error, _ in prepared_batch:
            if error is not None:
                print(f"Error #{item['index']}: {error}")
                errors += 1
            else:
                valid_batch.append(
                    (item, video_tensor, intrinsics, poses)
                )

        if valid_batch:
            gpu_start = time.perf_counter()
            with _profile_region(profiler, "pipeline/cpu_stack"):
                pixel_cpu = torch.stack(
                    [value[1] for value in valid_batch], dim=0
                )
            with _profile_region(profiler, "pipeline/h2d"):
                pixel = pixel_cpu.to(device)
            with _profile_region(profiler, "pipeline/vae_encode"):
                latent_gpu = vae.encode(pixel)
            with _profile_region(profiler, "pipeline/d2h"):
                latent_batch = latent_gpu.cpu().numpy()
            gpu_batch_seconds = time.perf_counter() - gpu_start
            gpu_seconds += gpu_batch_seconds
            gpu_batch_timings.append(
                (gpu_batch_seconds, len(valid_batch))
            )
            del pixel_cpu, pixel, latent_gpu

            for latent, (item, _, intrinsics, poses) in zip(
                    latent_batch, valid_batch):
                pending_records.append((item, latent, intrinsics, poses))
                if first_shape is None:
                    first_shape = (
                        latent.shape, intrinsics.shape, poses.shape
                    )
                    if local_rank == 0:
                        print(
                            f"\nFirst sample: latent={latent.shape} "
                            f"intrinsics={intrinsics} poses={poses.shape}"
                        )
            del latent_batch

        next_shard_index = prepared_batch[-1][0] + 1
        pending_items += len(prepared_batch)
        processed_this_run += len(prepared_batch)
        if pending_items >= args.lmdb_commit_interval:
            write_start = time.perf_counter()
            count = _commit_records(
                rank_env, pending_records, count, next_shard_index,
                errors, first_shape, encoder_mode,
            )
            lmdb_seconds += time.perf_counter() - write_start
            pending_records = []
            pending_items = 0

        pbar.update(len(prepared_batch))
        elapsed = time.perf_counter() - t0
        speed = processed_this_run / elapsed if elapsed > 0 else 0
        pbar.set_postfix(
            ok=count + len(pending_records), err=errors,
            speed=f"{speed:.2f}it/s"
        )
        if profiler is not None:
            profiler.step()

    write_start = time.perf_counter()
    count = _commit_records(
        rank_env, pending_records, count, next_shard_index,
        errors, first_shape, encoder_mode,
    )
    lmdb_seconds += time.perf_counter() - write_start
    pbar.close()
    if profiler is not None:
        profiler.stop()
    rank_env.sync()
    rank_env.close()

    elapsed = time.perf_counter() - t0
    steady_gpu_seconds = sum(
        seconds for seconds, _ in gpu_batch_timings[1:]
    )
    steady_gpu_samples = sum(
        samples for _, samples in gpu_batch_timings[1:]
    )
    steady_gpu_per_sample = (
        steady_gpu_seconds / steady_gpu_samples
        if steady_gpu_samples else 0.0
    )
    peak_gib = (
        torch.cuda.max_memory_allocated(device) / 1024 ** 3
        if vae is not None else 0.0
    )
    print(
        f"GPU{local_rank}: {count} OK, {errors} errors, {elapsed:.1f}s; "
        f"exposed_input_wait={exposed_input_wait:.1f}s, "
        f"gpu_stage={gpu_seconds:.1f}s, lmdb_commit={lmdb_seconds:.1f}s, "
        f"steady_gpu_per_sample={steady_gpu_per_sample:.3f}s, "
        f"peak_allocated={peak_gib:.1f}GiB"
    )
    if shard and count == 0:
        raise RuntimeError(
            f"GPU{local_rank}: no samples were encoded from a non-empty shard"
        )

    # ---- Phase 2: Rank 0 merges per-rank LMDBs (streaming, constant mem) ----
    if world_size > 1:
        import torch.distributed as dist
        dist.barrier()

    if global_rank == 0:
        total = 0
        lat_shape = intr_shape = poses_shape = None
        for r in range(world_size):
            rd = os.path.join(args.output_dir, f".rank_{r}")
            if not os.path.exists(rd):
                continue
            renv = lmdb.open(rd, readonly=True, lock=False)
            with renv.begin() as txn:
                total += int(txn.get(b"__count__").decode())
                if lat_shape is None:
                    ls = txn.get(b"__lat_shape__")
                    if ls:
                        lat_shape = tuple(map(int, ls.decode().split()))
                        intr_shape = tuple(map(int,
                            txn.get(b"__intr_shape__").decode().split()))
                        poses_shape = tuple(map(int,
                            txn.get(b"__poses_shape__").decode().split()))
            renv.close()

        if total == 0:
            print("No valid samples.")
        else:
            print(f"Merging {total} samples from {world_size} ranks ...")
            final_dir = os.path.join(args.output_dir, "data")
            os.makedirs(final_dir, exist_ok=True)
            fmap = int(total * PER_SAMPLE_BYTES * 1.3) + 1_000_000_000
            env = lmdb.open(final_dir, map_size=fmap, subdir=True)

            gi = 0
            encoder_modes = set()
            wtxn = env.begin(write=True)
            for r in tqdm(range(world_size), desc="Merge ranks"):
                rd = os.path.join(args.output_dir, f".rank_{r}")
                if not os.path.exists(rd):
                    continue
                renv = lmdb.open(rd, readonly=True, lock=False)
                with renv.begin() as rtxn:
                    rc = int(rtxn.get(b"__count__").decode())
                    for j in range(rc):
                        lat = rtxn.get(f"latents_{j}_data".encode())
                        cap = rtxn.get(f"prompts_{j}_data".encode())
                        intr = rtxn.get(f"intrinsics_{j}_data".encode())
                        pos = rtxn.get(f"poses_{j}_data".encode())
                        mode = rtxn.get(
                            f"encoder_modes_{j}_data".encode()
                        ) or b"eager_fp32"
                        wtxn.put(f"latents_{gi}_data".encode(), lat)
                        wtxn.put(f"prompts_{gi}_data".encode(), cap)
                        wtxn.put(f"intrinsics_{gi}_data".encode(), intr)
                        wtxn.put(f"poses_{gi}_data".encode(), pos)
                        wtxn.put(f"encoder_modes_{gi}_data".encode(), mode)
                        encoder_modes.add(mode.decode())
                        gi += 1
                        if gi % args.lmdb_commit_interval == 0:
                            wtxn.commit()
                            wtxn = env.begin(write=True)
                renv.close()
            wtxn.commit()

            with env.begin(write=True) as txn:
                txn.put(b"latents_shape",
                        f"{total} {' '.join(map(str, lat_shape))}".encode())
                txn.put(b"prompts_shape", f"{total}".encode())
                txn.put(b"intrinsics_shape",
                        f"{total} {' '.join(map(str, intr_shape))}".encode())
                txn.put(b"poses_shape",
                        f"{total} {' '.join(map(str, poses_shape))}".encode())
                txn.put(b"encoder_modes_shape", f"{total}".encode())
                txn.put(b"preencode_precision", args.precision.encode())
                txn.put(b"preencode_modes",
                        ",".join(sorted(encoder_modes)).encode())
                txn.put(b"preencode_schema_version",
                        SHARD_SCHEMA_VERSION.encode())
            env.sync(); env.close()
            for r in range(world_size):
                rd = os.path.join(args.output_dir, f".rank_{r}")
                if os.path.exists(rd):
                    shutil.rmtree(rd)
            print(f"Done! {total} samples -> {final_dir}")

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
