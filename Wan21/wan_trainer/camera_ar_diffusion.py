"""Camera-controlled AR diffusion trainer (Stage 1).

Standalone trainer that swaps:
1. Model: CameraCausalDiffusion (use_camera=True)
2. Dataset: CameraLatentLMDBDataset (provides viewmats/Ks)
3. train_one_step: passes viewmats/Ks doubled (teacher forcing) to generator_loss

All other logic (save, train loop, FSDP, EMA) inherited from base Trainer.
"""

import gc
import json
import logging
from contextlib import contextmanager, nullcontext

from wan_utils.dataset import cycle, CameraLatentLMDBDataset
from wan_utils.misc import set_seed
import torch.distributed as dist
from omegaconf import OmegaConf
import torch
import wandb
import time
import os
import math
from wan_utils.distributed import EMA_FSDP, barrier, fsdp_wrap, fsdp_state_dict, launch_distributed_job, get_fsdp_process_group, get_sp_data_sampler, get_sp_seed_offset

from wan_trainer.ar_diffusion import Trainer as _Base
from wan_trainer.bidirectional_diffusion import (
    _nvtx_range,
    _summarize_baseline_payloads,
)


@contextmanager
def _cuda_phase(event_pairs, name, enabled, nvtx_enabled=False):
    with _nvtx_range(name.removesuffix("_gpu_s"), nvtx_enabled):
        if not enabled:
            yield
            return

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            yield
        finally:
            end.record()
            event_pairs.setdefault(name, []).append((start, end))


class Trainer(_Base):
    def __init__(self, config):
        self.config = config
        self.step = 0

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        launch_distributed_job(sp_size=getattr(config, "sp_size", 1))
        from model import CameraCausalDiffusion
        from pipeline import CausalDiffusionInferencePipeline, CausalInferencePipeline
        self._CausalDiffusionInferencePipeline = CausalDiffusionInferencePipeline
        fsdp_pg = get_fsdp_process_group()
        global_rank = dist.get_rank()

        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0
        self.causal = config.causal
        self.disable_wandb = config.disable_wandb

        if config.seed == 0:
            random_seed = torch.randint(0, 10000000, (1,), device=self.device)
            dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()

        set_seed(config.seed + get_sp_seed_offset())

        if self.is_main_process and not self.disable_wandb:
            wandb.login(host=config.wandb_host, key=config.wandb_key)
            wandb.init(
                config=OmegaConf.to_container(config, resolve=True),
                name=config.config_name,
                entity=config.wandb_entity,
                project=config.wandb_project,
                dir=config.wandb_save_dir
            )

        self.output_path = config.logdir

        self.model = CameraCausalDiffusion(config, device=self.device)
        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy,
            process_group=fsdp_pg
        )
        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            process_group=fsdp_pg
        )

        if not config.no_visualize or config.load_raw_video:
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)

        self.generator_optimizer = torch.optim.AdamW(
            [param for param in self.model.generator.parameters() if param.requires_grad],
            lr=config.lr, betas=(config.beta1, config.beta2), weight_decay=config.weight_decay
        )

        dataset = CameraLatentLMDBDataset(config.data_path, max_pair=int(1e8))
        self.dataset = dataset
        sampler = get_sp_data_sampler(dataset, shuffle=True, drop_last=True)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=config.batch_size, sampler=sampler, num_workers=8)
        if dist.get_rank() == 0:
            print("DATASET SIZE %d" % len(dataset))
        self.dataloader = cycle(dataloader)

        rename_param = (
            lambda name: name.replace("_fsdp_wrapped_module.", "")
            .replace("_checkpoint_wrapped_module.", "")
            .replace("_orig_mod.", "")
        )
        self.name_to_trainable_params = {}
        for n, p in self.model.generator.named_parameters():
            if not p.requires_grad:
                continue
            self.name_to_trainable_params[rename_param(n)] = p
        ema_weight = config.ema_weight
        self.generator_ema = None
        if (ema_weight is not None) and (ema_weight > 0.0):
            self.generator_ema = EMA_FSDP(self.model.generator, decay=ema_weight)

        if getattr(config, "generator_ckpt", False):
            print(f"Loading pretrained generator from {config.generator_ckpt}")
            state_dict = torch.load(config.generator_ckpt, map_location="cpu")
            if "generator" in state_dict:
                state_dict = state_dict["generator"]
                fixed = {}
                for k, v in state_dict.items():
                    if k.startswith("model._fsdp_wrapped_module."):
                        k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
                    fixed[k] = v
                state_dict = fixed
            elif "model" in state_dict:
                state_dict = state_dict["model"]
            elif "generator_ema" in state_dict:
                gen_sd = state_dict["generator_ema"]
                fixed = {}
                for k, v in gen_sd.items():
                    if k.startswith("model._fsdp_wrapped_module."):
                        k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
                    fixed[k] = v
                state_dict = fixed
            self.model.generator.load_state_dict(state_dict, strict=True)

        if self.step < config.ema_start_step:
            self.generator_ema = None

        self.max_grad_norm = 10.0
        self.previous_time = None
        self.delta_mean = None
        self.rtf_ema_ratio = getattr(self.config, "rtf_ema_ratio", 0.9)
        self.eval_interval = getattr(self.config, "eval_interval", 0)
        self.eval_frames = getattr(self.config, "eval_num_output_frames", 21)
        self.eval_init = getattr(self.config, "eval_num_init_frames", 3)
        self.rtf_single_gpu_batch = getattr(self.config, "rtf_single_gpu_batch", 1)
        self.given_first_chunk = getattr(self.config, "given_first_chunk", True)
        if self.eval_interval:
            self.pipeline = self._CausalDiffusionInferencePipeline(config, device=self.device)
            self.pipeline.generator = self.model.generator
            self.pipeline.text_encoder = self.model.text_encoder

    def train_one_step(self, batch):
        self.log_iters = 1
        record_phases = bool(
            getattr(self.config, "profile_phases", False)
            and getattr(self, "_record_baseline_step", False)
        )
        record_nsight = bool(getattr(self, "_nsight_profile_step", False))
        phase_event_pairs = {}
        inner_data_wait_s = 0.0

        if (
            not getattr(self.config, "benchmark_core", False)
            and self.step % 20 == 0
        ):
            torch.cuda.empty_cache()

        grad_accum_steps = self.config.grad_accum_steps
        accumulated_loss = torch.zeros((), device=self.device)
        self.generator_optimizer.zero_grad(set_to_none=True)

        for micro_step in range(grad_accum_steps):
            if record_nsight:
                torch.cuda.nvtx.range_push(f"microbatch_{micro_step}")
            if micro_step > 0:
                data_start = time.perf_counter()
                with _nvtx_range("inner_data_wait", record_nsight):
                    batch = next(self.dataloader)
                inner_data_wait_s += time.perf_counter() - data_start

            text_prompts = batch["prompts"]
            with _cuda_phase(
                phase_event_pairs,
                "h2d_gpu_s",
                record_phases,
                record_nsight,
            ):
                if not self.config.load_raw_video:
                    clean_latent = batch["clean_latent"].to(
                        device=self.device, dtype=self.dtype
                    )
                else:
                    frames = batch["frames"].to(
                        device=self.device, dtype=self.dtype
                    )
                    with torch.no_grad():
                        clean_latent = self.model.vae.encode_to_latent(
                            frames
                        ).to(device=self.device, dtype=self.dtype)
                image_latent = clean_latent[:, 0:1, ]

                viewmats = batch["viewmats"].to(
                    device=self.device, dtype=self.dtype
                )
                Ks = batch["Ks"].to(device=self.device, dtype=self.dtype)

            batch_size = len(text_prompts)
            image_or_video_shape = list(self.config.image_or_video_shape)
            image_or_video_shape[0] = batch_size

            with _cuda_phase(
                phase_event_pairs,
                "text_encoder_gpu_s",
                record_phases,
                record_nsight,
            ):
                with torch.no_grad():
                    conditional_dict = self.model.text_encoder(
                        text_prompts=text_prompts
                    )
                    if not getattr(self, "unconditional_dict", None):
                        unconditional_dict = self.model.text_encoder(
                            text_prompts=[self.config.negative_prompt] * batch_size
                        )
                        unconditional_dict = {
                            key: value.detach()
                            for key, value in unconditional_dict.items()
                        }
                        self.unconditional_dict = unconditional_dict
                    else:
                        unconditional_dict = self.unconditional_dict

            sync_context = (
                nullcontext()
                if micro_step == grad_accum_steps - 1
                else self.model.generator.no_sync()
            )
            with sync_context:
                with _cuda_phase(
                    phase_event_pairs,
                    "generator_loss_forward_gpu_s",
                    record_phases,
                    record_nsight,
                ):
                    generator_loss, log_dict = self.model.generator_loss(
                        image_or_video_shape=image_or_video_shape,
                        conditional_dict=conditional_dict,
                        unconditional_dict=unconditional_dict,
                        clean_latent=clean_latent,
                        initial_latent=image_latent,
                        viewmats=viewmats,
                        Ks=Ks,
                    )
                with _cuda_phase(
                    phase_event_pairs,
                    "backward_gpu_s",
                    record_phases,
                    record_nsight,
                ):
                    (generator_loss / grad_accum_steps).backward()
            accumulated_loss += generator_loss.detach()
            if record_nsight:
                torch.cuda.nvtx.range_pop()

        if self.is_main_process and not getattr(self, "_first_bp_logged", False):
            print("[Trainer Entry] Wan21/wan_trainer/camera_ar_diffusion.py :: Trainer.train_one_step (first BP done)", flush=True)
            self._first_bp_logged = True
        with _cuda_phase(
            phase_event_pairs,
            "grad_clip_gpu_s",
            record_phases,
            record_nsight,
        ):
            generator_grad_norm = self.model.generator.clip_grad_norm_(
                self.max_grad_norm
            )
        with _cuda_phase(
            phase_event_pairs,
            "optimizer_step_gpu_s",
            record_phases,
            record_nsight,
        ):
            self.generator_optimizer.step()

        if record_phases:
            if not hasattr(self, "_baseline_phase_event_records"):
                self._baseline_phase_event_records = []
            self._baseline_phase_event_records.append({
                "events": phase_event_pairs,
                "inner_data_wait_s": inner_data_wait_s,
            })

        self.step += 1
        generator_loss = accumulated_loss / grad_accum_steps
        if getattr(self.config, "quality_signature_path", ""):
            self._last_quality_signature = {
                "generator_loss": generator_loss.item(),
                "generator_grad_norm": generator_grad_norm.item(),
            }

        if self.is_main_process and not self.disable_wandb:
            wandb.log({
                "generator_loss": generator_loss.item(),
                "generator_grad_norm": generator_grad_norm.item(),
            }, step=self.step)

        if (
            not getattr(self.config, "benchmark_core", False)
            and self.step % self.config.gc_interval == 0
        ):
            if dist.get_rank() == 0:
                logging.info("DistGarbageCollector: Running GC.")
            gc.collect()

    def train(self):
        max_steps = int(getattr(self.config, "max_steps", 0))
        warmup_steps = int(getattr(self.config, "metrics_warmup_steps", 0))
        active_steps = int(getattr(self.config, "metrics_active_steps", 0))
        metrics_path = str(getattr(self.config, "metrics_path", ""))
        benchmark_core = bool(getattr(self.config, "benchmark_core", False))
        records = []
        event_pairs = []
        measurement_start = None
        torch_profiler_path = str(
            getattr(self.config, "torch_profiler_path", "")
        )
        nsight_capture_step = int(
            getattr(self.config, "nsight_capture_step", 0)
        )
        profiler_complete = False
        if metrics_path:
            torch.cuda.reset_peak_memory_stats(self.device)

        while max_steps == 0 or self.step < max_steps:
            next_step = self.step + 1
            record_step = (
                bool(metrics_path)
                and next_step > warmup_steps
                and (
                    active_steps == 0
                    or next_step <= warmup_steps + active_steps
                )
            )
            capture_this_step = (
                nsight_capture_step > 0 and next_step == nsight_capture_step
            )
            if record_step and measurement_start is None:
                torch.cuda.synchronize(self.device)
                measurement_start = time.perf_counter()
            if capture_this_step:
                dist.barrier(device_ids=[self.device])
                if self.is_main_process:
                    print(
                        f"Starting Nsight Systems capture at step {next_step}",
                        flush=True,
                    )
                torch.cuda.profiler.start()
                dist.barrier(device_ids=[self.device])

            job_start = time.perf_counter()
            data_start = job_start
            with _nvtx_range("data_wait", capture_this_step):
                batch = next(self.dataloader)
            data_end = time.perf_counter()

            train_start = data_end
            start_event = (
                torch.cuda.Event(enable_timing=True) if record_step else None
            )
            end_event = (
                torch.cuda.Event(enable_timing=True) if record_step else None
            )
            if start_event is not None:
                start_event.record()
            self._record_baseline_step = record_step
            self._nsight_profile_step = capture_this_step
            profile_this_step = bool(
                torch_profiler_path
                and self.is_main_process
                and record_step
                and not profiler_complete
            )
            profiler_context = (
                torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ],
                    record_shapes=False,
                    profile_memory=False,
                    with_stack=False,
                )
                if profile_this_step
                else nullcontext()
            )
            with _nvtx_range("train_one_step", capture_this_step):
                with profiler_context as step_profiler:
                    self.train_one_step(batch)
            if profile_this_step:
                profiler_parent = os.path.dirname(torch_profiler_path)
                if profiler_parent:
                    os.makedirs(profiler_parent, exist_ok=True)
                step_profiler.export_chrome_trace(torch_profiler_path)
                table = step_profiler.key_averages().table(
                    sort_by="self_cuda_time_total",
                    row_limit=80,
                )
                with open(
                    f"{torch_profiler_path}.txt", "w", encoding="utf-8"
                ) as handle:
                    handle.write(table)
                    handle.write("\n")
                print(
                    f"PyTorch profiler trace saved to {torch_profiler_path}",
                    flush=True,
                )
                profiler_complete = True
            if end_event is not None:
                end_event.record()
            train_end = time.perf_counter()

            checkpoint_start = train_end
            with _nvtx_range("checkpoint", capture_this_step):
                if (
                    not self.config.no_save
                    and self.step % self.config.log_iters == 0
                ):
                    torch.cuda.empty_cache()
                    self.save()
                    torch.cuda.empty_cache()
            checkpoint_end = time.perf_counter()

            barrier_start = checkpoint_end
            with _nvtx_range("step_barrier", capture_this_step):
                if not benchmark_core:
                    barrier()
            barrier_end = time.perf_counter()

            post_start = barrier_end
            with _nvtx_range("post_step", capture_this_step):
                if self.is_main_process:
                    current_time = time.time()
                    if self.previous_time is None:
                        self.previous_time = current_time
                    else:
                        if not self.disable_wandb:
                            wandb.log(
                                {
                                    "per iteration time": (
                                        current_time - self.previous_time
                                    )
                                },
                                step=self.step,
                            )
                        self.previous_time = current_time
            post_end = time.perf_counter()

            if record_step:
                records.append({
                    "job_step_s": post_end - job_start,
                    "data_wait_s": data_end - data_start,
                    "train_step_wall_s": train_end - train_start,
                    "train_step_gpu_s": 0.0,
                    "checkpoint_s": checkpoint_end - checkpoint_start,
                    "barrier_s": barrier_end - barrier_start,
                    "post_s": post_end - post_start,
                })
                event_pairs.append((start_event, end_event))

            if capture_this_step:
                torch.cuda.synchronize(self.device)
                dist.barrier()
                if self.is_main_process:
                    print(
                        f"Stopping Nsight Systems capture at step {next_step}",
                        flush=True,
                    )
                    torch.cuda.profiler.stop()

        if metrics_path:
            torch.cuda.synchronize(self.device)
            measurement_end = time.perf_counter()
            for record, (start_event, end_event) in zip(records, event_pairs):
                record["train_step_gpu_s"] = (
                    start_event.elapsed_time(end_event) / 1000.0
                )

            if bool(getattr(self.config, "profile_phases", False)):
                phase_records = getattr(
                    self, "_baseline_phase_event_records", []
                )
                if len(phase_records) != len(records):
                    raise RuntimeError(
                        f"phase record count {len(phase_records)} != "
                        f"baseline record count {len(records)}"
                    )
                for record, phase_record in zip(records, phase_records):
                    record["inner_data_wait_s"] = phase_record[
                        "inner_data_wait_s"
                    ]
                    for phase_name, phase_pairs in phase_record["events"].items():
                        record[phase_name] = sum(
                            start.elapsed_time(end) / 1000.0
                            for start, end in phase_pairs
                        )

            payload = {
                "records": records,
                "window_elapsed": measurement_end - measurement_start,
                "peak_gpu_allocated": torch.cuda.max_memory_allocated(
                    self.device
                ),
                "peak_gpu_reserved": torch.cuda.max_memory_reserved(
                    self.device
                ),
            }
            payloads = [None] * dist.get_world_size()
            dist.all_gather_object(payloads, payload)
            if self.is_main_process:
                effective_bsz = (
                    int(self.config.batch_size)
                    * (dist.get_world_size() // int(self.config.sp_size))
                    * int(self.config.grad_accum_steps)
                )
                result = _summarize_baseline_payloads(
                    payloads, effective_bsz
                )
                result.update({
                    "stage": 1,
                    "mode": "core" if benchmark_core else "job",
                    "world_size": dist.get_world_size(),
                    "effective_bsz": effective_bsz,
                    "local_batch_size": int(self.config.batch_size),
                    "grad_accum_steps": int(self.config.grad_accum_steps),
                    "sp_size": int(self.config.sp_size),
                    "seed": int(self.config.seed),
                    "warmup_steps": warmup_steps,
                    "active_steps": active_steps,
                    "max_steps": max_steps,
                    "generator_ckpt": str(
                        getattr(self.config, "generator_ckpt", "")
                    ),
                    "gradient_checkpointing": bool(
                        getattr(self.config, "gradient_checkpointing", False)
                    ),
                    "selective_checkpoint_flash_attention": bool(
                        getattr(
                            self.config,
                            "selective_checkpoint_flash_attention",
                            False,
                        )
                    ),
                    "selective_checkpoint_policy": (
                        "packed_self_only"
                        if bool(
                            getattr(
                                self.config,
                                "selective_checkpoint_flash_attention",
                                False,
                            )
                        )
                        else "disabled"
                    ),
                    "profile_phases": bool(
                        getattr(self.config, "profile_phases", False)
                    ),
                    "nsight_capture_step": nsight_capture_step,
                    "packed_tf_flash_attention": bool(
                        getattr(
                            self.config, "packed_tf_flash_attention", False
                        )
                    ),
                    "torch_profiler_path": torch_profiler_path,
                })
                parent = os.path.dirname(metrics_path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(metrics_path, "w", encoding="utf-8") as handle:
                    json.dump(result, handle, indent=2, sort_keys=True)
                print(f"Baseline metrics saved to {metrics_path}", flush=True)

        quality_signature_path = str(
            getattr(self.config, "quality_signature_path", "")
        )
        if quality_signature_path:
            local_signature = getattr(self, "_last_quality_signature", None)
            signatures = [None] * dist.get_world_size()
            dist.all_gather_object(signatures, local_signature)
            if self.is_main_process:
                parent = os.path.dirname(quality_signature_path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(
                    quality_signature_path, "w", encoding="utf-8"
                ) as handle:
                    json.dump(signatures, handle, indent=2, sort_keys=True)
                print(
                    f"Quality signatures saved to {quality_signature_path}",
                    flush=True,
                )
