import gc
import json
import logging
from contextlib import contextmanager, nullcontext

from wan_utils.dataset import cycle, LatentLMDBDataset
from wan_utils.misc import set_seed
import torch.distributed as dist
from omegaconf import OmegaConf
import torch
import wandb
import time
import os
from wan_utils.distributed import EMA_FSDP, barrier, fsdp_wrap, fsdp_state_dict, launch_distributed_job, get_fsdp_process_group, get_sp_data_sampler, get_sp_seed_offset


@contextmanager
def _nvtx_range(name, enabled):
    if not enabled:
        yield
        return

    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


def _percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _summarize_baseline_payloads(payloads, effective_bsz):
    record_count = min(len(payload["records"]) for payload in payloads)
    fields = payloads[0]["records"][0].keys()
    max_rank_records = []
    for index in range(record_count):
        max_rank_records.append({
            field: max(payload["records"][index][field] for payload in payloads)
            for field in fields
        })

    summary = {}
    for field in fields:
        values = [record[field] for record in max_rank_records]
        summary[field] = {
            "mean": sum(values) / len(values),
            "p50": _percentile(values, 0.50),
            "p90": _percentile(values, 0.90),
            "p99": _percentile(values, 0.99),
            "min": min(values),
            "max": max(values),
        }

    mean_step = max(payload["window_elapsed"] for payload in payloads) / record_count
    return {
        "record_count": record_count,
        "summary": summary,
        "window_mean_step_s": mean_step,
        "videos_per_second": effective_bsz / mean_step,
        "peak_gpu_allocated_gib": max(
            payload["peak_gpu_allocated"] for payload in payloads
        ) / (1024 ** 3),
        "peak_gpu_reserved_gib": max(
            payload["peak_gpu_reserved"] for payload in payloads
        ) / (1024 ** 3),
    }

class Trainer:
    """
    Bidirectional diffusion trainer.
    Mirrors wan_trainer/diffusion.py but uses BidirectionalDiffusion
    (is_causal=False, uniform timestep, no teacher forcing).
    """
    def __init__(self, config):
        self.config = config
        self.step = 0

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        launch_distributed_job(sp_size=getattr(config, "sp_size", 1))
        # Import after distributed init
        from model import BidirectionalDiffusion
        from pipeline import BidirectionalDiffusionInferencePipeline
        self._BidirectionalDiffusionInferencePipeline = BidirectionalDiffusionInferencePipeline
        fsdp_pg = get_fsdp_process_group()
        global_rank = dist.get_rank()

        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0
        self.causal = False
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

        # Step 2: Initialize the model and optimizer
        self.model = BidirectionalDiffusion(config, device=self.device)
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
            [param for param in self.model.generator.parameters()
             if param.requires_grad],
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay
        )

        # Step 3: Initialize the dataloader
        dataset = LatentLMDBDataset(config.data_path, max_pair=int(1e8))
        self.dataset = dataset
        sampler = get_sp_data_sampler(dataset, shuffle=True, drop_last=True)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.batch_size,
            sampler=sampler,
            num_workers=8)

        if dist.get_rank() == 0:
            print("DATASET SIZE %d" % len(dataset))
        self.dataloader = cycle(dataloader)

        # EMA
        rename_param = (
            lambda name: name.replace("_fsdp_wrapped_module.", "")
            .replace("_checkpoint_wrapped_module.", "")
            .replace("_orig_mod.", "")
        )
        self.name_to_trainable_params = {}
        for n, p in self.model.generator.named_parameters():
            if not p.requires_grad:
                continue
            renamed_n = rename_param(n)
            self.name_to_trainable_params[renamed_n] = p
        ema_weight = config.ema_weight
        self.generator_ema = None
        if (ema_weight is not None) and (ema_weight > 0.0):
            print(f"Setting up EMA with weight {ema_weight}")
            self.generator_ema = EMA_FSDP(self.model.generator, decay=ema_weight)

        # Load pretrained checkpoint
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
        self.eval_interval = getattr(self.config, "eval_interval", 0)
        if self.eval_interval:
            self.pipeline = self._BidirectionalDiffusionInferencePipeline(config, device=self.device)
            self.pipeline.generator = self.model.generator
            self.pipeline.text_encoder = self.model.text_encoder

    def save(self):
        print("Start gathering distributed model states...")
        generator_state_dict = fsdp_state_dict(self.model.generator)

        if self.config.ema_start_step < self.step:
            state_dict = {
                "generator": generator_state_dict,
                "generator_ema": self.generator_ema.full_state_dict(self.model.generator),
            }
        else:
            state_dict = {
                "generator": generator_state_dict,
            }

        if self.is_main_process:
            os.makedirs(os.path.join(self.output_path,
                        f"checkpoint_model_{self.step:06d}"), exist_ok=True)
            torch.save(state_dict, os.path.join(self.output_path,
                       f"checkpoint_model_{self.step:06d}", "model.pt"))
            print("Model saved to", os.path.join(self.output_path,
                  f"checkpoint_model_{self.step:06d}", "model.pt"))

    def train_one_step(self, batch):
        self.log_iters = 1

        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        # Step 1: Get the next batch of text prompts
        text_prompts = batch["prompts"]
        if not self.config.load_raw_video:
            clean_latent = batch["clean_latent"].to(
                device=self.device, dtype=self.dtype)
        else:
            frames = batch["frames"].to(
                device=self.device, dtype=self.dtype)
            with torch.no_grad():
                clean_latent = self.model.vae.encode_to_latent(
                    frames).to(device=self.device, dtype=self.dtype)
        image_latent = clean_latent[:, 0:1, ]

        batch_size = len(text_prompts)
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size

        # Step 2: Extract the conditional infos
        with torch.no_grad():
            conditional_dict = self.model.text_encoder(
                text_prompts=text_prompts)
            if not getattr(self, "unconditional_dict", None):
                unconditional_dict = self.model.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach()
                                      for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict
            else:
                unconditional_dict = self.unconditional_dict

        # Step 3: Train the generator
        generator_loss, log_dict = self.model.generator_loss(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            clean_latent=clean_latent,
            initial_latent=image_latent
        )
        self.generator_optimizer.zero_grad()
        generator_loss.backward()
        generator_grad_norm = self.model.generator.clip_grad_norm_(
            self.max_grad_norm)
        self.generator_optimizer.step()

        self.step += 1

        wandb_loss_dict = {
            "generator_loss": generator_loss.item(),
            "generator_grad_norm": generator_grad_norm.item(),
        }

        if self.is_main_process:
            if not self.disable_wandb:
                wandb.log(wandb_loss_dict, step=self.step)

        if self.step % self.config.gc_interval == 0:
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
                and (active_steps == 0 or next_step <= warmup_steps + active_steps)
            )
            capture_this_step = (
                nsight_capture_step > 0 and next_step == nsight_capture_step
            )
            if record_step and measurement_start is None:
                torch.cuda.synchronize(self.device)
                measurement_start = time.perf_counter()
            if capture_this_step:
                dist.barrier()
                if self.is_main_process:
                    print(
                        f"Starting Nsight Systems capture at step {next_step}",
                        flush=True,
                    )
                # cudaProfilerStart controls profiling per process/context.  Every
                # distributed worker must enable it so Nsight sees all eight GPUs.
                torch.cuda.profiler.start()
                dist.barrier()
            job_start = time.perf_counter()
            data_start = job_start
            with _nvtx_range("data_wait", capture_this_step):
                batch = next(self.dataloader)
            data_end = time.perf_counter()

            train_start = data_end
            start_event = torch.cuda.Event(enable_timing=True) if record_step else None
            end_event = torch.cuda.Event(enable_timing=True) if record_step else None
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
                if (not self.config.no_save) and self.step % self.config.log_iters == 0:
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
                            wandb.log({"per iteration time": current_time - self.previous_time}, step=self.step)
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
                record["train_step_gpu_s"] = start_event.elapsed_time(end_event) / 1000.0

            if bool(getattr(self.config, "profile_phases", False)):
                phase_records = getattr(self, "_baseline_phase_event_records", [])
                if len(phase_records) != len(records):
                    raise RuntimeError(
                        f"phase record count {len(phase_records)} != "
                        f"baseline record count {len(records)}"
                    )
                for record, phase_record in zip(records, phase_records):
                    record["inner_data_wait_s"] = phase_record["inner_data_wait_s"]
                    for phase_name, phase_event_pairs in phase_record["events"].items():
                        record[phase_name] = sum(
                            start.elapsed_time(end) / 1000.0
                            for start, end in phase_event_pairs
                        )

            payload = {
                "records": records,
                "window_elapsed": measurement_end - measurement_start,
                "peak_gpu_allocated": torch.cuda.max_memory_allocated(self.device),
                "peak_gpu_reserved": torch.cuda.max_memory_reserved(self.device),
            }
            payloads = [None] * dist.get_world_size()
            dist.all_gather_object(payloads, payload)
            if self.is_main_process:
                effective_bsz = (
                    int(self.config.batch_size)
                    * (dist.get_world_size() // int(self.config.sp_size))
                    * int(self.config.grad_accum_steps)
                )
                result = _summarize_baseline_payloads(payloads, effective_bsz)
                result.update({
                    "mode": "core" if benchmark_core else "job",
                    "world_size": dist.get_world_size(),
                    "effective_bsz": effective_bsz,
                    "local_batch_size": int(self.config.batch_size),
                    "grad_accum_steps": int(self.config.grad_accum_steps),
                    "seed": int(self.config.seed),
                    "warmup_steps": warmup_steps,
                    "active_steps": active_steps,
                    "max_steps": max_steps,
                    "generator_ckpt": str(getattr(self.config, "generator_ckpt", "")),
                    "gradient_checkpointing": bool(
                        getattr(self.config, "gradient_checkpointing", False)
                    ),
                    "gradient_checkpointing_interval": int(
                        getattr(self.config, "gradient_checkpointing_interval", 1)
                    ),
                    "selective_checkpoint_flash_attention": bool(
                        getattr(
                            self.config,
                            "selective_checkpoint_flash_attention",
                            False,
                        )
                    ),
                    "profile_phases": bool(
                        getattr(self.config, "profile_phases", False)
                    ),
                    "nsight_capture_step": nsight_capture_step,
                    "torch_profiler_path": torch_profiler_path,
                    "benchmark_disable_prope": bool(
                        getattr(self.config, "benchmark_disable_prope", False)
                    ),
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
