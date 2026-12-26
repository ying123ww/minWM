"""Camera-controlled bidirectional diffusion trainer.

Standalone trainer that swaps:
1. Model: CameraBidirectionalDiffusion (use_camera=True)
2. Dataset: CameraLatentLMDBDataset (provides viewmats/Ks)
3. train_one_step: passes viewmats/Ks to generator_loss

All other logic (save, train loop, FSDP, EMA) inherited from base Trainer.
"""

import gc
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
from wan_utils.distributed import EMA_FSDP, barrier, fsdp_wrap, fsdp_state_dict, launch_distributed_job, get_fsdp_process_group, get_sp_data_sampler, get_sp_seed_offset

from wan_trainer.bidirectional_diffusion import Trainer as _Base, _nvtx_range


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
        # Replicate parent __init__ but swap model and dataset
        self.config = config
        self.step = 0

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        launch_distributed_job(sp_size=getattr(config, "sp_size", 1))
        from model import CameraBidirectionalDiffusion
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

        # Camera model
        self.model = CameraBidirectionalDiffusion(config, device=self.device)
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

        # Camera dataset
        dataset = CameraLatentLMDBDataset(config.data_path, max_pair=int(1e8))
        self.dataset = dataset
        sampler = get_sp_data_sampler(dataset, shuffle=True, drop_last=True)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.batch_size,
            sampler=sampler,
            num_workers=8,
        )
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
        self.eval_interval = getattr(self.config, "eval_interval", 0)
        if self.eval_interval:
            self.pipeline = self._BidirectionalDiffusionInferencePipeline(config, device=self.device)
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
                        clean_latent = self.model.vae.encode_to_latent(frames).to(
                            device=self.device, dtype=self.dtype
                        )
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
                    benchmark_disable_prope = bool(
                        getattr(
                            self.config, "benchmark_disable_prope", False
                        )
                    )
                    generator_loss, log_dict = self.model.generator_loss(
                        image_or_video_shape=image_or_video_shape,
                        conditional_dict=conditional_dict,
                        unconditional_dict=unconditional_dict,
                        clean_latent=clean_latent,
                        initial_latent=image_latent,
                        viewmats=None if benchmark_disable_prope else viewmats,
                        Ks=None if benchmark_disable_prope else Ks,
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
            print("[Trainer Entry] Wan21/wan_trainer/camera_bidirectional_diffusion.py :: Trainer.train_one_step (first BP done)", flush=True)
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
