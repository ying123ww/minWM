import argparse
import math
import os
from omegaconf import OmegaConf
import wandb

from wan_trainer import (
    DiffusionTrainer, BidirectionalDiffusionTrainer, ODETrainer,
    ScoreDistillationTrainer, ConsistencyDistillationTrainer,
    CameraDiffusionTrainer, CameraBidirectionalDiffusionTrainer,
    CameraODETrainer, CameraConsistencyDistillationTrainer,
    CameraScoreDistillationTrainer
)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--no_save", action="store_true")
    parser.add_argument("--no_visualize", action="store_true")
    parser.add_argument("--logdir", type=str, default="", help="Path to the directory to save logs")
    parser.add_argument("--wandb-save-dir", type=str, default="", help="Path to the directory to save wandb logs")
    parser.add_argument("--disable-wandb", action="store_true")
    parser.add_argument("--tf", action="store_true")
    parser.add_argument("--sp_size", type=int, default=1, help="Sequence parallel size (1=off)")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--metrics-warmup-steps", type=int, default=0)
    parser.add_argument("--metrics-active-steps", type=int, default=0)
    parser.add_argument("--metrics-path", type=str, default="")
    parser.add_argument("--benchmark-core", action="store_true")
    parser.add_argument("--profile-phases", action="store_true")
    parser.add_argument("--nsight-capture-step", type=int, default=0)
    parser.add_argument("--disable-gradient-checkpointing", action="store_true")
    parser.add_argument("--gradient-checkpointing-interval", type=int, default=None)
    parser.add_argument(
        "--selective-checkpoint-flash-attention",
        dest="selective_checkpoint_flash_attention",
        action="store_true",
    )
    parser.add_argument(
        "--no-selective-checkpoint-flash-attention",
        dest="selective_checkpoint_flash_attention",
        action="store_false",
    )
    parser.add_argument("--torch-profiler-path", type=str, default="")
    parser.add_argument("--benchmark-disable-prope", action="store_true")
    parser.add_argument(
        "--packed-tf-flash-attention",
        dest="packed_tf_flash_attention",
        action="store_true",
    )
    parser.add_argument(
        "--no-packed-tf-flash-attention",
        dest="packed_tf_flash_attention",
        action="store_false",
    )
    parser.set_defaults(
        packed_tf_flash_attention=None,
        selective_checkpoint_flash_attention=None,
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--generator-ckpt", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--quality-signature-path", type=str, default="")

    args = parser.parse_args()

    config = OmegaConf.load(args.config_path)
    default_config = OmegaConf.load("Wan21/configs/default_config.yaml")
    config = OmegaConf.merge(default_config, config)
    config.no_save = args.no_save or args.benchmark_core
    config.no_visualize = args.no_visualize or args.benchmark_core
    config.tf = args.tf
    config.sp_size = args.sp_size
    # get the filename of config_path
    config_name = os.path.basename(args.config_path).split(".")[0]
    config.config_name = config_name
    config.logdir = args.logdir
    config.wandb_save_dir = args.wandb_save_dir
    config.disable_wandb = args.disable_wandb
    config.max_steps = args.max_steps
    config.metrics_warmup_steps = args.metrics_warmup_steps
    config.metrics_active_steps = args.metrics_active_steps
    config.metrics_path = args.metrics_path
    config.benchmark_core = args.benchmark_core
    config.profile_phases = args.profile_phases
    config.nsight_capture_step = args.nsight_capture_step
    config.torch_profiler_path = args.torch_profiler_path
    config.benchmark_disable_prope = args.benchmark_disable_prope
    if args.packed_tf_flash_attention is not None:
        config.packed_tf_flash_attention = bool(
            args.packed_tf_flash_attention
        )
    if args.disable_gradient_checkpointing:
        config.gradient_checkpointing = False
    if args.gradient_checkpointing_interval is not None:
        config.gradient_checkpointing_interval = (
            args.gradient_checkpointing_interval
        )
    if args.selective_checkpoint_flash_attention is not None:
        config.selective_checkpoint_flash_attention = bool(
            args.selective_checkpoint_flash_attention
        )
    if args.benchmark_core:
        config.disable_wandb = True
    if args.seed is not None:
        config.seed = args.seed
    if args.generator_ckpt is not None:
        config.generator_ckpt = args.generator_ckpt
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.grad_accum_steps is not None:
        config.grad_accum_steps = args.grad_accum_steps
    config.quality_signature_path = args.quality_signature_path

    if config.max_steps < 0:
        raise ValueError(f"max_steps must be >= 0, got {config.max_steps}")
    if config.metrics_warmup_steps < 0 or config.metrics_active_steps < 0:
        raise ValueError("metrics warmup/active steps must be >= 0")
    if config.metrics_active_steps and not config.metrics_path:
        raise ValueError("--metrics-path is required when metrics are enabled")
    if config.metrics_path and config.metrics_active_steps < 1:
        raise ValueError("--metrics-active-steps must be >= 1 with --metrics-path")
    if config.metrics_path and config.max_steps < 1:
        raise ValueError("--max-steps must be >= 1 with --metrics-path")
    if config.profile_phases and not config.metrics_path:
        raise ValueError("--profile-phases requires --metrics-path")
    if config.nsight_capture_step < 0:
        raise ValueError("--nsight-capture-step must be >= 0")
    if (
        config.nsight_capture_step
        and config.max_steps
        and config.nsight_capture_step > config.max_steps
    ):
        raise ValueError("--nsight-capture-step must be <= --max-steps")
    if config.torch_profiler_path and not config.metrics_path:
        raise ValueError("--torch-profiler-path requires --metrics-path")
    if config.nsight_capture_step and config.torch_profiler_path:
        raise ValueError(
            "--nsight-capture-step cannot be combined with --torch-profiler-path"
        )
    if config.benchmark_disable_prope and not config.benchmark_core:
        raise ValueError("--benchmark-disable-prope requires --benchmark-core")
    if int(getattr(config, "gradient_checkpointing_interval", 1)) < 1:
        raise ValueError("--gradient-checkpointing-interval must be >= 1")
    if (
        bool(getattr(config, "selective_checkpoint_flash_attention", False))
        and not config.gradient_checkpointing
    ):
        raise ValueError(
            "--selective-checkpoint-flash-attention requires gradient checkpointing"
        )
    if (
        bool(getattr(config, "selective_checkpoint_flash_attention", False))
        # Stage 1 needs packed Flash instead of its unsupported FlexAttention
        # HOP; Stage 0 already calls the cacheable FlashAttention op directly.
        and config.trainer == "camera_diffusion"
        and not bool(getattr(config, "packed_tf_flash_attention", False))
    ):
        raise ValueError(
            "--selective-checkpoint-flash-attention requires "
            "--packed-tf-flash-attention"
        )
    required_steps = config.metrics_warmup_steps + config.metrics_active_steps
    if config.max_steps and required_steps > config.max_steps:
        raise ValueError(
            f"metrics need {required_steps} steps but max_steps={config.max_steps}"
        )

    # Check effective batch size >= 16
    total_gpus = int(os.environ.get("WORLD_SIZE", 1))
    sp_size = int(config.sp_size)
    local_batch_size = int(config.batch_size)
    grad_accum_steps = int(getattr(config, "grad_accum_steps", 1))
    if total_gpus < 1:
        raise ValueError(f"WORLD_SIZE must be >= 1, got {total_gpus}")
    if sp_size < 1 or total_gpus % sp_size != 0:
        raise ValueError(
            f"WORLD_SIZE={total_gpus} must be divisible by sp_size={sp_size}"
        )
    if local_batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {local_batch_size}")
    if grad_accum_steps < 1:
        raise ValueError(
            f"grad_accum_steps must be >= 1, got {grad_accum_steps}"
        )
    dp = total_gpus // sp_size
    effective_bsz = local_batch_size * dp * grad_accum_steps
    if int(os.environ.get("RANK", 0)) == 0:
        print(
            f"[BSZ Check] gpus={total_gpus}, sp={sp_size}, dp={dp}, "
            f"local_batch_size={local_batch_size}, grad_accum_steps={grad_accum_steps}, "
            f"effective_bsz={effective_bsz}"
        )
    if effective_bsz < 16:
        raise ValueError(
            f"effective_bsz={effective_bsz} < 16. With batch_size={local_batch_size}, "
            f"dp={dp}, set grad_accum_steps >= "
            f"{math.ceil(16 / (local_batch_size * dp))}"
        )

    if config.trainer == "diffusion":
        trainer = DiffusionTrainer(config)
    elif config.trainer == "bidirectional_diffusion":
        trainer = BidirectionalDiffusionTrainer(config)
    elif config.trainer == "ode":
        trainer = ODETrainer(config)
    elif config.trainer == "score_distillation":
        trainer = ScoreDistillationTrainer(config)
    elif config.trainer == "consistency_distillation":
        trainer = ConsistencyDistillationTrainer(config)
    elif config.trainer == "camera_diffusion":
        trainer = CameraDiffusionTrainer(config)
    elif config.trainer == "camera_bidirectional_diffusion":
        trainer = CameraBidirectionalDiffusionTrainer(config)
    elif config.trainer == "camera_ode":
        trainer = CameraODETrainer(config)
    elif config.trainer == "camera_consistency_distillation":
        trainer = CameraConsistencyDistillationTrainer(config)
    elif config.trainer == "camera_score_distillation":
        trainer = CameraScoreDistillationTrainer(config)
    else:
        raise ValueError(f"Unknown trainer: {config.trainer}")
    trainer.train()

    wandb.finish()


if __name__ == "__main__":
    main()
