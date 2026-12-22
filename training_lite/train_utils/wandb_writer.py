# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import atexit
import logging
import os
from typing import Any, Dict, Optional, Union

import torch

from .distributed import get_machine_local_and_dist_rank

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    logging.warning("wandb not available. Install with: pip install wandb")


class WandBLogger:
    """A wrapper around Weights & Biases with distributed training support.

    This logger only writes from rank 0 in distributed settings to avoid conflicts.
    Automatically handles cleanup on exit.
    """

    def __init__(
        self,
        project: str,
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        tags: Optional[list] = None,
        notes: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize WandB logger.

        Args:
            project: WandB project name
            name: Run name (optional)
            config: Configuration dictionary to log
            tags: List of tags for the run
            notes: Notes for the run
            **kwargs: Additional arguments passed to wandb.init
        """
        self._run = None
        _, self._rank = get_machine_local_and_dist_rank()

        if not WANDB_AVAILABLE:
            logging.warning("WandB not available. Logging will be disabled.")
            return

        if self._rank == 0:
            logging.info(f"Initializing WandB logging for project: {project}")
            try:
                # Convert OmegaConf types to regular Python types
                try:
                    from omegaconf import OmegaConf

                    # Convert config from DictConfig to regular dict
                    if config is not None and hasattr(config, '_content'):
                        config = OmegaConf.to_container(config, resolve=True)

                    # Convert tags from ListConfig to regular list
                    if tags is not None and hasattr(tags, '_content'):
                        tags = OmegaConf.to_container(tags, resolve=True)
                except ImportError:
                    # OmegaConf not available, assume regular types
                    pass

                self._run = wandb.init(
                    project=project,
                    name=name,
                    config=config,
                    tags=tags,
                    notes=notes,
                    **kwargs
                )
                logging.info(f"WandB initialized successfully!")
            except Exception as e:
                logging.warning(f"Failed to initialize WandB: {e}")
                logging.info("WandB logging will be disabled for this run.")
                self._run = None
        else:
            logging.debug(
                f"Not logging on this process because rank {self._rank} != 0"
            )

        atexit.register(self.close)

    @property
    def run(self):
        """Get the underlying wandb run instance."""
        return self._run

    def update_config(self, config: Dict[str, Any]) -> None:
        """Update the run configuration."""
        if self._run:
            self._run.config.update(config)

    def close(self) -> None:
        """Close wandb run and finish logging."""
        if self._run:
            self._run.finish()
            self._run = None

    def log_dict(self, payload: Dict[str, Any], step: int) -> None:
        """Log multiple values to WandB.

        Args:
            payload: Dictionary mapping keys to values
            step: Step value to record
        """
        if not self._run:
            return

        # Add step to the payload
        log_data = dict(payload)
        log_data["step"] = step
        self._run.log(log_data, step=step)

    def log(self, name: str, data: Any, step: int) -> None:
        """Log scalar data to WandB.

        Args:
            name: Metric name
            data: Scalar data to log (float/int/Tensor)
            step: Step value to record
        """
        if not self._run:
            return

        # Convert tensor to scalar if necessary
        if isinstance(data, torch.Tensor):
            data = data.item() if data.numel() == 1 else data.detach().cpu().numpy()

        self._run.log({name: data, "step": step}, step=step)

    def log_visuals(
        self,
        name: str,
        data: Union[torch.Tensor, Any],
        step: int,
        fps: int = 4
    ) -> None:
        """Log image or video data to WandB.

        Args:
            name: Tag name for the visual
            data: Image tensor (3D) or video tensor (5D)
            step: Step value to record
            fps: Frames per second for video data (not used for images)

        Raises:
            ValueError: If data dimensions are not supported (must be 3D or 5D)
        """
        if not self._run:
            return

        # Convert tensor to numpy if necessary
        if isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()

        if data.ndim == 3:
            # For images: (C, H, W) -> (H, W, C)
            if data.shape[0] in [1, 3, 4]:  # Likely channel-first
                data = data.transpose(1, 2, 0)
            self._run.log({name: wandb.Image(data), "step": step}, step=step)
        elif data.ndim == 5:
            # For videos: (B, C, T, H, W) -> log as multiple images or video
            # WandB doesn't have native video support, so we'll log as images
            batch_size = data.shape[0]
            for b in range(min(batch_size, 4)):  # Log up to 4 videos from batch
                video = data[b]  # (C, T, H, W)
                frames = []
                for t in range(video.shape[1]):
                    frame = video[:, t, :, :]  # (C, H, W)
                    if frame.shape[0] in [1, 3, 4]:  # Channel-first
                        frame = frame.transpose(1, 2, 0)
                    frames.append(wandb.Image(frame))
                self._run.log({f"{name}_batch_{b}": frames, "step": step}, step=step)
        else:
            raise ValueError(
                f"Unsupported data dimensions: {data.ndim}. "
                "Expected 3D for images or 5D for videos."
            )
