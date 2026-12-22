# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
from typing import Any, Dict, List, Optional, Union

import torch
from hydra.utils import instantiate
from .distributed import get_machine_local_and_dist_rank


class MultiLogger:
    """A logger that can handle multiple logging backends simultaneously."""

    def __init__(self, loggers: List[Any], **kwargs) -> None:
        # Instantiate loggers if they are configs
        instantiated_loggers = []
        for logger in loggers:
            if logger is None:
                continue
            if hasattr(logger, '_target_'):
                instantiated_logger = instantiate(logger, _recursive_=False)
                instantiated_loggers.append(instantiated_logger)
            else:
                instantiated_loggers.append(logger)

        self.loggers = instantiated_loggers
        _, self._rank = get_machine_local_and_dist_rank()

        if self._rank == 0:
            logger_names = [type(logger).__name__ for logger in self.loggers]
            logging.info(f"Initialized MultiLogger with: {logger_names}")

    def close(self) -> None:
        for logger in self.loggers:
            if hasattr(logger, 'close'):
                logger.close()

    def log_dict(self, payload: Dict[str, Any], step: int) -> None:
        for logger in self.loggers:
            if hasattr(logger, 'log_dict'):
                logger.log_dict(payload, step)

    def log(self, name: str, data: Any, step: int) -> None:
        for logger in self.loggers:
            if hasattr(logger, 'log'):
                logger.log(name, data, step)

    def log_visuals(self, name: str, data: Union[torch.Tensor, Any], step: int, fps: int = 4) -> None:
        for logger in self.loggers:
            if hasattr(logger, 'log_visuals'):
                logger.log_visuals(name, data, step, fps)

    @property
    def path(self) -> Optional[str]:
        for logger in self.loggers:
            if hasattr(logger, 'path'):
                return logger.path
        return None

    @property
    def writer(self) -> Optional[Any]:
        for logger in self.loggers:
            if hasattr(logger, 'writer'):
                return logger.writer
        return None
