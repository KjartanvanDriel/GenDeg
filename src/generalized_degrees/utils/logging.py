"""Logging utilities for the temporal patterns project.

This module provides a simple interface for logging that works with Hydra's
job logging configuration. Hydra automatically sets up console and file
handlers when running pipelines.

Usage:
    from generalized_degrees.utils.logging import get_logger

    logger = get_logger(__name__)
    logger.info("Processing started")
"""

import logging


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance.

    When running under Hydra, this logger will automatically use Hydra's
    configured handlers (console + file). Outside Hydra, it uses Python's
    default logging configuration.

    Args:
        name: Logger name, typically __name__ of the calling module.

    Returns:
        Configured logger instance.
    """
    return logging.getLogger(name)
