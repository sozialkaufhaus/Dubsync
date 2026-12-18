"""Base interface for subtitle frame input sources."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseInput(ABC):
    """Abstract input source that feeds frames into a SubtitlePipeline."""

    @abstractmethod
    def run(self) -> None:
        """Start capturing and processing frames until interrupted."""
