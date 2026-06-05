"""Stub for SSD MobileNet training when tf-models-official is unavailable."""


class ExponentialMovingAverage:
    """Passthrough wrapper; EMA is disabled in our pipeline.config."""

    def __init__(self, optimizer, **kwargs):
        self._optimizer = optimizer

    def __getattr__(self, name):
        return getattr(self._optimizer, name)
