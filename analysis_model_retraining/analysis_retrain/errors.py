"""Failures that must stop the pipeline before a model is trained or quoted."""


class PipelineStop(RuntimeError):
    """A required audit failed. The command must exit non-zero and write no claim."""

    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report
