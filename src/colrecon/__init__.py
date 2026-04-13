"""ColRecon - Colonoscopy Reconstruction System

A minimal viable colonoscopy reconstruction system that can track camera motion,
reconstruct local dense patches, survive tracking loss with submaps, and flag
turning/difficult regions.
"""

__version__ = "0.1.0"

# Main components
from colrecon.types.models import CaseConfig, ProcessingStats
from colrecon.types.records import ProcessingResult
from colrecon.pipeline.run_case import process_case

__all__ = [
    "__version__",
    "CaseConfig",
    "ProcessingStats",
    "ProcessingResult",
    "process_case",
]