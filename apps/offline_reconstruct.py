"""Offline colonoscopy reconstruction CLI application."""

import click
import yaml
import logging
import time
from pathlib import Path
from typing import Optional

from colrecon.utils.config import load_config
from colrecon.utils.logging import setup_logging
from colrecon.pipeline.run_case import process_case


@click.command()
@click.option(
    "--config",
    "-c",
    required=True,
    type=click.Path(exists=True),
    help="Path to configuration YAML file"
)
@click.option(
    "--video",
    "-v",
    required=True,
    type=click.Path(exists=True),
    help="Path to input colonoscopy video file"
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    help="Output directory (overrides config)"
)
@click.option(
    "--case-id",
    type=str,
    help="Case ID (overrides config)"
)
@click.option(
    "--log-level",
    default="INFO",
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"]),
    help="Logging level"
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Print processing plan without executing"
)
def main(
    config: str,
    video: str,
    output: Optional[str],
    case_id: Optional[str],
    log_level: str,
    dry_run: bool
):
    """Process a colonoscopy video through the reconstruction pipeline."""
    
    # Setup logging
    setup_logging(log_level)
    logger = logging.getLogger(__name__)
    
    # Load configuration
    cfg = load_config(config)
    logger.info(f"Loaded configuration from {config}")
    
    # Override CLI parameters
    if output:
        cfg.output_dir = output
    if case_id:
        cfg.case_id = case_id
    if video:
        cfg.video_path = video
    
    # Validate configuration
    if not Path(cfg.video_path).exists():
        raise FileNotFoundError(f"Video file not found: {cfg.video_path}")
    
    # Create output directory
    output_path = Path(cfg.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Processing case: {cfg.case_id}")
    logger.info(f"Video: {cfg.video_path}")
    logger.info(f"Output: {output_path}")
    
    if dry_run:
        logger.info("Dry run - would process the following steps:")
        logger.info("1. Extract video frames")
        logger.info("2. Preprocess and quality gate")
        logger.info("3. Depth estimation")
        logger.info("4. Pose tracking")
        logger.info("5. Submap management")
        logger.info("6. Point cloud reconstruction")
        logger.info("7. Turning point detection")
        logger.info("8. Export results")
        return
    
    # Process the case
    start_time = time.time()
    try:
        results = process_case(cfg)
        processing_time = time.time() - start_time
        
        logger.info(f"Processing completed in {processing_time:.2f} seconds")
        logger.info(f"Results saved to: {output_path}")
        
        # Print summary
        accepted_ratio = results.accepted_frames / results.total_frames if results.total_frames > 0 else 0
        logger.info(f"Summary:")
        logger.info(f"  Total frames: {results.total_frames}")
        logger.info(f"  Accepted frames: {results.accepted_frames} ({accepted_ratio:.1%})")
        logger.info(f"  Tracking uptime: {results.tracking_uptime_ratio:.1%}")
        logger.info(f"  Submaps created: {results.num_submaps}")
        logger.info(f"  Total points: {results.total_points}")
        logger.info(f"  Average turning score: {results.average_turning_score:.3f}")
        
    except Exception as e:
        logger.error(f"Processing failed: {e}")
        raise


if __name__ == "__main__":
    main()