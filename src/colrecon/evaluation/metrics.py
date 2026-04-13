"""Metrics computation for ColRecon evaluation.

This module provides functions to compute various metrics for evaluating
the quality of 3D reconstructions and turning point detection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple
from pathlib import Path
import json

from colrecon.types.records import ProcessingResult, TurningRecord
from colrecon.fusion.point_cloud import PointCloud


def compute_reconstruction_metrics(point_clouds: List[PointCloud]) -> Dict[str, Any]:
    """Compute comprehensive metrics for 3D reconstruction quality.
    
    Parameters
    ----------
    point_clouds : List[PointCloud]
        List of point clouds (one per submap + final reconstruction)
        
    Returns
    -------
    Dict[str, Any]
        Dictionary containing various reconstruction metrics
    """
    metrics = {}
    
    if not point_clouds:
        return metrics
    
    # Basic statistics
    total_points = sum(pc.num_points for pc in point_clouds)
    metrics["total_points"] = total_points
    metrics["num_point_clouds"] = len(point_clouds)
    metrics["avg_points_per_cloud"] = total_points / len(point_clouds)
    
    # Analyze point density and spacing
    all_densities = []
    all_spacings = []
    
    for pc in point_clouds:
        if pc.num_points > 0:
            density_stats = pc.get_density_stats()
            all_densities.append(density_stats["density"])
            all_spacings.append(density_stats["avg_spacing"])
    
    if all_densities:
        metrics["avg_density"] = np.mean(all_densities)
        metrics["std_density"] = np.std(all_densities)
        metrics["min_density"] = np.min(all_densities)
        metrics["max_density"] = np.max(all_densities)
    
    if all_spacings:
        metrics["avg_spacing_m"] = np.mean(all_spacings)
        metrics["std_spacing_m"] = np.std(all_spacings)
        metrics["min_spacing_m"] = np.min(all_spacings)
        metrics["max_spacing_m"] = np.max(all_spacings)
    
    # Coverage analysis (bounding box volume)
    bbox_volumes = []
    for pc in point_clouds:
        if pc.num_points > 0:
            density_stats = pc.get_density_stats()
            bbox_volumes.append(density_stats["bbox_volume"])
    
    if bbox_volumes:
        metrics["total_bbox_volume_m3"] = sum(bbox_volumes)
        metrics["avg_bbox_volume_m3"] = np.mean(bbox_volumes)
    
    # Point cloud quality metrics
    valid_clouds = [pc for pc in point_clouds if pc.num_points > 100]  # Minimum threshold
    metrics["valid_cloud_ratio"] = len(valid_clouds) / len(point_clouds)
    
    return metrics


def compute_turning_metrics(turning_records: List[TurningRecord], 
                          ground_truth: List[Tuple[int, str]] = None) -> Dict[str, Any]:
    """Compute metrics for turning point detection performance.
    
    Parameters
    ----------
    turning_records : List[TurningRecord]
        List of turning detection results
    ground_truth : List[Tuple[int, str]], optional
        Ground truth labels as (frame_idx, label) pairs
        
    Returns
    -------
    Dict[str, Any]
        Dictionary containing turning detection metrics
    """
    if not turning_records:
        return {}
    
    metrics = {}
    
    # Basic statistics
    scores = [record.turning_score for record in turning_records]
    metrics["avg_turning_score"] = np.mean(scores)
    metrics["std_turning_score"] = np.std(scores)
    metrics["max_turning_score"] = np.max(scores)
    metrics["min_turning_score"] = np.min(scores)
    
    # Label distribution
    labels = [record.event_label for record in turning_records]
    label_counts = pd.Series(labels).value_counts()
    metrics["label_distribution"] = label_counts.to_dict()
    
    # Event frequency
    turning_events = [label for label in labels if label == "turning"]
    approaching_events = [label for label in labels if label == "approaching"]
    
    metrics["total_turning_events"] = len(turning_events)
    metrics["total_approaching_events"] = len(approaching_events)
    metrics["turning_event_rate"] = len(turning_events) / len(turning_records)
    metrics["approaching_event_rate"] = len(approaching_events) / len(turning_records)
    
    # Score analysis by event type
    turning_scores = [record.turning_score for record in turning_records if record.event_label == "turning"]
    approaching_scores = [record.turning_score for record in turning_records if record.event_label == "approaching"]
    none_scores = [record.turning_score for record in turning_records if record.event_label == "none"]
    
    if turning_scores:
        metrics["turning_scores_mean"] = np.mean(turning_scores)
        metrics["turning_scores_std"] = np.std(turning_scores)
    
    if approaching_scores:
        metrics["approaching_scores_mean"] = np.mean(approaching_scores)
        metrics["approaching_scores_std"] = np.std(approaching_scores)
    
    if none_scores:
        metrics["none_scores_mean"] = np.mean(none_scores)
        metrics["none_scores_std"] = np.std(none_scores)
    
    # Ground truth comparison (if available)
    if ground_truth:
        precision, recall, f1 = _compute_classification_metrics(turning_records, ground_truth)
        metrics["precision"] = precision
        metrics["recall"] = recall
        metrics["f1_score"] = f1
    
    return metrics


def _compute_classification_metrics(predicted_records: List[TurningRecord], 
                                  ground_truth: List[Tuple[int, str]]) -> Tuple[float, float, float]:
    """Compute precision, recall, and F1 score for turning detection.
    
    Parameters
    ----------
    predicted_records : List[TurningRecord]
        Predicted turning events
    ground_truth : List[Tuple[int, str]]
        Ground truth events as (frame_idx, label) pairs
        
    Returns
    -------
    Tuple[float, float, float]
        Precision, recall, and F1 score
    """
    # Create sets for easier comparison
    predicted_frames = set()
    ground_truth_frames = set()
    
    # Map frame indices to predicted labels (use highest scoring prediction)
    frame_to_pred = {}
    for record in predicted_records:
        frame_idx = record.frame_id
        if frame_idx not in frame_to_pred or record.turning_score > frame_to_pred[frame_idx][1]:
            frame_to_pred[frame_idx] = (record.event_label, record.turning_score)
    
    # Collect positive predictions (turning or approaching)
    pred_positive = set()
    for frame_idx, (label, score) in frame_to_pred.items():
        if label in ["turning", "approaching"]:
            pred_positive.add(frame_idx)
    
    # Collect ground truth positives
    gt_positive = set(frame_idx for frame_idx, label in ground_truth if label in ["turning", "approaching"])
    
    # Compute intersection
    true_positives = len(pred_positive.intersection(gt_positive))
    
    # Compute precision and recall
    precision = true_positives / len(pred_positive) if pred_positive else 0.0
    recall = true_positives / len(gt_positive) if gt_positive else 0.0
    
    # Compute F1 score
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return precision, recall, f1


def evaluate_processing_result(result: ProcessingResult) -> Dict[str, Any]:
    """Compute comprehensive evaluation metrics from a processing result.
    
    Parameters
    ----------
    result : ProcessingResult
        Complete processing result from the pipeline
        
    Returns
    -------
    Dict[str, Any]
        Comprehensive evaluation metrics
    """
    metrics = {}
    
    # Frame processing metrics
    metrics["frame_processing"] = {
        "total_frames": result.total_frames,
        "accepted_frames": result.accepted_frames,
        "rejected_frames": result.total_frames - result.accepted_frames,
        "acceptance_rate": result.accepted_frames / result.total_frames if result.total_frames > 0 else 0.0,
        "tracking_uptime": result.tracking_uptime_ratio,
    }
    
    # Reconstruction metrics
    metrics["reconstruction"] = {
        "num_submaps": result.num_submaps,
        "total_points": result.total_points,
        "avg_points_per_submap": result.total_points / result.num_submaps if result.num_submaps > 0 else 0,
    }
    
    # Turning detection metrics
    metrics["turning_detection"] = {
        "average_score": result.average_turning_score,
        "final_label": result.final_turning_label,
    }
    
    # Performance metrics
    metrics["performance"] = {
        "processing_efficiency": result.accepted_frames / result.total_frames if result.total_frames > 0 else 0.0,
        "point_generation_rate": result.total_points / result.total_frames if result.total_frames > 0 else 0.0,
    }
    
    return metrics


def save_evaluation_metrics(metrics: Dict[str, Any], output_path: Path) -> None:
    """Save evaluation metrics to JSON file.
    
    Parameters
    ----------
    metrics : Dict[str, Any]
        Evaluation metrics to save
    output_path : Path
        Path to save the metrics file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)


def load_evaluation_metrics(input_path: Path) -> Dict[str, Any]:
    """Load evaluation metrics from JSON file.
    
    Parameters
    ----------
    input_path : Path
        Path to load metrics from
        
    Returns
    -------
    Dict[str, Any]
        Loaded evaluation metrics
    """
    with open(input_path, 'r') as f:
        return json.load(f)