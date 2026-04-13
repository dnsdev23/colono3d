"""Tests for sub‑map management logic."""

from colrecon.submaps.manager import SubmapManager

def test_submap_creation_and_split_on_rejection():
    manager = SubmapManager(min_submap_frames=2, max_consecutive_rejected=3)
    # Start first sub‑map at frame 0
    manager.start_new(frame_id=0)
    # Add two accepted points – sub‑map stays active
    manager.add_point((0, 0, 0), accepted=True, frame_id=0)
    manager.add_point((1, 0, 0), accepted=True, frame_id=1)
    # Add three rejected points – should trigger a split
    manager.add_point((2, 0, 0), accepted=False, frame_id=2)
    manager.add_point((3, 0, 0), accepted=False, frame_id=3)
    manager.add_point((4, 0, 0), accepted=False, frame_id=4)
    # At this point a new sub‑map should have been started (frame 4)
    submaps = manager.get_submaps()
    assert len(submaps) == 1  # first sub‑map is closed
    first = submaps[0]
    assert first.num_frames == 5  # 2 accepted + 3 rejected
    assert first.status == "completed"
    # The active sub‑map now contains the point added at frame 4 (rejected but part of new sub‑map)
    assert manager.current is not None
    assert manager.current.start_frame == 4
    # Finalise to close the active sub‑map
    manager.finalize(last_frame=5)
    assert len(manager.submaps) == 2
    second = manager.submaps[1]
    # The second sub‑map only has the single rejected point from frame 4
    assert second.num_frames == 1
    assert second.status == "failed"
