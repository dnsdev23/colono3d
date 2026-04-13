# --------------------------------------------------------------
# colrecon_app.py
# --------------------------------------------------------------
# 3‑D colonoscopy reconstruction prototype
#   • video input → per‑frame depth (placeholder) → pose → point cloud
#   • UI built with Qt5 + VTK (QVTKRenderWindowInteractor)
# --------------------------------------------------------------

import sys
import os
import cv2
import numpy as np

# Qt5 ---------------------------------------------------------
from PyQt5 import QtCore, QtWidgets
# VTK ---------------------------------------------------------
from vtkmodules.vtkInteractionStyle import *
from vtkmodules.vtkRenderingCore import *
from vtkmodules.vtkFiltersSources import *
from vtkmodules.vtkCommonDataModel import *
from vtkmodules.vtkCommonCore import *
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

# Project‑specific imports – depth, tracking, quality gate, sub‑map manager, turning scorer
from colrecon.utils.depth import get_default_estimator
from colrecon.tracking.mock_backend import MockTrackerBackend
from colrecon.quality.gate import QualityGate
from colrecon.submaps.manager import SubmapManager
from colrecon.turning.scorer import TurningScorer

# --------------------------------------------------------------
# Helper – depth estimation (plug‑in architecture)
# --------------------------------------------------------------
# NOTE: The simple dummy depth function has been replaced by a mock depth
# estimator defined in ``colrecon.utils.depth``.  The estimator conforms to the
# abstract ``DepthEstimator`` interface and returns a synthetic depth map based
# on image brightness.  When a learned model becomes available you can swap the
# implementation without touching the UI code.


# --------------------------------------------------------------
# Helper – back‑project depth → 3‑D points (in camera frame)
# --------------------------------------------------------------
def backproject(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    depth – H×W array (in metres)
    K – 3×3 camera intrinsic matrix
    Returns N×3 array of 3‑D points (camera coordinates)
    """
    h, w = depth.shape
    i, j = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    z = depth.ravel()
    x = (j.ravel() - K[0, 2]) * z / K[0, 0]
    y = (i.ravel() - K[1, 2]) * z / K[1, 1]
    pts = np.vstack((x, y, z)).T
    return pts


# --------------------------------------------------------------
# Main Qt + VTK Application
# --------------------------------------------------------------
class ColonReconstructionApp(QtWidgets.QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Colonoscopy 3‑D Reconstruction")
        self.resize(1024, 768)

        # ------------------------------------------------------
        # Central widget – QVTKRenderWindowInteractor
        # ------------------------------------------------------
        self.frame = QtWidgets.QFrame()
        self.vl = QtWidgets.QVBoxLayout()
        self.vtkWidget = QVTKRenderWindowInteractor(self.frame)
        self.vl.addWidget(self.vtkWidget)
        self.frame.setLayout(self.vl)
        self.setCentralWidget(self.frame)

        # VTK renderer / render window
        self.renderer = vtkRenderer()
        self.vtkWidget.GetRenderWindow().AddRenderer(self.renderer)

        # ------------------------------------------------------
        # Toolbar actions
        # ------------------------------------------------------
        toolbar = self.addToolBar("Controls")

        self.openAct = QtWidgets.QAction("Open Video", self)
        self.openAct.triggered.connect(self.choose_video)
        toolbar.addAction(self.openAct)

        self.startAct = QtWidgets.QAction("Start Reconstruction", self)
        self.startAct.triggered.connect(self.start_reconstruction)
        toolbar.addAction(self.startAct)

        self.pauseAct = QtWidgets.QAction("Pause", self)
        self.pauseAct.triggered.connect(self.toggle_pause)
        toolbar.addAction(self.pauseAct)

        # ------------------------------------------------------
        # Internal state
        # ------------------------------------------------------
        self.video_path = None
        self.cap = None
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.process_next_frame)
        self.is_paused = False

        # Dummy intrinsic matrix (you can replace with calibrated values)
        fx = fy = 525.0
        cx = 319.5
        cy = 239.5
        self.K = np.array([[fx, 0, cx],
                           [0, fy, cy],
                           [0,  0,  1]], dtype=np.float32)

        # Accumulated point cloud (VTK structures)
        self.vtk_points = vtkPoints()
        self.vtk_vertices = vtkVertexGlyphFilter()
        self.vtk_poly = vtkPolyData()
        self.mapper = vtkPolyDataMapper()
        self.actor = vtkActor()

        self.setup_vtk_actor()

        # ------------------------------------------------------
        # Processing components (depth, tracking, quality gate, etc.)
        # ------------------------------------------------------
        self.depth_estimator = get_default_estimator()
        self.tracker = MockTrackerBackend()
        self.quality_gate = QualityGate(max_blur_score=100.0, max_specular_ratio=0.1, max_contact_ratio=0.8)
        self.submap_manager = SubmapManager(min_submap_frames=10, max_consecutive_rejected=10)
        self.turning_scorer = TurningScorer(window_size=30, angle_thresh=0.5, progress_thresh=0.02)
        self.frame_counter = 0

    # ------------------------------------------------------
    # UI helpers
    # ------------------------------------------------------
    def choose_video(self):
        """Open file dialog → select a colonoscopy video."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select colonoscopy video", "", "Video Files (*.mp4 *.avi *.mov)"
        )
        if path:
            self.video_path = path
            QtWidgets.QMessageBox.information(self,
                "Video selected", f"Video: {os.path.basename(path)}")

    def start_reconstruction(self):
        """Initialize capture and start the Qt timer."""
        if not self.video_path:
            QtWidgets.QMessageBox.warning(self,
                "No video", "Please open a video first.")
            return

        if self.cap is not None:
            self.cap.release()

        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            QtWidgets.QMessageBox.critical(self,
                "Error", f"Cannot open video: {self.video_path}")
            return

        # Reset point‑cloud container
        self.vtk_points.Reset()
        self.build_vtk_actor()
        self.renderer.RemoveAllViewProps()
        self.renderer.AddActor(self.actor)

        # Start timer → ~30 fps (you can tune the interval)
        self.timer.start(30)
        self.is_paused = False
        self.pauseAct.setText("Pause")
        # Reset processing components for a fresh run
        self.tracker.initialize()
        self.submap_manager.start_new(frame_id=0)
        self.turning_scorer = TurningScorer(window_size=30, angle_thresh=0.5, progress_thresh=0.02)
        self.frame_counter = 0

    def toggle_pause(self):
        if not self.timer.isActive():
            return
        if self.is_paused:
            self.timer.start()
            self.pauseAct.setText("Pause")
        else:
            self.timer.stop()
            self.pauseAct.setText("Resume")
        self.is_paused = not self.is_paused

    # ------------------------------------------------------
    # VTK point‑cloud plumbing
    # ------------------------------------------------------
    def setup_vtk_actor(self):
        """Create the VTK pipeline that will render a growing point cloud."""
        self.vtk_poly.SetPoints(self.vtk_points)

        # The VertexGlyphFilter turns every point into a renderable glyph
        self.vtk_vertices.SetInputData(self.vtk_poly)
        self.vtk_vertices.Update()

        self.mapper.SetInputConnection(self.vtk_vertices.GetOutputPort())
        self.actor.SetMapper(self.mapper)
        self.actor.GetProperty().SetPointSize(2)   # size of each point
        self.actor.GetProperty().SetColor(1, 0, 0) # red points

    def build_vtk_actor(self):
        """(re)build poly‑data after we have added points."""
        self.vtk_poly.SetPoints(self.vtk_points)
        self.vtk_vertices.SetInputData(self.vtk_poly)
        self.vtk_vertices.Update()
        self.mapper.SetInputConnection(self.vtk_vertices.GetOutputPort())

    # ------------------------------------------------------
    # Frame‑by‑frame processing
    # ------------------------------------------------------
    def process_next_frame(self):
        """Called by the Qt timer – reads one frame, makes a depth map,
        back‑projects, updates the VTK point cloud."""
        if self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            # End of video – stop timer, release resources
            self.timer.stop()
            self.cap.release()
            # Finalise sub‑map manager and turning scorer
            self.submap_manager.finalize(self.frame_counter)
            final_score, final_label = self.turning_scorer.compute()
            submap_count = len(self.submap_manager.get_submaps())
            # Export accumulated point cloud to a PLY file (optional)
        try:
            import os
            output_dir = os.path.join(os.path.dirname(self.video_path), "output")
            os.makedirs(output_dir, exist_ok=True)
            ply_path = os.path.join(output_dir, "pointcloud.ply")
            from vtkmodules.vtkIOPLY import vtkPLYWriter
            poly = vtkPolyData()
            poly.SetPoints(self.vtk_points)
            writer = vtkPLYWriter()
            writer.SetFileName(ply_path)
            writer.SetInputData(poly)
            writer.Write()
            export_msg = f"\nPoint cloud saved to {ply_path}"
        except Exception as e:
            export_msg = f"\nFailed to export point cloud: {e}"
        QtWidgets.QMessageBox.information(self,
                "Done",
                f"Reconstruction finished.\nTurning score: {final_score:.3f} ({final_label})\nSub‑maps created: {submap_count}{export_msg}")
        return

        # ------------------------------------------------------------------
        # 1️⃣  Pre‑process (you can plug in the real preprocessing chain)
        # ------------------------------------------------------------------
        # For the demo we just convert to RGB (OpenCV reads BGR)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ------------------------------------------------------------------
        # 2️⃣  Depth estimation (using the depth estimator instance)
        # ------------------------------------------------------------------
        depth, depth_meta = self.depth_estimator.predict(rgb)  # shape H×W, metres

        # ------------------------------------------------------------------
        # 3️⃣  Camera pose – obtained from the mock tracker backend.
        #     In a production system this would call a SLAM/VO library.
        # ------------------------------------------------------------------
        pose, confidence = self.tracker.process_frame(rgb, self.frame_counter)

        # ------------------------------------------------------------------
        # 4️⃣  Back‑project depth → 3‑D points (camera frame)
        # ------------------------------------------------------------------
        pts_cam = backproject(depth, self.K)   # N×3

        # ------------------------------------------------------------------
        # 5️⃣  Transform points to world coordinates using the pose obtained from the tracker
        # ------------------------------------------------------------------
        num_pts = pts_cam.shape[0]
        hom = np.hstack((pts_cam, np.ones((num_pts, 1), dtype=np.float32)))
        pts_world = (pose @ hom.T).T[:, :3]

        # ------------------------------------------------------------------
        # 6️⃣  Evaluate quality gate and decide whether to keep points
        # ------------------------------------------------------------------
        decision = self.quality_gate.evaluate(rgb)
        if decision.accepted:
            # Add accepted points to the VTK visualisation
            for p in pts_world:
                self.vtk_points.InsertNextPoint(p.tolist())
            # Force VTK to rebuild its internal structures after inserting points
            self.build_vtk_actor()
        # ------------------------------------------------------------------
        # 7️⃣  Update sub‑map manager and turning scorer (always called, even for rejected frames)
        # ------------------------------------------------------------------
        for p in pts_world:
            self.submap_manager.add_point(p.tolist(), decision.accepted, self.frame_counter)
        self.turning_scorer.add_pose(pose, decision.accepted)
        # (optional) log turning score for debugging – uncomment if needed
        # score, label = self.turning_scorer.compute()
        # print(f"Frame {self.frame_counter}: turn_score={score:.3f}, label={label}")

        # ------------------------------------------------------------------
        # 8️⃣  Render update (always performed)
        # ------------------------------------------------------------------
        self.renderer.ResetCameraClippingRange()
        self.vtkWidget.GetRenderWindow().Render()
        # Increment frame counter
        self.frame_counter += 1

    # ------------------------------------------------------
    # Clean‑up
    # ------------------------------------------------------
    def closeEvent(self, ev):
        """Qt window close – make sure we stop the timer & release video."""
        if self.timer.isActive():
            self.timer.stop()
        if self.cap is not None:
            self.cap.release()
        super().closeEvent(ev)


# --------------------------------------------------------------
# Entry point
# --------------------------------------------------------------
def main():
    app = QtWidgets.QApplication(sys.argv)
    window = ColonReconstructionApp()
    window.show()
    # Must initialise the QVTK widget **after** the Qt window is visible
    window.vtkWidget.Initialize()
    window.vtkWidget.Start()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
