"""Display rectification from the four ArUco fiducials in the display corners."""

import cv2
import numpy as np

from hmi_testbench.spec import FRAME_SIZE, LAYOUT, MARKER_DICT, DisplayLayout


class Rectifier:
    """Maps a camera frame back into display pixel coordinates.

    Every detected marker contributes its four corners, the homography is fitted
    with RANSAC over all of them (at least 3 markers). The camera is rigidly
    mounted, so the estimates of the first ``lock_after`` good frames are averaged
    and then frozen: re-fitting every frame would jitter the warp by sub-pixel
    amounts and make downstream detectors flicker. Frames without markers (e.g.
    during the sync flash) use the current estimate.
    """

    def __init__(
        self,
        layout: DisplayLayout = LAYOUT,
        size: tuple[int, int] = FRAME_SIZE,
        min_markers: int = 3,
        lock_after: int = 10,
    ):
        self._detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(MARKER_DICT), cv2.aruco.DetectorParameters()
        )
        self._targets = layout.marker_corners()
        self._size = size
        self._min_markers = min_markers
        self._lock_after = lock_after
        self._estimates: list[np.ndarray] = []
        self.homography: np.ndarray | None = None

    @property
    def detections(self) -> int:
        return len(self._estimates)

    def estimate(self, frame: np.ndarray) -> np.ndarray | None:
        """Camera -> display homography from this frame alone, or None."""
        corners, ids, _ = self._detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if ids is None:
            return None
        found = [(c.reshape(4, 2), self._targets[i]) for c, i in zip(corners, ids.ravel()) if i in self._targets]
        if len(found) < self._min_markers:
            return None
        src = np.concatenate([c for c, _ in found])
        dst = np.concatenate([t for _, t in found])
        homography, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        return homography

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        if len(self._estimates) < self._lock_after:
            homography = self.estimate(frame)
            if homography is not None:
                self._estimates.append(homography / homography[2, 2])
                self.homography = np.mean(self._estimates, axis=0)
        if self.homography is None:
            return frame
        return cv2.warpPerspective(frame, self.homography, self._size, flags=cv2.INTER_LINEAR)
