from __future__ import annotations

import numpy as np
import rclpy
from rclpy.node import Node
from vision_msgs.msg import Detection3D, Detection3DArray


def _bev_box(det: Detection3D) -> np.ndarray:
    cx, cy = det.bbox.center.position.x, det.bbox.center.position.y
    hl, hw = det.bbox.size.x * 0.5, det.bbox.size.y * 0.5
    return np.array([cx - hl, cy - hw, cx + hl, cy + hw], dtype=np.float32)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (
        (a[2] - a[0]) * (a[3] - a[1])
        + (b[2] - b[0]) * (b[3] - b[1])
        - inter
    )
    return float(inter / union) if union > 0 else 0.0


def _iou_matrix(
    track_dets: list[Detection3D], new_dets: list[Detection3D]
) -> np.ndarray:
    ta = [_bev_box(d) for d in track_dets]
    db = [_bev_box(d) for d in new_dets]
    return np.array([[_iou(a, b) for b in db] for a in ta], dtype=np.float32)


class _Track:
    _next_id = 1

    def __init__(self, det: Detection3D) -> None:
        self.id = _Track._next_id
        _Track._next_id += 1
        self.det = det
        self.hits = 1
        self.misses = 0
        self.active = False


class DetectionSmootherNode(Node):
    def __init__(self) -> None:
        super().__init__("detection_smoother_node")

        self.declare_parameter("smoother.enabled", True)
        self.declare_parameter("smoother.min_hits", 2)
        self.declare_parameter("smoother.max_misses", 3)
        self.declare_parameter("smoother.iou_threshold", 0.15)

        self._enabled = bool(self.get_parameter("smoother.enabled").value)
        self._min_hits = int(self.get_parameter("smoother.min_hits").value)
        self._max_misses = int(self.get_parameter("smoother.max_misses").value)
        self._iou_thr = float(self.get_parameter("smoother.iou_threshold").value)
        self._tracks: list[_Track] = []

        self._sub = self.create_subscription(
            Detection3DArray, "/pointpillar/detections", self._callback, 10
        )
        self._pub = self.create_publisher(
            Detection3DArray, "/pointpillar/detections/smoothed", 10
        )
        self.get_logger().info(
            f"Smoother ready (min_hits={self._min_hits},"
            f" max_misses={self._max_misses})"
        )

    def _callback(self, msg: Detection3DArray) -> None:
        if not self._enabled:
            self._pub.publish(msg)
            return

        new_dets = list(msg.detections)
        matched_t: set[int] = set()
        matched_d: set[int] = set()

        if self._tracks and new_dets:
            mat = _iou_matrix([t.det for t in self._tracks], new_dets)
            while mat.max() >= self._iou_thr:
                ti, di = np.unravel_index(mat.argmax(), mat.shape)
                t = self._tracks[ti]
                t.det = new_dets[di]
                t.hits += 1
                t.misses = 0
                if t.hits >= self._min_hits:
                    t.active = True
                matched_t.add(int(ti))
                matched_d.add(int(di))
                mat[ti, :] = -1
                mat[:, di] = -1

        for ti, t in enumerate(self._tracks):
            if ti not in matched_t:
                t.misses += 1
                t.hits = 0
                t.active = False

        for di, det in enumerate(new_dets):
            if di not in matched_d:
                self._tracks.append(_Track(det))

        self._tracks = [t for t in self._tracks if t.misses <= self._max_misses]

        out = Detection3DArray()
        out.header = msg.header
        out.detections = [t.det for t in self._tracks if t.active]
        self._pub.publish(out)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = DetectionSmootherNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
