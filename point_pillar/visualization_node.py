from __future__ import annotations

import math

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, Vector3
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import ColorRGBA, Float32MultiArray
from visualization_msgs.msg import Marker, MarkerArray

from point_pillar.constants import BGR_COLORS, LABEL2CLASS, RVIZ_COLORS

BOX_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def _bev_corners(box7: np.ndarray) -> np.ndarray:
    cx, cy, _, l, w, _, yaw = box7
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    c = np.array(
        [[-l / 2, -w / 2], [-l / 2, w / 2], [l / 2, w / 2], [l / 2, -w / 2]],
        dtype=np.float32,
    )
    rot = np.array([[cos_y, -sin_y], [sin_y, cos_y]], dtype=np.float32)
    return c @ rot.T + np.array([cx, cy])


def _corners_3d(box7: np.ndarray) -> np.ndarray:
    cx, cy, cz, l, w, h, yaw = box7
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    c = np.array(
        [
            [-0.5, -0.5, 0.0], [-0.5, -0.5, 1.0],
            [-0.5,  0.5, 1.0], [-0.5,  0.5, 0.0],
            [ 0.5, -0.5, 0.0], [ 0.5, -0.5, 1.0],
            [ 0.5,  0.5, 1.0], [ 0.5,  0.5, 0.0],
        ],
        dtype=np.float32,
    ) * np.array([l, w, h])
    rot = np.array(
        [[cos_y, sin_y, 0], [-sin_y, cos_y, 0], [0, 0, 1]], dtype=np.float32
    )
    return c @ rot.T + np.array([cx, cy, cz])


def _box_marker(
    corners8: np.ndarray, mid: int, cls: str,
    stamp, frame: str, lifetime: float,
) -> Marker:
    r, g, b, a = RVIZ_COLORS.get(cls, (1.0, 1.0, 1.0, 1.0))
    m = Marker()
    m.header.frame_id, m.header.stamp = frame, stamp
    m.ns, m.id = f"bbox_{cls}", mid
    m.type, m.action = Marker.LINE_LIST, Marker.ADD
    m.scale = Vector3(x=0.05, y=0.05, z=0.05)
    m.color = ColorRGBA(r=r, g=g, b=b, a=a)
    m.lifetime.nanosec = int(lifetime * 1e9)
    for i, j in BOX_EDGES:
        m.points += [
            Point(
                x=float(corners8[i, 0]),
                y=float(corners8[i, 1]),
                z=float(corners8[i, 2]),
            ),
            Point(
                x=float(corners8[j, 0]),
                y=float(corners8[j, 1]),
                z=float(corners8[j, 2]),
            ),
        ]
    return m


def _text_marker(
    box7: np.ndarray, mid: int, cls: str, score: float,
    stamp, frame: str, lifetime: float,
) -> Marker:
    r, g, b, a = RVIZ_COLORS.get(cls, (1.0, 1.0, 1.0, 1.0))
    m = Marker()
    m.header.frame_id, m.header.stamp = frame, stamp
    m.ns, m.id = f"text_{cls}", mid
    m.type, m.action = Marker.TEXT_VIEW_FACING, Marker.ADD
    m.pose.position = Point(
        x=float(box7[0]),
        y=float(box7[1]),
        z=float(box7[2]) + float(box7[5]) + 0.3,
    )
    m.scale.z = 0.4
    m.color = ColorRGBA(r=r, g=g, b=b, a=a)
    m.text = f"{cls}: {score:.2f}"
    m.lifetime.nanosec = int(lifetime * 1e9)
    return m


def _render_bev(
    points: np.ndarray, bboxes: np.ndarray, labels: np.ndarray,
    pc_range: list, h: int, w: int,
) -> np.ndarray:
    x_min, y_min, _, x_max, y_max, _ = pc_range
    img = np.zeros((h, w, 3), dtype=np.uint8)

    if points.shape[0] > 0:
        rows = ((x_max - points[:, 0]) / (x_max - x_min) * (h - 1)).astype(int)
        cols = ((y_max - points[:, 1]) / (y_max - y_min) * (w - 1)).astype(int)
        valid = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        density = np.zeros((h, w), dtype=np.float32)
        np.add.at(density, (rows[valid], cols[valid]), 1)
        gray = (np.clip(density / 5.0, 0, 1) * 180).astype(np.uint8)
        img[:, :, 0] = img[:, :, 1] = img[:, :, 2] = gray

    for i, box7 in enumerate(bboxes):
        cls = LABEL2CLASS.get(int(labels[i]), "Unknown")
        color = BGR_COLORS.get(cls, (255, 255, 255))
        corners = _bev_corners(box7)
        px = ((x_max - corners[:, 0]) / (x_max - x_min) * (h - 1)).astype(int)
        py = ((y_max - corners[:, 1]) / (y_max - y_min) * (w - 1)).astype(int)
        pts = np.stack([py, px], axis=1)
        cv2.polylines(img, [pts.reshape(-1, 1, 2)], True, color, 2)
        cv2.arrowedLine(
            img,
            tuple(pts.mean(0).astype(int)),
            tuple(((pts[2] + pts[3]) / 2).astype(int)),
            color, 2, tipLength=0.3,
        )
    return img


class VisualizationNode(Node):
    def __init__(self) -> None:
        super().__init__("visualization_node")

        self.declare_parameter("topics.output_markers", "/pointpillar/markers")
        self.declare_parameter("topics.output_bev_image", "/pointpillar/bev_debug")
        self.declare_parameter("frames.lidar_frame", "velodyne")
        self.declare_parameter(
            "pointpillars.point_cloud_range",
            [0.0, -39.68, -3.0, 69.12, 39.68, 1.0],
        )
        self.declare_parameter("visualization.marker_lifetime_sec", 0.15)
        self.declare_parameter("visualization.bev_image_size", [496, 432])

        self._frame = self.get_parameter("frames.lidar_frame").value
        self._pc_range = list(
            self.get_parameter("pointpillars.point_cloud_range").value
        )
        self._lifetime = float(
            self.get_parameter("visualization.marker_lifetime_sec").value
        )
        bev = list(self.get_parameter("visualization.bev_image_size").value)
        self._bev_h, self._bev_w = int(bev[0]), int(bev[1])
        self._bridge = CvBridge()
        self._latest_points = np.zeros((0, 4), dtype=np.float32)

        self._sub_results = self.create_subscription(
            Float32MultiArray, "/pointpillar/raw_results", self._on_results, 1
        )
        self._sub_pts = self.create_subscription(
            Float32MultiArray,
            "/pointpillar/preprocessed_points",
            self._on_points,
            1,
        )
        self._pub_markers = self.create_publisher(
            MarkerArray,
            self.get_parameter("topics.output_markers").value,
            10,
        )
        self._pub_bev = self.create_publisher(
            Image, self.get_parameter("topics.output_bev_image").value, 1
        )
        self.get_logger().info("VisualizationNode ready")

    def _on_points(self, msg: Float32MultiArray) -> None:
        n = msg.layout.dim[0].size
        self._latest_points = (
            np.array(msg.data, dtype=np.float32).reshape(n, 4)
            if n > 0
            else np.zeros((0, 4), dtype=np.float32)
        )

    def _on_results(self, msg: Float32MultiArray) -> None:
        n = msg.layout.dim[0].size
        stamp = self.get_clock().now().to_msg()

        if n == 0:
            bboxes = np.zeros((0, 7), np.float32)
            labels = np.zeros(0, np.int32)
            scores = np.zeros(0, np.float32)
        else:
            arr = np.array(msg.data, dtype=np.float32).reshape(n, 9)
            bboxes = arr[:, :7]
            labels = arr[:, 7].astype(np.int32)
            scores = arr[:, 8]

        delete_all = Marker()
        delete_all.header.frame_id = self._frame
        delete_all.header.stamp = stamp
        delete_all.action = Marker.DELETEALL

        markers = MarkerArray()
        markers.markers.append(delete_all)

        mid = 0
        for i in range(n):
            cls = LABEL2CLASS.get(int(labels[i]), "Unknown")
            markers.markers.append(
                _box_marker(
                    _corners_3d(bboxes[i]), mid, cls,
                    stamp, self._frame, self._lifetime,
                )
            )
            mid += 1
            markers.markers.append(
                _text_marker(
                    bboxes[i], mid, cls, float(scores[i]),
                    stamp, self._frame, self._lifetime,
                )
            )
            mid += 1
        self._pub_markers.publish(markers)

        bev_img = _render_bev(
            self._latest_points, bboxes, labels,
            self._pc_range, self._bev_h, self._bev_w,
        )
        bev_msg = self._bridge.cv2_to_imgmsg(bev_img, encoding="bgr8")
        bev_msg.header.stamp = stamp
        bev_msg.header.frame_id = self._frame
        self._pub_bev.publish(bev_msg)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = VisualizationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
