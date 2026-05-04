from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Pose, Quaternion, Vector3
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, Header
from vision_msgs.msg import (
    BoundingBox3D,
    Detection3D,
    Detection3DArray,
    ObjectHypothesisWithPose,
)

from point_pillar.constants import LABEL2CLASS


def yaw_to_quaternion(yaw: float) -> Quaternion:
    q = Quaternion()
    q.z = math.sin(yaw * 0.5)
    q.w = math.cos(yaw * 0.5)
    return q


def unpack_raw_results(
    msg: Float32MultiArray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = msg.layout.dim[0].size
    if n == 0:
        return (
            np.zeros((0, 7), np.float32),
            np.zeros(0, np.int32),
            np.zeros(0, np.float32),
        )
    arr = np.array(msg.data, dtype=np.float32).reshape(n, 9)
    return arr[:, :7], arr[:, 7].astype(np.int32), arr[:, 8]


def build_detection3d(
    box7: np.ndarray, label: int, score: float, header: Header
) -> Detection3D:
    det = Detection3D()
    det.header = header
    det.bbox = BoundingBox3D()
    det.bbox.center = Pose()
    det.bbox.center.position = Point(
        x=float(box7[0]), y=float(box7[1]), z=float(box7[2])
    )
    det.bbox.center.orientation = yaw_to_quaternion(float(box7[6]))
    det.bbox.size = Vector3(
        x=float(box7[3]), y=float(box7[4]), z=float(box7[5])
    )
    hyp = ObjectHypothesisWithPose()
    hyp.hypothesis.class_id = LABEL2CLASS.get(label, f"class_{label}")
    hyp.hypothesis.score = float(score)
    det.results.append(hyp)
    return det


class DetectionPublisherNode(Node):
    def __init__(self) -> None:
        super().__init__("detection_publisher_node")

        self.declare_parameter("topics.output_detections", "/pointpillar/detections")
        self.declare_parameter("topics.output_scores", "/pointpillar/scores")
        self.declare_parameter("frames.lidar_frame", "velodyne")

        out_det = self.get_parameter("topics.output_detections").value
        out_scr = self.get_parameter("topics.output_scores").value
        self._lidar_frame = self.get_parameter("frames.lidar_frame").value

        self._sub = self.create_subscription(
            Float32MultiArray, "/pointpillar/raw_results", self._callback, 1
        )
        self._pub_det = self.create_publisher(Detection3DArray, out_det, 10)
        self._pub_scores = self.create_publisher(Float32MultiArray, out_scr, 1)
        self.get_logger().info(f"Publishing detections on {out_det}")

    def _callback(self, msg: Float32MultiArray) -> None:
        bboxes, labels, scores = unpack_raw_results(msg)

        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self._lidar_frame

        arr = Detection3DArray()
        arr.header = header
        for i in range(len(labels)):
            arr.detections.append(
                build_detection3d(
                    bboxes[i], int(labels[i]), float(scores[i]), header
                )
            )
        self._pub_det.publish(arr)

        score_msg = Float32MultiArray()
        score_msg.data = scores.tolist()
        self._pub_scores.publish(score_msg)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = DetectionPublisherNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
