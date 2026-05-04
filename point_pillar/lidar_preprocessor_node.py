from __future__ import annotations

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float32MultiArray, MultiArrayDimension, MultiArrayLayout


def pointcloud2_to_numpy(msg: PointCloud2) -> np.ndarray:
    dtype_map = {
        1: "int8", 2: "uint8", 3: "int16", 4: "uint16",
        5: "int32", 6: "uint32", 7: "float32", 8: "float64",
    }
    dtype_list = [(f.name, dtype_map[f.datatype]) for f in msg.fields]
    cloud = np.frombuffer(msg.data, dtype=np.dtype(dtype_list))

    field_names = [f.name for f in msg.fields]
    intensity_field = next(
        (c for c in ("intensity", "i", "reflectivity", "ring") if c in field_names),
        None,
    )
    x = cloud["x"].astype(np.float32)
    y = cloud["y"].astype(np.float32)
    z = cloud["z"].astype(np.float32)
    intensity = (
        cloud[intensity_field].astype(np.float32)
        if intensity_field
        else np.zeros_like(x)
    )
    return np.stack([x, y, z, intensity], axis=-1)


def pack_to_float32_multiarray(points: np.ndarray) -> Float32MultiArray:
    N, F = points.shape
    msg = Float32MultiArray()
    msg.layout = MultiArrayLayout()
    msg.layout.dim = [
        MultiArrayDimension(label="points", size=N, stride=N * F),
        MultiArrayDimension(label="fields", size=F, stride=F),
    ]
    msg.layout.data_offset = 0
    msg.data = points.flatten().tolist()
    return msg


class LidarPreprocessorNode(Node):
    def __init__(self) -> None:
        super().__init__("lidar_preprocessor_node")

        self.declare_parameter("topics.input_pointcloud", "/lidar/points")
        self.declare_parameter(
            "pointpillars.point_cloud_range",
            [0.0, -39.68, -3.0, 69.12, 39.68, 1.0],
        )
        self.declare_parameter("preprocessing.intensity_scale", 1.0)
        self.declare_parameter("preprocessing.remove_nan_points", True)
        self.declare_parameter("preprocessing.remove_close_points", True)
        self.declare_parameter("preprocessing.min_distance", 1.0)

        input_topic = self.get_parameter("topics.input_pointcloud").value
        self._range = np.array(
            self.get_parameter("pointpillars.point_cloud_range").value,
            dtype=np.float32,
        )
        self._intensity_scale = float(
            self.get_parameter("preprocessing.intensity_scale").value
        )
        self._remove_nan = bool(
            self.get_parameter("preprocessing.remove_nan_points").value
        )
        self._remove_close = bool(
            self.get_parameter("preprocessing.remove_close_points").value
        )
        self._min_dist = float(
            self.get_parameter("preprocessing.min_distance").value
        )

        # KITTI publisher uses RELIABLE QoS — BEST_EFFORT caused silent message drops
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        self._sub = self.create_subscription(
            PointCloud2, input_topic, self._callback, sensor_qos
        )
        self._pub = self.create_publisher(
            Float32MultiArray, "/pointpillar/preprocessed_points", 1
        )
        self.get_logger().info(f"Subscribed to {input_topic}")

    def _callback(self, msg: PointCloud2) -> None:
        try:
            points = pointcloud2_to_numpy(msg)
        except Exception as exc:
            self.get_logger().warn(f"Parse error: {exc}")
            return

        if points.shape[0] == 0:
            return

        if self._remove_nan:
            points = points[np.isfinite(points).all(axis=1)]
        if points.shape[0] == 0:
            return

        if self._remove_close:
            points = points[
                np.linalg.norm(points[:, :2], axis=1) >= self._min_dist
            ]
        if points.shape[0] == 0:
            return

        r = self._range
        mask = (
            (points[:, 0] > r[0]) & (points[:, 0] < r[3])
            & (points[:, 1] > r[1]) & (points[:, 1] < r[4])
            & (points[:, 2] > r[2]) & (points[:, 2] < r[5])
        )
        points = points[mask]
        if points.shape[0] == 0:
            return

        if self._intensity_scale != 1.0:
            points[:, 3] *= self._intensity_scale
        points[:, 3] = np.clip(points[:, 3], 0.0, 1.0)

        out = pack_to_float32_multiarray(points)
        out.layout.dim[0].label = (
            f"{msg.header.stamp.sec}.{msg.header.stamp.nanosec}"
        )
        self._pub.publish(out)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = LidarPreprocessorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
