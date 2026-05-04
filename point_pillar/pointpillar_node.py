from __future__ import annotations

import time

import numpy as np
import rclpy
import torch
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, MultiArrayDimension, MultiArrayLayout

try:
    from point_pillar.pointpillars.model import PointPillars
    from point_pillar.pointpillars.utils import keep_bbox_from_lidar_range
except ImportError as exc:
    raise ImportError(
        "PointPillars not installed. Run: cd PointPillars-main && pip install -e ."
    ) from exc


def unpack_float32_multiarray(msg: Float32MultiArray) -> np.ndarray:
    N = msg.layout.dim[0].size
    F = msg.layout.dim[1].size
    return np.array(msg.data, dtype=np.float32).reshape(N, F)


def pack_results(result: dict) -> Float32MultiArray:
    bboxes = result.get("lidar_bboxes", np.zeros((0, 7), dtype=np.float32))
    labels = result.get("labels", np.zeros(0, dtype=np.float32))
    scores = result.get("scores", np.zeros(0, dtype=np.float32))
    n = len(labels)

    flat = (
        np.concatenate(
            [
                bboxes.astype(np.float32),
                labels.astype(np.float32).reshape(-1, 1),
                scores.astype(np.float32).reshape(-1, 1),
            ],
            axis=1,
        )
        if n > 0
        else np.zeros((0, 9), dtype=np.float32)
    )

    msg = Float32MultiArray()
    msg.layout = MultiArrayLayout()
    msg.layout.dim = [
        MultiArrayDimension(label=str(n), size=n, stride=n * 9),
        MultiArrayDimension(label="fields", size=9, stride=9),
    ]
    msg.layout.data_offset = 0
    msg.data = flat.flatten().tolist()
    return msg


class PointPillarNode(Node):
    def __init__(self) -> None:
        super().__init__("pointpillar_node")

        self.declare_parameter("model.checkpoint_path", "")
        self.declare_parameter("model.num_classes", 3)
        self.declare_parameter("model.use_cuda", True)
        self.declare_parameter("model.use_compile", False)
        self.declare_parameter("pointpillars.voxel_size", [0.16, 0.16, 4.0])
        self.declare_parameter(
            "pointpillars.point_cloud_range",
            [0.0, -39.68, -3.0, 69.12, 39.68, 1.0],
        )
        self.declare_parameter("pointpillars.max_num_points", 32)
        self.declare_parameter("pointpillars.max_voxels_test", 40000)
        self.declare_parameter("postprocess.score_threshold", 0.45)
        self.declare_parameter("postprocess.nms_threshold", 0.01)
        self.declare_parameter("postprocess.nms_pre", 100)
        self.declare_parameter("postprocess.max_detections", 50)
        self.declare_parameter(
            "postprocess.pcd_limit_range",
            [0.0, -40.0, -3.0, 70.4, 40.0, 0.0],
        )
        self.declare_parameter("performance.log_inference_time", True)

        ckpt_path = self.get_parameter("model.checkpoint_path").value
        if not ckpt_path:
            raise RuntimeError(
                "model.checkpoint_path is empty — set it in params.yaml"
            )

        use_cuda = bool(self.get_parameter("model.use_cuda").value)
        use_compile = bool(self.get_parameter("model.use_compile").value)
        self._device = torch.device(
            "cuda" if (use_cuda and torch.cuda.is_available()) else "cpu"
        )
        self._log_time = bool(
            self.get_parameter("performance.log_inference_time").value
        )
        self._pcd_limit = np.array(
            self.get_parameter("postprocess.pcd_limit_range").value,
            dtype=np.float32,
        )

        max_v = int(self.get_parameter("pointpillars.max_voxels_test").value)
        self._model = PointPillars(
            nclasses=int(self.get_parameter("model.num_classes").value),
            voxel_size=list(self.get_parameter("pointpillars.voxel_size").value),
            point_cloud_range=list(
                self.get_parameter("pointpillars.point_cloud_range").value
            ),
            max_num_points=int(
                self.get_parameter("pointpillars.max_num_points").value
            ),
            max_voxels=(max_v, max_v),
        )
        self._model.load_state_dict(
            torch.load(ckpt_path, map_location=self._device)
        )
        # train(False) sets inference mode — identical to .eval()
        self._model.to(self._device).train(False)

        self._model.score_thr = float(
            self.get_parameter("postprocess.score_threshold").value
        )
        self._model.nms_thr = float(
            self.get_parameter("postprocess.nms_threshold").value
        )
        self._model.nms_pre = int(self.get_parameter("postprocess.nms_pre").value)
        self._model.max_num = int(
            self.get_parameter("postprocess.max_detections").value
        )

        # torch.compile JIT warmup is slow on first frame; ~20% faster afterward
        if use_compile and hasattr(torch, "compile"):
            self._model = torch.compile(self._model, mode="reduce-overhead")

        self._sub = self.create_subscription(
            Float32MultiArray,
            "/pointpillar/preprocessed_points",
            self._callback,
            1,
        )
        self._pub = self.create_publisher(
            Float32MultiArray, "/pointpillar/raw_results", 1
        )
        self.get_logger().info(f"PointPillarNode ready on {self._device}")

    def _callback(self, msg: Float32MultiArray) -> None:
        try:
            points = unpack_float32_multiarray(msg)
        except Exception as exc:
            self.get_logger().warn(f"Deserialise error: {exc}")
            return

        if points.shape[0] == 0:
            return

        t0 = time.perf_counter()
        with torch.no_grad():
            results = self._model(
                batched_pts=[torch.from_numpy(points).to(self._device)],
                mode="test",
            )
        if self._log_time:
            self.get_logger().info(
                f"Inference {(time.perf_counter() - t0) * 1000:.1f} ms"
                f" | pts {points.shape[0]}"
            )

        result = results[0] or {
            "lidar_bboxes": np.zeros((0, 7), np.float32),
            "labels": np.zeros(0, np.int64),
            "scores": np.zeros(0, np.float32),
        }
        result = keep_bbox_from_lidar_range(result, self._pcd_limit)
        self._pub.publish(pack_results(result))


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = PointPillarNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
