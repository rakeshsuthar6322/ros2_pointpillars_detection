# ros2_pointpillars_detection

[![ROS2 Humble](https://img.shields.io/badge/ROS2-Humble-blue?logo=ros)](https://docs.ros.org/en/humble/)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red?logo=pytorch)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

Real-time 3D LiDAR object detection using **PointPillars**, packaged as a ROS 2 node graph.
Detects **Cars**, **Pedestrians**, and **Cyclists** from raw point clouds and publishes
`vision_msgs/Detection3DArray` for downstream tracking and `visualization_msgs/MarkerArray`
for RViz display.

---

## Architecture

```
[LiDAR Driver]
      |  /lidar/points  (PointCloud2)
      v
+---------------------------+
| lidar_preprocessor_node   |  NaN removal, range filter, intensity normalisation
+---------------------------+
      |  /pointpillar/preprocessed_points  (Float32MultiArray, N x 4)
      v
+------------------+
| pointpillar_node |  PointPillars forward pass, NMS, range filter
+------------------+
      |  /pointpillar/raw_results  (Float32MultiArray)
      +---------------------------------------------+
      v                                             v
+------------------------+        +---------------------+
| detection_publisher    |        | visualization_node  |
| node                   |        | -> MarkerArray      |
| -> Detection3DArray    |        | -> BEV debug image  |
+------------------------+        +---------------------+
      |  /pointpillar/detections
      v
+------------------------+
| detection_smoother     |  BEV IoU tracking, anti-flicker
| node                   |
+------------------------+
      |  /pointpillar/detections/smoothed
      v
[object_tracker_node / downstream]
```

---

## Quick Start

### 1. Prerequisites

**ROS 2 Humble** — [install guide](https://docs.ros.org/en/humble/Installation.html)

**PointPillars Python package:**
```bash
git clone https://github.com/zhulf0804/PointPillars.git
cd PointPillars
pip install -r requirements.txt
python setup.py build_ext --inplace
pip install -e .
```

**Pretrained weights** — download `epoch_160.pth` from the PointPillars repo or train on KITTI.

**ROS 2 message dependencies:**
```bash
sudo apt install \
  ros-humble-vision-msgs \
  ros-humble-cv-bridge \
  ros-humble-visualization-msgs
```

### 2. Build

```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
git clone https://github.com/rakeshsuthar6322/ros2_pointpillars_detection.git
cd ~/ros2_ws
colcon build --packages-select point_pillar
source install/setup.bash
```

### 3. Configure

Set the checkpoint path in `config/params.yaml` or pass it as a launch argument:

```yaml
model:
  checkpoint_path: "/absolute/path/to/epoch_160.pth"
```

### 4. Run

**KITTI dataset:**
```bash
# Terminal 1 — KITTI publisher
ros2 launch ros2_kitti_publishers process_kitti.launch.py

# Terminal 2 — PointPillars pipeline
ros2 launch point_pillar pointpillar_kitti.launch.py \
    checkpoint_path:=/path/to/epoch_160.pth

# Terminal 3 — RViz
rviz2
```

**Live LiDAR sensor:**
```bash
ros2 launch point_pillar pointpillar.launch.py \
    checkpoint_path:=/path/to/epoch_160.pth \
    input_topic:=/velodyne_points
```

---

## Topics

| Topic | Type | Direction | Description |
|-------|------|-----------|-------------|
| `/lidar/points` | `sensor_msgs/PointCloud2` | IN | Raw LiDAR scan |
| `/pointpillar/preprocessed_points` | `std_msgs/Float32MultiArray` | INTERNAL | Filtered (N,4) cloud |
| `/pointpillar/raw_results` | `std_msgs/Float32MultiArray` | INTERNAL | Packed inference results |
| `/pointpillar/detections` | `vision_msgs/Detection3DArray` | OUT | 3D detections |
| `/pointpillar/detections/smoothed` | `vision_msgs/Detection3DArray` | OUT | Anti-flicker smoothed detections |
| `/pointpillar/markers` | `visualization_msgs/MarkerArray` | OUT | RViz 3D bounding boxes |
| `/pointpillar/bev_debug` | `sensor_msgs/Image` | OUT | Bird's-eye-view debug image |
| `/pointpillar/scores` | `std_msgs/Float32MultiArray` | OUT | Per-detection confidence scores |

---

## Parameters

All parameters live in `config/params.yaml`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model.checkpoint_path` | `""` | **Required.** Path to `.pth` weights file |
| `model.use_cuda` | `true` | GPU inference |
| `model.use_compile` | `false` | `torch.compile` — ~20% faster after JIT warmup |
| `postprocess.score_threshold` | `0.25` | Minimum detection confidence |
| `postprocess.nms_threshold` | `0.25` | NMS IoU threshold |
| `preprocessing.intensity_scale` | `1.0` | Set `0.00392` if your sensor returns 0-255 |
| `smoother.enabled` | `true` | Enable anti-flicker smoother |
| `smoother.min_hits` | `2` | Frames before a track is published |
| `smoother.max_misses` | `3` | Frames a track survives without a detection |
| `topics.input_pointcloud` | `/lidar/points` | Change to match your LiDAR driver topic |

---

## RViz Setup

1. Set **Fixed Frame** to `velodyne` (live sensor) or `base_link` (KITTI)
2. Add **PointCloud2** display → topic: `/lidar/points`
3. Add **MarkerArray** display → topic: `/pointpillar/markers`
4. Add **Image** display → topic: `/pointpillar/bev_debug`

---

## Performance

Tested on Ubuntu 22.04, ROS 2 Humble, KITTI dataset (epoch 160 weights).

| Hardware | Inference | FPS |
|----------|-----------|-----|
| NVIDIA GTX 1650 (4 GB VRAM) | ~45 ms | ~22 Hz |
| Intel i7-10750H (CPU only) | ~350 ms | ~3 Hz |

> Full pipeline adds ~5 ms overhead. Enable `model.use_compile: true` for ~20% GPU speedup after the first JIT warmup frame.

---

## Troubleshooting

**`RuntimeError: model.checkpoint_path is empty`**
Pass via launch arg: `checkpoint_path:=/path/to/epoch_160.pth`

**`ImportError: PointPillars not installed`**
Run inside the PointPillars repo: `pip install -e .`

**No detections in RViz**
- Lower `postprocess.score_threshold` to `0.15` to test
- Confirm Fixed Frame matches `frames.lidar_frame` in `params.yaml`
- Verify input topic is live: `ros2 topic hz /lidar/points`

**Markers flickering**
Raise `smoother.min_hits` to `3` and `smoother.max_misses` to `5`.

---

## How It Works

See **[docs/study_guide.md](docs/study_guide.md)** for a plain-language walkthrough of the
PointPillars algorithm and how each ROS node maps to an algorithm step.

---

## Contributing

1. Fork this repository
2. Create a feature branch: `git checkout -b feat/your-feature`
3. Commit using the project convention: `feat phase: X.Y — short description`
4. Push and open a pull request against `main`

---

## License

MIT — see [LICENSE](LICENSE).
