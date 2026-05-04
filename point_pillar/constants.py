from __future__ import annotations

LABEL2CLASS: dict[int, str] = {
    0: "Pedestrian",
    1: "Cyclist",
    2: "Car",
}

# BGR for OpenCV BEV image
BGR_COLORS: dict[str, tuple[int, int, int]] = {
    "Pedestrian": (0, 255, 0),
    "Cyclist":    (0, 165, 255),
    "Car":        (255, 0, 0),
}

# RGBA for RViz markers
RVIZ_COLORS: dict[str, tuple[float, float, float, float]] = {
    "Pedestrian": (0.0, 1.0, 0.0, 1.0),
    "Cyclist":    (1.0, 0.65, 0.0, 1.0),
    "Car":        (0.0, 0.0, 1.0, 1.0),
}
