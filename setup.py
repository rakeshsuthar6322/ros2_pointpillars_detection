from glob import glob
from setuptools import find_packages, setup

package_name = "point_pillar"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    package_data={
        package_name: [
            "pointpillars/ops/*.so",
            "pointpillars/ops/voxelization/*.cpp",
            "pointpillars/ops/voxelization/*.cu",
            "pointpillars/ops/voxelization/*.h",
            "pointpillars/ops/iou3d/*.cpp",
            "pointpillars/ops/iou3d/*.cu",
        ]
    },
    include_package_data=True,
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/config", glob("config/*.yaml")),
        (f"share/{package_name}/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    maintainer="Rakesh Suthar",
    maintainer_email="rakeshsuthar6322@gmail.com",
    description="Real-time 3D LiDAR object detection using PointPillars — ROS2 Humble",
    license="MIT",
    entry_points={
        "console_scripts": [
            "lidar_preprocessor_node  = point_pillar.lidar_preprocessor_node:main",
            "pointpillar_node         = point_pillar.pointpillar_node:main",
            "detection_publisher_node = point_pillar.detection_publisher_node:main",
            "detection_smoother_node  = point_pillar.detection_smoother_node:main",
            "visualization_node       = point_pillar.visualization_node:main",
        ],
    },
)
