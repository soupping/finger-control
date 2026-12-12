from glob import glob

from setuptools import setup

package_name = "finger_sim"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/assets/tag36h11", glob("assets/tag36h11/*.png")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="finger",
    maintainer_email="dev@example.com",
    description="MuJoCo hardware emulator and display",
    license="MIT",
    entry_points={
        "console_scripts": [
            "hardware_sim = finger_sim.hardware_sim:main",
            "joint_view = finger_sim.joint_view:main",
            "pose_planner = finger_sim.pose_planner:main",
            "joint_accuracy = finger_sim.joint_accuracy:main",
            "joint_trajectory = finger_sim.trajectory:main",
        ],
    },
)
