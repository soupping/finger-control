from setuptools import setup

package_name = "finger_sim"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="finger",
    maintainer_email="dev@example.com",
    description="MuJoCo kinematics planner for the four-link finger",
    license="MIT",
    entry_points={
        "console_scripts": [
            "pose_planner = finger_sim.pose_planner:main",
        ],
    },
)
