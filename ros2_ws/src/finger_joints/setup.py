from setuptools import setup

package_name = "finger_joints"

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
    description="Hinge-angle estimator for the four-link finger",
    license="MIT",
    entry_points={
        "console_scripts": [
            "joint_estimator = finger_joints.joint_estimator:main",
            "imu_chain = finger_joints.imu_chain:main",
            "joint_controller = finger_joints.joint_controller:main",
            "pose_controller = finger_joints.pose_controller:main",
        ],
    },
)
