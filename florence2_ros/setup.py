from glob import glob

from setuptools import setup

package_name = "florence2_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="user",
    maintainer_email="user@example.com",
    description="ROS 2 wrapper node for Microsoft Florence-2",
    license="MIT",
    entry_points={
        "console_scripts": [
            "florence2_node = florence2_ros.florence2_node:main",
            "tl_source_control = florence2_ros.source_control:main",
        ],
    },
)
