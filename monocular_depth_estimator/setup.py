from setuptools import setup
import os
from glob import glob

package_name = 'monocular_depth_estimator'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name, 'depth_anything_tensorrt', 'depth_anything_tensorrt.dpt'],
    package_dir={
        'depth_anything_tensorrt': 'src/depth-anything-tensorrt',
        'depth_anything_tensorrt.dpt': 'src/depth-anything-tensorrt/dpt',
    },
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='vaishanth',
    maintainer_email='vaishanth@todo.todo',
    description='The monocular_depth_estimator package translated to ROS 2',
    license='TODO',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'depth_anything_v2_trt_estimator = monocular_depth_estimator.depth_anything_v2_trt_estimator_camerainfo:main',
            'laserscan_to_pc = monocular_depth_estimator.laserscan_to_pointcloud:main'
        ],
    },
)
