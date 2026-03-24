from setuptools import find_packages, setup

package_name = 'lidar_tester'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='mobile',
    maintainer_email='mobile@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'scan_listener = lidar_tester.scan_listener:main',
            'obstacle_avoider = lidar_tester.obstacle_avoidance:main',
            'map_publisher = lidar_tester.map_publisher:main',
        ],
    },
)
