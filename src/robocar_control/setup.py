from setuptools import find_packages, setup

package_name = 'robocar_control'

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
    maintainer='Egor Kolosov',
    maintainer_email='kolosovegor06@gmail.com',
    description='Управление: движение по полосе, объезд блоков, манёвр парковки',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'lane_controller = robocar_control.lane_node:main',
        ],
    },
)
