from glob import glob

from setuptools import setup

package_name = 'robocar_bringup'

setup(
    name=package_name,
    version='0.0.0',
    packages=[],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Egor Kolosov',
    maintainer_email='kolosovegor06@gmail.com',
    description='Запуск контура robocar: удержание полосы и защитный останов',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
)
