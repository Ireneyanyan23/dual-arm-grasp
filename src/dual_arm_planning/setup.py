from setuptools import find_packages, setup

package_name = 'dual_arm_planning'

setup(
    name=package_name, version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[('share/ament_index/resource_index/packages', [f'resource/{package_name}']),
                (f'share/{package_name}', ['package.xml']),
                (f'share/{package_name}/config',
                 ['config/moveit_controllers.yaml', 'config/kinematics.yaml'])],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='developer', maintainer_email='dev@example.com',
    description='Dual-arm task allocation and MoveIt 2 planning server',
    license='MIT',
    entry_points={'console_scripts': [
        'task_allocator_node = dual_arm_planning.task_allocator_node:main',
        'pick_place_server = dual_arm_planning.pick_place_server:main',
    ]},
)
