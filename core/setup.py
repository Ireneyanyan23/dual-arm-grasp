from setuptools import setup

package_name = 'dual_arm_core'

setup(
    name=package_name,
    version='0.1.0',
    py_modules=['transforms', 'grasp_scoring', 'task_allocator', 'safety_fsm'],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='developer',
    maintainer_email='dev@example.com',
    description='Pure-stdlib core algorithms for dual-arm grasping',
    license='MIT',
    tests_require=['pytest'],
    entry_points={'console_scripts': []},
)
