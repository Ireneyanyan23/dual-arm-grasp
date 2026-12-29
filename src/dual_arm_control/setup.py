from setuptools import find_packages, setup

package_name = 'dual_arm_control'

setup(
    name=package_name, version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[('share/ament_index/resource_index/packages', [f'resource/{package_name}']),
                (f'share/{package_name}', ['package.xml']),
                (f'share/{package_name}/config', ['config/controllers.yaml'])],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='developer', maintainer_email='dev@example.com',
    description='Safety monitor node for dual-arm workcell',
    license='MIT',
    entry_points={'console_scripts': [
        'safety_monitor = dual_arm_control.safety_monitor:main',
    ]},
)
