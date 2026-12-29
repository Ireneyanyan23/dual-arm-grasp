from setuptools import find_packages, setup

package_name = 'dual_arm_perception'

setup(
    name=package_name, version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[('share/ament_index/resource_index/packages', [f'resource/{package_name}']),
                (f'share/{package_name}', ['package.xml'])],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='developer', maintainer_email='dev@example.com',
    description='Hand-eye calibration and grasp candidate generation',
    license='MIT',
    entry_points={'console_scripts': [
        'hand_eye_calibration = dual_arm_perception.hand_eye_calibration:main',
        'grasp_generator = dual_arm_perception.grasp_generator:main',
    ]},
)
