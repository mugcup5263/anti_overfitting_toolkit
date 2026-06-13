from setuptools import setup, find_packages

setup(
    name='anti_overfit_kit',
    version='0.2.0',
    packages=find_packages(),
    description='A flexible and easy-to-use toolkit to prevent overfitting in PyTorch models.',
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    author='Your Name',
    author_email='your.email@example.com',
    url='https://github.com/yourusername/anti_overfitting_toolkit',
    install_requires=[
        'torch',
        'torchvision',
        'numpy',
    ],
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
        'Intended Audience :: Developers',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
    ],
)
