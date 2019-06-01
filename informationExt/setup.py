import setuptools

setuptools.setup(
    name="graphcnn",
    version="0.0.1",
    author="VNPT-IT INNOVATION",
    author_email="vnpt.innovation@gmail.com",
    description="Project for AI module integration",
    install_requires=[
    ],
    url="https://github.com/pypa/sampleproject",
    packages=setuptools.find_packages(),
    package_data={'graphcnn': ['data/ouput/*']},
    include_package_data=True,
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
