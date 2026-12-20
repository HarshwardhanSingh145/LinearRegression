from setuptools import setup, find_packages

setup(
    name="regression_agent",
    version="0.1.0",
    py_modules=["regression_agent", "feature_engineering"],
    install_requires=[
        "pandas",
        "numpy",
        "scikit-learn",
        "ipywidgets"
    ],
)
