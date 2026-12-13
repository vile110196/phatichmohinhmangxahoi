"""Jupyter kernel entry point: prepare native runtime before importing IPython."""
from ipykernel.kernelapp import IPKernelApp

if __name__ == "__main__":
    IPKernelApp.launch_instance()
