"""Live MuJoCo or headless CPU simulation. No robot connection."""

from core_v01.__main__ import main
from .controller import Controller
from . import __version__

if __name__ == "__main__":
    main(controller=Controller(), version=__version__)
