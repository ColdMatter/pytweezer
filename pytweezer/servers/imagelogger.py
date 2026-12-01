"""Keeps the list of image streams sent in the last day; see :mod:`pytweezer.servers.active_streams`."""

from pytweezer.servers import ImageClient
from pytweezer.servers.active_streams import run_logger

if __name__ == "__main__":
    run_logger("Image", ImageClient, "Servers/ImageStream")
