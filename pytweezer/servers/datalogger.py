"""Keeps the list of data streams sent in the last day; see :mod:`pytweezer.servers.active_streams`."""

from pytweezer.servers import DataClient
from pytweezer.servers.active_streams import run_logger

if __name__ == "__main__":
    run_logger("Data", DataClient, "Servers/DataStream")
