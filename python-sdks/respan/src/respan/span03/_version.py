from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("respan-ai")
except PackageNotFoundError:
    __version__ = "0+local"
