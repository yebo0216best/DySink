"""DySink pipelines, loaded only when requested."""

from importlib import import_module

_MODULES = {
    "DySinkInferencePipeline": "dysink_inference",
    "DySinkInteractivePipeline": "dysink_interactive",
    "DySinkTrainingPipeline": "dysink_training",
}
__all__ = list(_MODULES)


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    return getattr(import_module(f".{_MODULES[name]}", __name__), name)
