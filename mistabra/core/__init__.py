"""Settings and access to models. The method itself is in `mistabra.ontology`.

    from mistabra.core import Core, Settings
    core = Core(Settings.from_env())       # core.gw is what the steps of mistabra.ontology ask
"""
from .llm import Gateway, make_backend
from .settings import Settings


class Core:
    """The settings and the gateway to the model they name. `provider`: another backend, such as the scripted one in tests."""
    def __init__(self, settings: Settings | None = None, *, provider=None):
        self.settings = settings or Settings.from_env()
        self.provider = provider or make_backend(self.settings)
        self.gw = Gateway(self.settings, self.provider)


__all__ = ["Core", "Settings"]
