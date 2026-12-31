"""Offline and deterministic. MISTABRA_FORCE_FAKE guarantees that no key can route a test to a paid model."""
import os

os.environ["MISTABRA_FORCE_FAKE"] = "1"
