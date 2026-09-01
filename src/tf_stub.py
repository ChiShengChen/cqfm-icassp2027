"""Import this BEFORE tensorcircuit.

The anaconda env carries a broken tensorflow 2.19 (protobuf clash);
tensorcircuit imports it eagerly even on the pytorch backend. This
installs a MagicMock in its place — safe because only the pytorch
backend is ever used here.
"""
import sys
from importlib.machinery import ModuleSpec
from unittest.mock import MagicMock

if "tensorflow" not in sys.modules or not isinstance(sys.modules["tensorflow"], MagicMock):
    _tf = MagicMock(name="tf_stub")
    _tf.__version__ = "2.15.0"
    _tf.__spec__ = ModuleSpec("tensorflow", None)
    _tf.__path__ = []
    sys.modules["tensorflow"] = _tf
