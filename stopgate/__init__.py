"""StopGate: a typed stop handled by the system as an interrupt, not handed to the model as a prompt."""
from .gate import HELD, PAUSED, ROUTES, RUNNING, STOPPED, StopGate
from .plug import CLOSED, Plug, Refused

__all__ = ["StopGate", "Plug", "Refused", "RUNNING", "HELD", "PAUSED", "STOPPED", "CLOSED", "ROUTES"]
__version__ = "0.1.0"
