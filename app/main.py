"""
Face Landmarker application.

Run both servers::

    python run.py

Or start REST and WebSocket separately (see README).
"""

from app.api.rest import app as rest_app
from app.websocket.server import app as websocket_app

__all__ = ["rest_app", "websocket_app"]
