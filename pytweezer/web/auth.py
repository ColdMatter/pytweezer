"""Lets in only the Tailscale users named in ``CONFIG["Servers"]["Web"]["allowed_logins"]``.

The web server listens on loopback only, so every request reaches it through
``tailscale serve``, which names the signed-in user in ``Tailscale-User-Login``
and drops any copy of that header a client sent. A request without it (from a
tagged device, or a process on this PC talking to the port directly) is refused.
"""

from starlette.responses import PlainTextResponse

from pytweezer.logging_utils import get_logger

logger = get_logger("Web")

LOGIN_HEADER = b"tailscale-user-login"


class TailscaleLoginGate:
    """ASGI middleware refusing HTTP requests and websockets from logins not on the list."""

    def __init__(self, app, allowed_logins):
        self.app = app
        self.allowed_logins = {login.lower() for login in allowed_logins}

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        login = dict(scope["headers"]).get(LOGIN_HEADER, b"").decode().lower()
        if login in self.allowed_logins:
            await self.app(scope, receive, send)
            return
        logger.warning(
            "Refused %s from %r", scope["path"], login or "no Tailscale login"
        )
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        response = PlainTextResponse("Not allowed.", status_code=403)
        await response(scope, receive, send)
