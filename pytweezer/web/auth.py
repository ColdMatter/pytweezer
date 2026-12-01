"""Lets in only the Tailscale users named in ``configuration/web_allowed_logins.txt``.

The web server listens on loopback only, so every request reaches it through
``tailscale serve``, which names the signed-in user in ``Tailscale-User-Login``
and drops any copy of that header a client sent. A request without it (from a
tagged device, or a process on this PC talking to the port directly) is refused.

Because access follows the device rather than a cookie, any other web page open
on an allowed phone could send requests here too. So a request that changes
anything must carry :data:`COMMAND_HEADER`, which a page from another site
cannot add without the browser asking this server first (which it refuses), and
a websocket must come from a page this server served.
"""

from urllib.parse import urlsplit

from starlette.responses import PlainTextResponse

from pytweezer.logging_utils import get_logger

logger = get_logger("Web")

LOGIN_HEADER = b"tailscale-user-login"
COMMAND_HEADER = b"x-pytweezer-command"
READ_ONLY_METHODS = ("GET", "HEAD")


class TailscaleLoginGate:
    """ASGI middleware refusing logins not on the list, and requests from other sites."""

    def __init__(self, app, allowed_logins):
        self.app = app
        self.allowed_logins = {login.lower() for login in allowed_logins}

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = dict(scope["headers"])
        login = headers.get(LOGIN_HEADER, b"").decode().lower()
        refusal = None
        if login not in self.allowed_logins:
            refusal = f"login {login or 'missing'}"
        elif scope["type"] == "websocket" and not _same_origin(headers):
            refusal = f"websocket from {headers.get(b'origin', b'?').decode()}"
        elif (
            scope["type"] == "http"
            and scope["method"] not in READ_ONLY_METHODS
            and COMMAND_HEADER not in headers
        ):
            refusal = f"{scope['method']} without {COMMAND_HEADER.decode()}"
        if refusal is None:
            await self.app(scope, receive, send)
            return
        logger.warning("Refused %s: %s", scope["path"], refusal)
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        response = PlainTextResponse("Not allowed.", status_code=403)
        await response(scope, receive, send)


def _same_origin(headers: dict[bytes, bytes]) -> bool:
    origin = headers.get(b"origin")
    if origin is None:
        return False
    host = headers.get(b"x-forwarded-host") or headers.get(b"host", b"")
    return urlsplit(origin.decode()).netloc == host.decode()
