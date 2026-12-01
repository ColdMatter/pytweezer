// Talking to the server: live websockets, and commands that change something.

// A websocket that reconnects with backoff until closed, e.g. after the phone wakes up.
export function liveSocket(path, { onOpen, onMessage, onClose }) {
  let socket = null;
  let closed = false;
  let delay = 500;
  function connect() {
    const url = new URL(path, document.baseURI);
    url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
    socket = new WebSocket(url);
    socket.binaryType = "blob";
    socket.onopen = () => { delay = 500; onOpen?.(socket); };
    socket.onmessage = (event) => onMessage(event.data);
    socket.onclose = () => {
      onClose?.();
      if (!closed) setTimeout(connect, (delay = Math.min(delay * 2, 8000)));
    };
  }
  connect();
  return {
    send(data) {
      if (socket?.readyState !== WebSocket.OPEN) return false;
      socket.send(JSON.stringify(data));
      return true;
    },
    close: () => { closed = true; socket?.close(); },
  };
}

// The header tells the server this came from our own page (see pytweezer/web/auth.py).
export async function command(path, body = {}) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Pytweezer-Command": "1" },
    body: JSON.stringify(body),
  });
  const text = await response.text();
  let reply = text;
  try { reply = JSON.parse(text); } catch {}
  if (!response.ok) throw new Error(reply?.detail ?? text ?? response.statusText);
  return reply;
}

export function toast(message, { error = false } = {}) {
  const note = document.getElementById("toast");
  note.textContent = message;
  note.classList.toggle("error", error);
  note.hidden = false;
  clearTimeout(note.timer);
  note.timer = setTimeout(() => { note.hidden = true; }, error ? 6000 : 3000);
}
