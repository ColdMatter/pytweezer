// A websocket that reconnects with backoff until closed, e.g. after the phone wakes up.
export function liveSocket(path, { onOpen, onMessage, onClose }) {
  let socket = null;
  let closed = false;
  let delay = 500;
  function connect() {
    const url = new URL(path, location.href);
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
