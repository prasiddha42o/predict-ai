"use client";

import { useEffect, useRef, useState } from "react";
import { WS_URL } from "./api";
import type { LiveAlertEvent, LiveMessage, LiveTick } from "./types";

/**
 * Subscribes to /ws/live and keeps the most recent tick per machine.
 * Reconnects with backoff on drop -- a dashboard that silently stops
 * updating after one dropped connection is worse than one that never
 * connected in the first place.
 *
 * `onAlert` receives every alert event (raised, escalated, resolved,
 * acknowledged) the moment the backend records it. Messages of a type this
 * client doesn't know are ignored, so the server can add new ones safely.
 */
export function useLiveFeed(onAlert?: (event: LiveAlertEvent) => void) {
  const [ticksByMachine, setTicksByMachine] = useState<Record<number, LiveTick>>({});
  const [connected, setConnected] = useState(false);
  const retryDelay = useRef(1000);
  // A ref, so a new callback each render doesn't reconnect the socket.
  const onAlertRef = useRef(onAlert);
  useEffect(() => {
    onAlertRef.current = onAlert;
  }, [onAlert]);

  useEffect(() => {
    let socket: WebSocket | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    let cancelled = false;

    function connect() {
      socket = new WebSocket(WS_URL);

      socket.onopen = () => {
        setConnected(true);
        retryDelay.current = 1000;
      };

      socket.onmessage = (event) => {
        const message = JSON.parse(event.data) as LiveMessage;
        if (message.type === "tick") {
          setTicksByMachine((prev) => ({ ...prev, [message.machine_id]: message }));
        } else if (message.type === "alert") {
          onAlertRef.current?.(message);
        }
      };

      socket.onclose = () => {
        setConnected(false);
        if (cancelled) return;
        retryTimer = setTimeout(connect, retryDelay.current);
        retryDelay.current = Math.min(retryDelay.current * 2, 15000);
      };

      socket.onerror = () => socket?.close();
    }

    connect();
    return () => {
      cancelled = true;
      if (retryTimer) clearTimeout(retryTimer);
      socket?.close();
    };
  }, []);

  return { ticksByMachine, connected };
}
