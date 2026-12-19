"use client";

import { useEffect, useState } from "react";

// Render this only while a request is pending. After 5 s it explains the wait (sleeping server).
export default function ServerWait() {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const t = setTimeout(() => setSlow(true), 5000);
    return () => clearTimeout(t);
  }, []);
  return <>{slow ? "Waking up the server, this can take up to a minute" : "Loading predictions…"}</>;
}
