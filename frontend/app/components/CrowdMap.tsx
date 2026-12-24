"use client";

// Leaflet touches `window` on import, so load this file with next/dynamic and ssr: false.
import { useEffect, useRef } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";

export type CrowdPin = {
  name: string;
  lat: number;
  lng: number;
  crowd_score: number;
  icon: string;
  color: string;
  glow: string;
  label: string;
};

type Props = {
  pins: CrowdPin[];
  selectedName: string | null;
  onSelect: (name: string) => void; // keep stable (useCallback), or markers rebuild on every render
};

function dotSize(pin: CrowdPin, selected: boolean) {
  if (selected) return 22;
  return pin.crowd_score > 75 ? 18 : pin.crowd_score > 50 ? 14 : 11;
}

// A divIcon needs no image files, so Leaflet's default marker PNGs are never requested.
function dotIcon(pin: CrowdPin, selected: boolean) {
  const size = dotSize(pin, selected);
  const root = document.createElement("div");
  root.style.setProperty("--pin", pin.color);
  root.style.setProperty("--glow", pin.glow);
  if (pin.crowd_score >= 60) {
    root.appendChild(document.createElement("div")).className = "crowd-glow";
  }
  root.appendChild(document.createElement("div")).className = selected ? "crowd-dot is-selected" : "crowd-dot";
  return L.divIcon({ className: "crowd-pin", html: root, iconSize: [size, size] });
}

// Built with textContent, so names from the API are never parsed as HTML.
function labelCard(pin: CrowdPin) {
  const root = document.createElement("div");
  root.style.setProperty("--pin", pin.color);
  root.className = "crowd-label";
  const name = root.appendChild(document.createElement("div"));
  name.className = "crowd-label-name";
  name.textContent = `${pin.icon} ${pin.name}`;
  const score = root.appendChild(document.createElement("span"));
  score.className = "crowd-label-score";
  score.textContent = String(pin.crowd_score);
  const level = root.appendChild(document.createElement("span"));
  level.className = "crowd-label-level";
  level.textContent = `/ 100 · ${pin.label}`;
  return root;
}

export default function CrowdMap({ pins, selectedName, onSelect }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<L.Map | null>(null);
  const markersRef = useRef<{ pin: CrowdPin; marker: L.Marker }[]>([]);
  const fittedRef = useRef(false);

  // Create the map once. The cleanup lets strict mode's second run reuse the container.
  useEffect(() => {
    if (!containerRef.current) return;
    const map = L.map(containerRef.current, { center: [19.05, 72.8777], zoom: 12 });
    map.attributionControl.setPrefix(false);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a> contributors',
    }).addTo(map);
    mapRef.current = map;
    return () => {
      map.remove();
      mapRef.current = null;
      fittedRef.current = false;
    };
  }, []);

  // Rebuild markers when the data changes.
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const group = L.layerGroup().addTo(map);
    markersRef.current = pins.map((pin) => {
      const marker = L.marker([pin.lat, pin.lng], {
        icon: dotIcon(pin, false),
      })
        .bindTooltip(labelCard(pin), {
          direction: "top",
          offset: [0, -(dotSize(pin, false) / 2 + 2)],
          opacity: 1,
          className: "crowd-tooltip",
        })
        .on("click", () => onSelect(pin.name))
        // Leaflet makes markers focusable, but Enter only works on ones with popups.
        .on("keypress", (e: L.LeafletKeyboardEvent) => {
          if (e.originalEvent.key === "Enter" || e.originalEvent.key === " ") onSelect(pin.name);
        })
        .addTo(group);
      // Not `title`: the browser would show its own tooltip on top of the label.
      marker.getElement()?.setAttribute("aria-label", `${pin.name}: ${pin.crowd_score} / 100, ${pin.label}`);
      return { pin, marker };
    });
    // Fit once, so the 90-second refresh does not undo the user's pan and zoom.
    if (pins.length > 0 && !fittedRef.current) {
      map.fitBounds(L.latLngBounds(pins.map((p) => [p.lat, p.lng])), { padding: [40, 40], animate: false });
      fittedRef.current = true;
    }
    return () => {
      group.remove();
      markersRef.current = [];
    };
  }, [pins, onSelect]);

  // Leaflet opens labels on hover and focus. This also keeps the selected marker's label open.
  // setIcon keeps the element, so keyboard focus is not lost.
  useEffect(() => {
    const cleanups = markersRef.current.map(({ pin, marker }) => {
      const selected = pin.name === selectedName;
      marker.setIcon(dotIcon(pin, selected));
      const el = marker.getElement();
      const syncLabel = () => {
        if (selected || el?.matches(":hover, :focus-visible")) marker.openTooltip();
        else marker.closeTooltip();
      };
      syncLabel();
      // These run after Leaflet's own handlers, which always close the label.
      marker.on("mouseout", syncLabel);
      el?.addEventListener("blur", syncLabel);
      return () => {
        marker.off("mouseout", syncLabel);
        el?.removeEventListener("blur", syncLabel);
      };
    });
    return () => cleanups.forEach((cleanup) => cleanup());
  }, [pins, onSelect, selectedName]);

  return (
    <>
      {/* isolation keeps Leaflet's high z-indexes below the page's overlay and info card */}
      <div ref={containerRef} className="crowd-map" style={{ width: "100%", height: "100%", isolation: "isolate" }} />
      <style>{`
        .crowd-map.leaflet-container { background: #0d1117; }
        .crowd-map .leaflet-tile-pane { filter: invert(1) hue-rotate(180deg) brightness(0.8) contrast(0.9); }
        .crowd-map .leaflet-control-attribution { background: rgba(8,12,21,0.85); color: #9CA3B8; }
        .crowd-map .leaflet-control-attribution a { color: #F0EEE8; }
        .crowd-map .crowd-dot { position: absolute; inset: 0; box-sizing: border-box; border-radius: 50%; background: var(--pin); border: 2.5px solid #080C15; box-shadow: 0 0 8px var(--glow); }
        .crowd-map .crowd-dot.is-selected { border-color: #fff; box-shadow: 0 0 22px var(--glow); }
        .crowd-map .crowd-glow { position: absolute; inset: -12px; border-radius: 50%; background: var(--glow); filter: blur(6px); animation: live-pulse 2s ease-in-out infinite; }
        .crowd-map .crowd-tooltip { padding: 0; background: none; border: 0; box-shadow: none; }
        .crowd-map .crowd-tooltip::before { display: none; }
        .crowd-map .crowd-label { background: rgba(8,12,21,0.92); border: 0.5px solid var(--pin); border-radius: 6px; padding: 4px 8px; white-space: nowrap; font-family: 'Barlow Condensed', sans-serif; line-height: 1.5; }
        .crowd-map .crowd-label-name { font-size: 11px; font-weight: 700; color: #F0EEE8; }
        .crowd-map .crowd-label-score { font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 700; color: var(--pin); margin-right: 5px; }
        .crowd-map .crowd-label-level { font-size: 9px; color: var(--pin); }
      `}</style>
    </>
  );
}
