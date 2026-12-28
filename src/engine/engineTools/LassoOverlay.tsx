import type { Stroke, LassoSelection } from "../types";
import { selectionBounds } from "./lasso";

// Kept dark enough to stay legible on the white background that the ML
// service sees.
const COLORS = ["black", "crimson", "royalblue", "seagreen"];
const SIZES = [
  { label: "Thin", size: 8 },
  { label: "Medium", size: 16 },
  { label: "Thick", size: 28 },
];

interface LassoOverlayProps {
  strokes: Stroke[];
  selection: LassoSelection | null;
  loop: number[][]; // the lasso currently being drawn, empty if none
  dragging: boolean;
  onRestyle: (style: Partial<Pick<Stroke, "color" | "size">>) => void;
  onDelete: () => void;
}

// The dotted lasso line, the box around the selection, and its menu. This is
// a separate SVG on top of the canvas because the canvas SVG is what gets
// rendered to a PNG for the ML service, and none of this should be in it.
export function LassoOverlay({
  strokes,
  selection,
  loop,
  dragging,
  onRestyle,
  onDelete,
}: LassoOverlayProps) {
  const bounds = selection && selectionBounds(strokes, selection);

  return (
    <>
      <svg
        style={{
          position: "absolute",
          inset: 0,
          width: "100%",
          height: "100%",
          pointerEvents: "none",
        }}
      >
        {loop.length > 1 && (
          <polyline
            points={loop.map(([x, y]) => `${x},${y}`).join(" ")}
            fill="rgba(57, 108, 216, 0.08)"
            stroke="#396cd8"
            strokeWidth={2}
            strokeDasharray="6 5"
          />
        )}
        {bounds && (
          <rect
            {...bounds}
            rx={6}
            fill="rgba(57, 108, 216, 0.08)"
            stroke="#396cd8"
            strokeWidth={1.5}
            strokeDasharray="6 5"
          />
        )}
      </svg>
      {bounds && !dragging && (
        <div
          style={{
            position: "absolute",
            bottom: 32,
            left: "50%",
            transform: "translateX(-50%)",
            display: "flex",
            alignItems: "center",
            gap: 8,
          }}
        >
          {COLORS.map((color) => (
            <button
              key={color}
              title={color}
              aria-label={`Color ${color}`}
              onClick={() => onRestyle({ color })}
              style={{
                width: 28,
                height: 28,
                padding: 0,
                borderRadius: "50%",
                border: "2px solid white",
                background: color,
              }}
            />
          ))}
          {SIZES.map(({ label, size }) => (
            <button key={label} onClick={() => onRestyle({ size })}>
              {label}
            </button>
          ))}
          <button onClick={onDelete}>Delete</button>
        </div>
      )}
    </>
  );
}
