import type { Stroke, LassoSelection } from "../types";

//Share of a stroke's points that must be inside the loop to select it. At least half of it must be within the loop (lasso).
const INSIDE_THRESHOLD = 0.5;

// Casts a ray to the right of the point and counts how many loop edges it
// crosses. An odd count means the point is inside.
function isPointInLoop([x, y]: number[], loop: number[][]): boolean {
  let inside = false;
  for (let i = 0, j = loop.length - 1; i < loop.length; j = i++) {
    const [xi, yi] = loop[i];
    const [xj, yj] = loop[j];
    const crosses =
      yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi;
    if (crosses) inside = !inside;
  }
  return inside;
}

export function selectStrokes(strokes: Stroke[], loop: number[][]): LassoSelection {
  const selected = strokes.filter((s) => {
    const insideCount = s.points.filter((p) => isPointInLoop(p, loop)).length;
    return insideCount > s.points.length * INSIDE_THRESHOLD;
  });
  return { strokeIds: selected.map((s) => s.id) };
}

export function deleteStrokes(strokes: Stroke[], selection: LassoSelection): Stroke[] {
  return strokes.filter((s) => !selection.strokeIds.includes(s.id));
}

export function moveStrokes(
  strokes: Stroke[],
  selection: LassoSelection,
  dx: number,
  dy: number,
): Stroke[] {
  return strokes.map((s) =>
    selection.strokeIds.includes(s.id)
      ? { ...s, points: s.points.map(([x, y, pressure]) => [x + dx, y + dy, pressure]) }
      : s,
  );
}

// Changes color and/or size.
export function restyleStrokes(
  strokes: Stroke[],
  selection: LassoSelection,
  style: Partial<Pick<Stroke, "color" | "size">>,
): Stroke[] {
  return strokes.map((s) =>
    selection.strokeIds.includes(s.id) ? { ...s, ...style } : s,
  );
}

// Space between the selected ink and the box drawn around it.
const BOUNDS_PADDING = 8;

// The box around the selected strokes, or null if nothing is selected.
export function selectionBounds(strokes: Stroke[], selection: LassoSelection) {
  let left = Infinity;
  let top = Infinity;
  let right = -Infinity;
  let bottom = -Infinity;
  for (const s of strokes) {
    if (!selection.strokeIds.includes(s.id)) continue;
    // Ink extends about half the stroke size beyond the points themselves.
    const pad = s.size / 2 + BOUNDS_PADDING;
    for (const [x, y] of s.points) {
      left = Math.min(left, x - pad);
      top = Math.min(top, y - pad);
      right = Math.max(right, x + pad);
      bottom = Math.max(bottom, y + pad);
    }
  }
  if (left === Infinity) return null;
  return { x: left, y: top, width: right - left, height: bottom - top };
}
