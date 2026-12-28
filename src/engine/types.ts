
export type Stroke = {
  id: string;
  points: number[][]; // [x, y, pressure] per point
  color: string;
  size: number;
};

export type LassoSelection = {
  strokeIds: string[]; // ids of the lassoed strokes
};

export const DEFAULT_SIZE = 16;

// Wraps raw points in a new stroke with the default pen style.
export function createStroke(points: number[][]): Stroke {
  return { id: crypto.randomUUID(), points, color: "black", size: DEFAULT_SIZE };
}
