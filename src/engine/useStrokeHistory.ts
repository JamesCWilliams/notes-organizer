import { useState } from "react";
import type { Stroke } from "./types";

interface History {
  past: Stroke[][]; // oldest first
  present: Stroke[];
  future: Stroke[][]; // next redo first
}

// Holds the canvas strokes along with undo/redo. Edits never modify strokes in
// place, so each step is just a reference to the previous list, not a copy.
export function useStrokeHistory() {
  const [history, setHistory] = useState<History>({
    past: [],
    present: [],
    future: [],
  });

  // Applies an edit as one undoable step.
  function commit(edit: (strokes: Stroke[]) => Stroke[]) {
    setHistory(({ past, present }) => ({
      past: [...past, present],
      present: edit(present),
      future: [],
    }));
  }

  function undo() {
    setHistory((h) => {
      if (h.past.length === 0) return h;
      return {
        past: h.past.slice(0, -1),
        present: h.past[h.past.length - 1],
        future: [h.present, ...h.future],
      };
    });
  }

  function redo() {
    setHistory((h) => {
      if (h.future.length === 0) return h;
      return {
        past: [...h.past, h.present],
        present: h.future[0],
        future: h.future.slice(1),
      };
    });
  }

  return {
    strokes: history.present,
    commit,
    undo,
    redo,
    canUndo: history.past.length > 0,
    canRedo: history.future.length > 0,
  };
}
