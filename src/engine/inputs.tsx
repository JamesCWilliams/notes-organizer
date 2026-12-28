import { getStroke } from "perfect-freehand";
import { getSvgPathFromStroke } from "./svgpathfromstroke";
import { useEffect, useRef, useState } from "react";
import { saveCanvasData, loadCanvasData, writeCanvasFile, Analysis } from "./saveCanvasData";
import { createStroke, DEFAULT_SIZE, type LassoSelection, type Stroke } from "./types";
import {
  deleteStrokes,
  moveStrokes,
  restyleStrokes,
  selectionBounds,
  selectStrokes,
} from "./engineTools/lasso";
import { useStrokeHistory } from "./useStrokeHistory";
import { LassoOverlay } from "./engineTools/LassoOverlay";


const ML_SERVICE_BASE = "http://localhost:5000";

const STROKE_OPTS = {
  thinning: 0.5,
  smoothing: 0.5,
  streamline: 0.5,
};

function strokePath({ points, size }: Pick<Stroke, "points" | "size">): string {
  return getSvgPathFromStroke(getStroke(points, { ...STROKE_OPTS, size }));
}

async function svgElementToPngDataUrl(svg: SVGSVGElement): Promise<string> {
  const { width, height } = svg.getBoundingClientRect();
  // Clone so we can add explicit dimensions without mutating the live element.
  const clone = svg.cloneNode(true) as SVGSVGElement;
  clone.setAttribute("width", String(width));
  clone.setAttribute("height", String(height));
  const svgData = new XMLSerializer().serializeToString(clone);
  const blob = new Blob([svgData], { type: "image/svg+xml" });
  const url = URL.createObjectURL(blob);

  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext("2d")!;
      ctx.fillStyle = "white";
      ctx.fillRect(0, 0, width, height);
      ctx.drawImage(img, 0, 0);
      URL.revokeObjectURL(url);
      resolve(canvas.toDataURL("image/png"));
    };
    img.onerror = reject;
    img.src = url;
  });
}
// Renders the canvas SVG to a PNG and posts it with the strokes to the ML
// service ("transcribe" or "analyze"). Returns the parsed response body;
// throws if the service is unreachable or responds with an error status.
async function postCanvas(
  endpoint: "transcribe" | "analyze",
  svg: SVGSVGElement,
  strokes: Stroke[],
) {
  const image = await svgElementToPngDataUrl(svg);
  const res = await fetch(`${ML_SERVICE_BASE}/${endpoint}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    // The service only wants the raw points, not ids or styling.
    body: JSON.stringify({ image, strokes: strokes.map((s) => s.points) }),
  });
  if (!res.ok) throw new Error(`ML service returned ${res.status}`);
  return res.json();
}

//This is where the engine will gather user inputs from mouse clicks/stylus.
export function Draw() {
  const [currentStroke, setCurrentStroke] = useState<number[][]>([]);
  const {
    strokes: completedStrokes,
    commit,
    undo,
    redo,
    canUndo,
    canRedo,
  } = useStrokeHistory();
  ("TO DO: Include this data with the PNG image.");
  const [transcription, setTranscription] = useState<string | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const svgRef = useRef<SVGSVGElement>(null);
  const [tool, setTool] = useState<"pen" | "lasso">("pen");
  const [lassoLoop, setLassoLoop] = useState<number[][]>([]);
  const [selection, setSelection] = useState<LassoSelection | null>(null);
  // Set while the selection is being dragged. The move is only a preview
  // until the pointer is released.
  const [drag, setDrag] = useState<
    { startX: number; startY: number; dx: number; dy: number } | null
  >(null);

  const visibleStrokes =
    drag && selection
      ? moveStrokes(completedStrokes, selection, drag.dx, drag.dy)
      : completedStrokes;

  function clearSelection() {
    setSelection(null);
    setLassoLoop([]);
    setDrag(null);
  }

  function deleteSelection() {
    if (!selection) return;
    commit((strokes) => deleteStrokes(strokes, selection));
    clearSelection();
  }

  // Undo/redo can remove selected strokes, so the selection is dropped too.
  function handleUndo() {
    undo();
    clearSelection();
  }

  function handleRedo() {
    redo();
    clearSelection();
  }

  // Re-registered every render so the handler always sees current state.
  useEffect(() => {
    function handleKeyDown(e: KeyboardEvent) {
      // Ignore shortcuts in the middle of a stroke, lasso or drag.
      if (currentStroke.length > 0 || lassoLoop.length > 0 || drag) return;
      const key = e.key.toLowerCase();
      if (e.ctrlKey || e.metaKey) {
        if (key === "z" || key === "y") {
          e.preventDefault();
          if (key === "y" || e.shiftKey) handleRedo();
          else handleUndo();
        }
      } else if (key === "delete" || key === "backspace") {
        deleteSelection();
      } else if (key === "escape") {
        clearSelection();
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  });

  // Pressing inside the selection box drags it; anywhere else starts a new loop.
  function startLasso(x: number, y: number) {
    const box = selection && selectionBounds(completedStrokes, selection);
    //Looks like a confusing if statement, but really just asks:
    //Did the user press inside the box around the current selection?
    //If yes, the selection starts to drag around.
    //If no, or nothing is selected, the user wants a new lasso,
    //So it drops the old selection and start a new loop with the first point.
    if (
      box &&
      x >= box.x &&
      x <= box.x + box.width &&
      y >= box.y &&
      y <= box.y + box.height
    ) {
      setDrag({ startX: x, startY: y, dx: 0, dy: 0 });
    } else {
      setSelection(null);
      setLassoLoop([[x, y]]);
    }
  }

  function moveLasso(x: number, y: number) {
    if (drag) {
      setDrag({ ...drag, dx: x - drag.startX, dy: y - drag.startY });
    } else {
      setLassoLoop((loop) => (loop.length > 0 ? [...loop, [x, y]] : loop));
    }
  }

  function finishLasso() {
    if (drag) {
      // A click without movement shouldn't add an undo step.
      if (selection && (drag.dx !== 0 || drag.dy !== 0))
        commit((strokes) => moveStrokes(strokes, selection, drag.dx, drag.dy));
      setDrag(null);
      return;
    }
    const selected = selectStrokes(completedStrokes, lassoLoop);
    setSelection(selected.strokeIds.length > 0 ? selected : null);
    setLassoLoop([]);
  }

  function handlePointerDown(e: React.PointerEvent<SVGSVGElement>) {
    e.currentTarget.setPointerCapture(e.pointerId);
    if (tool === "lasso") return startLasso(e.pageX, e.pageY);
    setCurrentStroke([[e.pageX, e.pageY, e.pressure]]);
  }

  function handlePointerMove(e: React.PointerEvent<SVGSVGElement>) {
    if (e.buttons !== 1) return;
    if (tool === "lasso") return moveLasso(e.pageX, e.pageY);
    setCurrentStroke([...currentStroke, [e.pageX, e.pageY, e.pressure]]);
  }

  function handlePointerUp() {
    if (tool === "lasso") return finishLasso();
    if (currentStroke.length === 0) return;
    const stroke = createStroke(currentStroke);
    commit((strokes) => [...strokes, stroke]);
    setCurrentStroke([]);
  }

  async function handleSave() {
    const path = await saveCanvasData(completedStrokes);
    if (!path || !svgRef.current) return;
    try {
      const data = await postCanvas("analyze", svgRef.current, completedStrokes);
      const analysis: Analysis = {
        analyzedAt: new Date().toISOString(),
        text: data.text,
        embeddings: data.embeddings,
      };
      await writeCanvasFile(path, completedStrokes, analysis);
    } catch {
      // ML service not available, file saved with analysis: null
    }
    completedStrokes.forEach((stroke, i) => {
      console.log(`stroke ${i}`);
      console.table(stroke.points.map(([x, y]) => ({ x, y })));
    });"Added this log statement for debugging purposes. Easily allows you to see the x and y coordinates of each completedStroke. Hit F12 in the Tauri app."
  }

  async function handleLoad() {
    const strokes = await loadCanvasData();
    if (!strokes) return;
    clearSelection();
    commit(() => strokes);
  }

  async function handleAnalyze() {
    if (!svgRef.current) return;
    setAnalyzing(true);
    setTranscription(null);
    try {
      const data = await postCanvas("transcribe", svgRef.current, completedStrokes);
      setTranscription(data.text);
    } catch (e) {
      setTranscription("Error: could not reach ML service.");
    } finally {
      setAnalyzing(false);
    }
  }

  const pathData = strokePath({ points: currentStroke, size: DEFAULT_SIZE });

  return (
    <div style={{ position: "relative", width: "100vw", height: "100vh" }}>
      <svg
        ref={svgRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        style={{
          touchAction: "none",
          width: "100%",
          height: "100%",
          cursor: tool === "lasso" ? "crosshair" : undefined,
        }}
      >
        {currentStroke.length > 0 && <path d={pathData} />}
        {visibleStrokes.map((stroke) => (
          <path key={stroke.id} d={strokePath(stroke)} fill={stroke.color} />
        ))}
      </svg>
      <LassoOverlay
        strokes={visibleStrokes}
        selection={selection}
        loop={lassoLoop}
        dragging={drag !== null}
        onRestyle={(style) => {
          if (selection)
            commit((strokes) => restyleStrokes(strokes, selection, style));
        }}
        onDelete={deleteSelection}
      />
      <div style={{ position: "absolute", top: 16, left: 16, display: "flex", gap: 8 }}>
        {(["pen", "lasso"] as const).map((t) => (
          <button
            key={t}
            aria-pressed={tool === t}
            onClick={() => {
              setTool(t);
              clearSelection();
            }}
            style={tool === t ? { borderColor: "#396cd8" } : undefined}
          >
            {t === "pen" ? "Pen" : "Lasso"}
          </button>
        ))}
        <button onClick={handleUndo} disabled={!canUndo} title="Undo (Ctrl+Z)">
          Undo
        </button>
        <button onClick={handleRedo} disabled={!canRedo} title="Redo (Ctrl+Y)">
          Redo
        </button>
      </div>
      <div
        style={{
          position: "absolute",
          top: 16,
          right: 16,
          display: "flex",
          flexDirection: "column",
          alignItems: "flex-end",
          gap: 8,
        }}
      >
        <button
          onClick={handleAnalyze}
          disabled={analyzing || completedStrokes.length === 0}
        >
          {analyzing ? "Analyzing…" : "Analyze"}
        </button>
        <button
          onClick={() => {
            commit(() => []);
            clearSelection();
          }}
          disabled={analyzing || completedStrokes.length === 0}
        >
          Clear
        </button>
        <button onClick={handleSave} disabled={completedStrokes.length === 0}>
          Save
        </button>
        <button onClick={handleLoad}>Load</button>
        {transcription !== null && (
          <div
            style={{
              color: "black",
              background: "white",
              border: "1px solid #ccc",
              borderRadius: 4,
              padding: "8px 12px",
              maxWidth: 300,
            }}
          >
            {transcription}
          </div>
        )}
      </div>
    </div>
  );
}
