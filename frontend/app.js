const API_URL = "/api/predict";

const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");
const out = document.getElementById("out");
const clearBtn = document.getElementById("clear");
const predictBtn = document.getElementById("predict");

let drawing = false;

function clearCanvas() {
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  out.innerHTML = '<span class="placeholder">Prediction will appear here</span>';
}

// Initialize canvas and brush settings
clearCanvas();
ctx.strokeStyle = "white";
ctx.lineWidth = 20;
ctx.lineCap = "round";
ctx.lineJoin = "round";

// Helper to handle CSS-scaled canvases accurately
function getCoords(e) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (e.clientX - rect.left) * (canvas.width / rect.width),
    y: (e.clientY - rect.top) * (canvas.height / rect.height),
  };
}

// Pointer events for mouse and touch drawing
canvas.addEventListener("pointerdown", (e) => {
  drawing = true;
  canvas.setPointerCapture(e.pointerId);
  const { x, y } = getCoords(e);
  ctx.beginPath();
  ctx.moveTo(x, y);
});

canvas.addEventListener("pointermove", (e) => {
  if (!drawing) return;
  const { x, y } = getCoords(e);
  ctx.lineTo(x, y);
  ctx.stroke();
});

canvas.addEventListener("pointerup", () => {
  drawing = false;
});

clearBtn.addEventListener("click", clearCanvas);

predictBtn.addEventListener("click", (e) => {
  e.preventDefault();
  out.innerHTML = '<span class="placeholder">Predicting...</span>';
  predictBtn.disabled = true;

  canvas.toBlob(async (blob) => {
    try {
      if (!blob) throw new Error("Failed to capture canvas image");

      const form = new FormData();
      form.append("file", blob, "digit.png");

      const res = await fetch(API_URL, {
        method: "POST",
        body: form,
      });

      if (!res.ok) throw new Error(`HTTP ${res.status}`);

      const data = await res.json();
      out.textContent =
        data.digit === null
          ? "Draw something first"
          : `${data.digit} (${(data.confidence * 100).toFixed(1)}%)`;
    } catch (err) {
      console.error(err);
      out.innerHTML = '<span class="error">Could not connect to server</span>';
    } finally {
      predictBtn.disabled = false;
    }
  }, "image/png");
});
