#!/usr/bin/env python3
"""
Web-based dual-gripper annotation tool with draggable bounding boxes.
Annotates LEFT and RIGHT gripper per frame for DETR training.

Run: python3 web_annotate.py
Then open: http://localhost:5000

Workflow per frame:
  1. Select "Left" or "Right" mode (buttons or L/R keys)
  2. Drag on canvas to draw bounding box for that gripper
  3. Adjust box by dragging edges/corners
  4. Press 'S' to save both | 'N' to skip | 'C' to clear

COCO categories:
  id=1  name="left_gripper"
  id=2  name="right_gripper"
"""
import json
import base64
from pathlib import Path
from flask import Flask, render_template_string, request, jsonify
import cv2
import numpy as np

app = Flask(__name__)

ANN_DIR   = Path("/mnt/vepfs01/output/klayzhou/data_preparation/annotations")
IMG_DIR   = ANN_DIR / "images"
JSON_PATH = ANN_DIR / "gripper_annotations.json"

# Training frames directory
FRAMES_DIR = Path("/mnt/vepfs01/output/klayzhou/data_preparation/training_frames")

# Load or create annotations
if JSON_PATH.exists():
    with open(JSON_PATH) as f:
        coco = json.load(f)
    coco["categories"] = [
        {"id": 1, "name": "left_gripper",  "supercategory": "robot"},
        {"id": 2, "name": "right_gripper", "supercategory": "robot"},
    ]
else:
    coco = {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": 1, "name": "left_gripper",  "supercategory": "robot"},
            {"id": 2, "name": "right_gripper", "supercategory": "robot"},
        ],
    }

# Build frame list from training_frames directory
frame_list = []
if FRAMES_DIR.exists():
    for img_path in sorted(FRAMES_DIR.glob("dataset*.png")):
        frame_list.append({"path": str(img_path), "name": img_path.name})

# Track already-annotated filenames to allow resuming
annotated_names = {img["file_name"] for img in coco["images"]}
frame_list = [f for f in frame_list if f["name"] not in annotated_names]

current_idx = 0

HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html>
<head>
    <title>Dual-Gripper Annotation</title>
    <style>
        * { box-sizing: border-box; }
        body { font-family: Arial; margin: 0; background: #1a1a2e; color: #eee; }
        #container { max-width: 1600px; margin: 0 auto; padding: 16px; }
        h1 { text-align: center; color: #e94560; margin: 8px 0; font-size: 22px; }

        .top-bar { display: flex; align-items: center; justify-content: space-between;
                   flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
        .info { font-size: 15px; color: #aaa; }

        .mode-bar { display: flex; gap: 10px; align-items: center; justify-content: center;
                    margin: 8px 0; }
        .mode-btn { padding: 10px 28px; font-size: 16px; font-weight: bold; border: 3px solid;
                    border-radius: 6px; cursor: pointer; background: transparent; transition: all .15s; }
        .mode-btn.left  { border-color: #4488ff; color: #4488ff; }
        .mode-btn.right { border-color: #ff4444; color: #ff4444; }
        .mode-btn.active.left  { background: #4488ff; color: white; }
        .mode-btn.active.right { background: #ff4444; color: white; }

        #hint { text-align: center; font-size: 15px; color: #aaa; min-height: 22px; margin: 4px 0; }

        #canvas-wrap { position: relative; display: flex; justify-content: center; }
        #canvas { border: 2px solid #444; cursor: crosshair; display: block;
                  max-width: 100%; }

        .controls { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap;
                    margin: 10px 0; }
        button { padding: 9px 20px; font-size: 15px; cursor: pointer; border: none;
                 border-radius: 4px; }
        .btn-save  { background: #4CAF50; color: white; font-weight: bold; }
        .btn-skip  { background: #ff9800; color: white; }
        .btn-clear { background: #e94560; color: white; }
        .btn-nav   { background: #0f3460; color: white; }

        #status { text-align: center; font-size: 15px; min-height: 24px; margin: 6px 0; }

        .legend { display: flex; justify-content: center; gap: 30px; margin: 6px 0; font-size: 14px; }
        .legend-item { display: flex; align-items: center; gap: 6px; }
        .dot { width: 14px; height: 14px; border-radius: 3px; display: inline-block; }
        .dot-left  { background: #4488ff; }
        .dot-right { background: #ff4444; }

        .shortcut-hint { text-align: center; font-size: 12px; color: #666; margin-top: 4px; }
    </style>
</head>
<body>
<div id="container">
    <h1>Dual-Gripper Annotation</h1>

    <div class="top-bar">
        <div class="info" id="progress">Frame 0 / 0</div>
        <div class="info" id="frame_name">-</div>
        <div class="info" id="ann_count">Annotations: 0</div>
    </div>

    <div class="mode-bar">
        <button class="mode-btn left active" id="btnLeft"  onclick="setMode('left')">
            ◀ Left Gripper (L)
        </button>
        <button class="mode-btn right"       id="btnRight" onclick="setMode('right')">
            Right Gripper (R) ▶
        </button>
    </div>

    <div id="hint">Drag on image to draw LEFT gripper bounding box</div>

    <div id="canvas-wrap">
        <canvas id="canvas"></canvas>
    </div>

    <div class="legend">
        <div class="legend-item"><span class="dot dot-left"></span> Left gripper (class 1)</div>
        <div class="legend-item"><span class="dot dot-right"></span> Right gripper (class 2)</div>
    </div>

    <div class="controls">
        <button class="btn-nav"   onclick="prevFrame()">← Prev</button>
        <button class="btn-skip"  onclick="skipFrame()">Skip (N)</button>
        <button class="btn-clear" onclick="clearBoxes()">Clear (C)</button>
        <button class="btn-save"  onclick="saveAnnotation()">Save (S)</button>
        <button class="btn-nav"   onclick="nextFrame()">Next →</button>
    </div>

    <div id="status"></div>
    <div class="shortcut-hint">
        L = Left mode &nbsp;|&nbsp; R = Right mode &nbsp;|&nbsp;
        S = Save &nbsp;|&nbsp; N = Skip &nbsp;|&nbsp; C = Clear &nbsp;|&nbsp;
        ← → = Navigate &nbsp;|&nbsp; Del = Delete selected box
    </div>
</div>

<script>
const canvas  = document.getElementById('canvas');
const ctx     = canvas.getContext('2d');

const COLOR_LEFT  = '#4488ff';
const COLOR_RIGHT = '#ff4444';
const HANDLE_SIZE = 8;

let currentImage = null;
let frameData    = null;
let mode         = 'left';   // 'left' | 'right'

// Boxes: {left: {x,y,w,h} or null, right: {x,y,w,h} or null}
let boxes = { left: null, right: null };

// Drag state
let dragState = null;
// dragState = {
//   type: 'draw' | 'move' | 'resize',
//   side: 'left' | 'right',
//   startX, startY,
//   origBox: {x,y,w,h},   // for move/resize
//   handle: 'nw'|'n'|'ne'|'e'|'se'|'s'|'sw'|'w'  // for resize
// }

let selectedSide = null;  // which box is selected for delete

// ── Mode ──────────────────────────────────────────────────────────────────────
function setMode(m) {
    mode = m;
    document.getElementById('btnLeft').classList.toggle('active', m === 'left');
    document.getElementById('btnRight').classList.toggle('active', m === 'right');
    updateHint();
}

function updateHint() {
    const side = mode === 'left' ? 'LEFT' : 'RIGHT';
    const color = mode === 'left' ? COLOR_LEFT : COLOR_RIGHT;
    const box = boxes[mode];
    let msg;
    if (!box) {
        msg = `Drag on image to draw <b style="color:${color}">${side}</b> gripper bounding box`;
    } else {
        msg = `<b style="color:${color}">${side}</b> box set — drag to adjust, or switch mode`;
    }
    document.getElementById('hint').innerHTML = msg;
}

// ── Canvas helpers ────────────────────────────────────────────────────────────
function canvasCoords(e) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width  / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
        x: (e.clientX - rect.left)  * scaleX,
        y: (e.clientY - rect.top)   * scaleY,
    };
}

function normalizeBox(x1, y1, x2, y2) {
    return {
        x: Math.min(x1, x2),
        y: Math.min(y1, y2),
        w: Math.abs(x2 - x1),
        h: Math.abs(y2 - y1),
    };
}

function clampBox(box) {
    const x = Math.max(0, Math.min(box.x, canvas.width  - box.w));
    const y = Math.max(0, Math.min(box.y, canvas.height - box.h));
    const w = Math.min(box.w, canvas.width);
    const h = Math.min(box.h, canvas.height);
    return {x, y, w, h};
}

// Returns handle name if (px,py) is near a handle of box, else null
function hitHandle(box, px, py) {
    if (!box) return null;
    const hs = HANDLE_SIZE;
    const handles = {
        nw: [box.x,           box.y          ],
        n:  [box.x + box.w/2, box.y          ],
        ne: [box.x + box.w,   box.y          ],
        e:  [box.x + box.w,   box.y + box.h/2],
        se: [box.x + box.w,   box.y + box.h  ],
        s:  [box.x + box.w/2, box.y + box.h  ],
        sw: [box.x,           box.y + box.h  ],
        w:  [box.x,           box.y + box.h/2],
    };
    for (const [name, [hx, hy]] of Object.entries(handles)) {
        if (Math.abs(px - hx) <= hs && Math.abs(py - hy) <= hs) return name;
    }
    return null;
}

function insideBox(box, px, py) {
    if (!box) return false;
    return px >= box.x && px <= box.x + box.w &&
           py >= box.y && py <= box.y + box.h;
}

// ── Draw ──────────────────────────────────────────────────────────────────────
function drawBox(box, color, label, selected) {
    if (!box || box.w < 2 || box.h < 2) return;
    const {x, y, w, h} = box;

    // Box
    ctx.strokeStyle = color;
    ctx.lineWidth   = selected ? 3 : 2;
    ctx.setLineDash(selected ? [] : []);
    ctx.strokeRect(x, y, w, h);

    // Fill (semi-transparent)
    ctx.fillStyle = color + '22';
    ctx.fillRect(x, y, w, h);

    // Label background
    ctx.font = 'bold 13px Arial';
    const tw = ctx.measureText(label).width + 8;
    ctx.fillStyle = color;
    ctx.fillRect(x, y - 20, tw, 20);
    ctx.fillStyle = 'white';
    ctx.fillText(label, x + 4, y - 5);

    // Centroid
    const cx = x + w / 2, cy = y + h / 2;
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(cx - 10, cy); ctx.lineTo(cx + 10, cy);
    ctx.moveTo(cx, cy - 10); ctx.lineTo(cx, cy + 10);
    ctx.stroke();

    // Handles
    if (selected) {
        const hs = HANDLE_SIZE;
        const pts = [
            [x,       y      ], [x+w/2, y      ], [x+w,   y      ],
            [x+w,     y+h/2  ], [x+w,   y+h    ], [x+w/2, y+h    ],
            [x,       y+h    ], [x,     y+h/2  ],
        ];
        ctx.fillStyle = color;
        for (const [hx, hy] of pts) {
            ctx.fillRect(hx - hs/2, hy - hs/2, hs, hs);
        }
    }
}

function redraw() {
    if (!currentImage) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(currentImage, 0, 0);
    drawBox(boxes.left,  COLOR_LEFT,  'LEFT',  selectedSide === 'left');
    drawBox(boxes.right, COLOR_RIGHT, 'RIGHT', selectedSide === 'right');
}

// ── Mouse events ──────────────────────────────────────────────────────────────
canvas.addEventListener('mousedown', (e) => {
    const {x, y} = canvasCoords(e);

    // Check handles on existing boxes (priority: selected side first)
    for (const side of [selectedSide, 'left', 'right'].filter(Boolean)) {
        const box = boxes[side];
        if (!box) continue;
        const handle = hitHandle(box, x, y);
        if (handle) {
            selectedSide = side;
            dragState = { type: 'resize', side, startX: x, startY: y,
                          origBox: {...box}, handle };
            redraw();
            return;
        }
        if (insideBox(box, x, y)) {
            selectedSide = side;
            dragState = { type: 'move', side, startX: x, startY: y,
                          origBox: {...box} };
            redraw();
            return;
        }
    }

    // Start drawing new box in current mode
    selectedSide = mode;
    dragState = { type: 'draw', side: mode, startX: x, startY: y };
    boxes[mode] = null;
    redraw();
});

canvas.addEventListener('mousemove', (e) => {
    if (!dragState) {
        // Update cursor
        const {x, y} = canvasCoords(e);
        let cursor = 'crosshair';
        for (const side of ['left', 'right']) {
            const box = boxes[side];
            if (!box) continue;
            if (hitHandle(box, x, y)) { cursor = 'nwse-resize'; break; }
            if (insideBox(box, x, y)) { cursor = 'move'; break; }
        }
        canvas.style.cursor = cursor;
        return;
    }

    const {x, y} = canvasCoords(e);
    const ds = dragState;

    if (ds.type === 'draw') {
        boxes[ds.side] = normalizeBox(ds.startX, ds.startY, x, y);
    } else if (ds.type === 'move') {
        const dx = x - ds.startX, dy = y - ds.startY;
        boxes[ds.side] = clampBox({
            x: ds.origBox.x + dx, y: ds.origBox.y + dy,
            w: ds.origBox.w,      h: ds.origBox.h,
        });
    } else if (ds.type === 'resize') {
        const ob = ds.origBox;
        let {x: bx, y: by, w: bw, h: bh} = ob;
        const dx = x - ds.startX, dy = y - ds.startY;
        const h = ds.handle;
        if (h.includes('e')) bw = Math.max(10, ob.w + dx);
        if (h.includes('s')) bh = Math.max(10, ob.h + dy);
        if (h.includes('w')) { bx = ob.x + dx; bw = Math.max(10, ob.w - dx); }
        if (h.includes('n')) { by = ob.y + dy; bh = Math.max(10, ob.h - dy); }
        boxes[ds.side] = clampBox({x: bx, y: by, w: bw, h: bh});
    }

    redraw();
});

canvas.addEventListener('mouseup', () => {
    if (dragState) {
        // Discard tiny accidental draws
        const box = boxes[dragState.side];
        if (dragState.type === 'draw' && box && (box.w < 5 || box.h < 5)) {
            boxes[dragState.side] = null;
        }
        dragState = null;
        updateHint();
        redraw();
    }
});

canvas.addEventListener('mouseleave', () => { dragState = null; });

// ── Frame loading ─────────────────────────────────────────────────────────────
function loadFrame() {
    fetch('/get_frame')
        .then(r => r.json())
        .then(data => {
            if (data.done) {
                document.getElementById('status').innerHTML =
                    '<b style="color:#4CAF50">All frames annotated!</b>';
                return;
            }
            frameData = data;
            const img = new Image();
            img.onload = function() {
                canvas.width  = img.width;
                canvas.height = img.height;
                currentImage  = img;
                boxes = { left: null, right: null };
                selectedSide  = null;
                dragState     = null;
                setMode('left');
                redraw();
                updateInfo();
            };
            img.src = 'data:image/png;base64,' + data.image;
        });
}

function updateInfo() {
    if (!frameData) return;
    document.getElementById('progress').textContent =
        'Frame ' + (frameData.current + 1) + ' / ' + frameData.total;
    document.getElementById('frame_name').textContent = frameData.name || '';
    document.getElementById('ann_count').textContent =
        'Annotations: ' + (frameData.ann_count || 0);
}

// ── Actions ───────────────────────────────────────────────────────────────────
function clearBoxes() {
    boxes = { left: null, right: null };
    selectedSide = null;
    updateHint();
    redraw();
}

function saveAnnotation() {
    if (!boxes.left && !boxes.right) {
        alert('Please draw at least one bounding box!');
        return;
    }
    fetch('/save', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
            left:  boxes.left  ? {x: Math.round(boxes.left.x),  y: Math.round(boxes.left.y),
                                   w: Math.round(boxes.left.w),  h: Math.round(boxes.left.h)}  : null,
            right: boxes.right ? {x: Math.round(boxes.right.x), y: Math.round(boxes.right.y),
                                   w: Math.round(boxes.right.w), h: Math.round(boxes.right.h)} : null,
        })
    })
    .then(r => r.json())
    .then(data => {
        document.getElementById('status').innerHTML =
            '<span style="color:#4CAF50">&#10003; Saved (total: ' + data.count + ' images)</span>';
        setTimeout(() => loadFrame(), 400);
    });
}

function skipFrame() {
    fetch('/skip', {method: 'POST'}).then(() => {
        document.getElementById('status').innerHTML =
            '<span style="color:#ff9800">&#8856; Skipped</span>';
        setTimeout(() => loadFrame(), 300);
    });
}

function nextFrame() {
    fetch('/next', {method: 'POST'}).then(() => loadFrame());
}

function prevFrame() {
    fetch('/prev', {method: 'POST'}).then(() => loadFrame());
}

// ── Keyboard ──────────────────────────────────────────────────────────────────
document.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT') return;
    if (e.key === 's' || e.key === 'S') saveAnnotation();
    if (e.key === 'n' || e.key === 'N') skipFrame();
    if (e.key === 'c' || e.key === 'C') clearBoxes();
    if (e.key === 'l' || e.key === 'L') setMode('left');
    if (e.key === 'r' || e.key === 'R') setMode('right');
    if (e.key === 'ArrowLeft')  prevFrame();
    if (e.key === 'ArrowRight') nextFrame();
    if (e.key === 'Delete' || e.key === 'Backspace') {
        if (selectedSide) { boxes[selectedSide] = null; selectedSide = null;
                            updateHint(); redraw(); }
    }
});

loadFrame();
</script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/get_frame')
def get_frame():
    global current_idx
    if current_idx >= len(frame_list):
        return jsonify({"done": True})

    item = frame_list[current_idx]
    img_path = Path(item["path"])

    if not img_path.exists():
        return jsonify({"done": False, "error": "file_not_found",
                        "name": item["name"], "current": current_idx,
                        "total": len(frame_list), "image": "", "ann_count": len(coco["images"])})

    with open(img_path, "rb") as f:
        img_base64 = base64.b64encode(f.read()).decode('utf-8')

    return jsonify({
        "image":     img_base64,
        "name":      item["name"],
        "current":   current_idx,
        "total":     len(frame_list),
        "done":      False,
        "ann_count": len(coco["images"]),
    })


@app.route('/save', methods=['POST'])
def save():
    global current_idx, coco
    data = request.json  # {"left": {x,y,w,h} or null, "right": {x,y,w,h} or null}

    item     = frame_list[current_idx]
    img_path = Path(item["path"])

    if not img_path.exists():
        current_idx += 1
        return jsonify({"success": False, "error": "file_not_found"})

    # Copy image to annotations/images/
    import shutil
    IMG_DIR.mkdir(exist_ok=True)
    dest = IMG_DIR / item["name"]
    if not dest.exists():
        shutil.copy2(str(img_path), str(dest))

    # Get image dimensions
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]

    image_id = len(coco["images"]) + 1
    coco["images"].append({
        "id":        image_id,
        "file_name": item["name"],
        "width":     w,
        "height":    h,
    })

    def add_ann(box_data, category_id):
        if not box_data:
            return
        bx, by, bw, bh = box_data["x"], box_data["y"], box_data["w"], box_data["h"]
        cx = bx + bw / 2
        cy = by + bh / 2
        ann_id = len(coco["annotations"]) + 1
        coco["annotations"].append({
            "id":          ann_id,
            "image_id":    image_id,
            "category_id": category_id,
            "bbox":        [bx, by, bw, bh],
            "area":        bw * bh,
            "iscrowd":     0,
            "centroid":    [cx, cy],
        })

    add_ann(data.get("left"),  1)  # left_gripper
    add_ann(data.get("right"), 2)  # right_gripper

    with open(JSON_PATH, 'w') as f:
        json.dump(coco, f, indent=2)

    current_idx += 1
    return jsonify({"success": True, "count": len(coco["images"])})


@app.route('/skip', methods=['POST'])
def skip():
    global current_idx
    current_idx += 1
    return jsonify({"success": True})


@app.route('/next', methods=['POST'])
def next_frame():
    global current_idx
    current_idx = min(current_idx + 1, len(frame_list) - 1)
    return jsonify({"success": True})


@app.route('/prev', methods=['POST'])
def prev_frame():
    global current_idx
    current_idx = max(current_idx - 1, 0)
    return jsonify({"success": True})


if __name__ == '__main__':
    print(f"\n{'='*60}")
    print(f"Dual-Gripper Annotation Tool (Drag-to-Draw)")
    print(f"{'='*60}")
    print(f"Total frames to annotate: {len(frame_list)}")
    print(f"Already annotated: {len(coco['images'])} images")
    print(f"\nOpen: http://localhost:5000")
    print(f"SSH:  ssh -L 5000:localhost:5000 <server>")
    print(f"\nControls:")
    print(f"  L / R        — switch to Left / Right gripper mode")
    print(f"  Drag canvas  — draw bounding box")
    print(f"  Drag box     — move box")
    print(f"  Drag handles — resize box")
    print(f"  S            — save & next")
    print(f"  N            — skip frame")
    print(f"  C            — clear all boxes")
    print(f"  Del          — delete selected box")
    print(f"  ← →          — navigate frames")
    print(f"{'='*60}\n")

    app.run(host='0.0.0.0', port=5000, debug=False)
