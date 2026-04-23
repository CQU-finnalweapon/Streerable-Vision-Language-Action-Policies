#!/usr/bin/env python3
"""
Web-based annotation re-labeling tool.
- Adjust bounding boxes (drag to move, drag handles to resize)
- Click to set centroid
- Delete annotations
- Save updates back to JSON

Run: python3 web_annotate.py
Then open: http://localhost:5000
"""
import json
import base64
import shutil
from pathlib import Path
from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

ANN_DIR   = Path(__file__).parent / "annotations"
IMG_DIR   = ANN_DIR / "images"
JSON_PATH = ANN_DIR / "gripper_annotations.json"
BACKUP_PATH = ANN_DIR / "gripper_annotations_backup.json"
PROGRESS_PATH = ANN_DIR / "annotation_progress.json"

with open(JSON_PATH) as f:
    coco = json.load(f)

# Backup original
if not BACKUP_PATH.exists():
    shutil.copy2(str(JSON_PATH), str(BACKUP_PATH))

# Build image_id -> annotations mapping
ann_by_image = {}
for ann in coco["annotations"]:
    ann_by_image.setdefault(ann["image_id"], []).append(ann)

# Build image list with their annotations
image_list = []
for img in coco["images"]:
    image_list.append({
        "id": img["id"],
        "file_name": img["file_name"],
        "width": img["width"],
        "height": img["height"],
        "annotations": ann_by_image.get(img["id"], []),
    })

# Load progress (resume from last saved position)
current_idx = 0
if PROGRESS_PATH.exists():
    try:
        with open(PROGRESS_PATH) as f:
            progress = json.load(f)
            current_idx = progress.get("current_idx", 0)
            # Clamp to valid range
            current_idx = max(0, min(current_idx, len(image_list) - 1))
    except:
        current_idx = 0

HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html>
<head>
    <title>Annotation Re-labeling Tool</title>
    <style>
        * { box-sizing: border-box; }
        body { font-family: Arial; margin: 0; background: #1a1a2e; color: #eee; }
        #container { max-width: 1600px; margin: 0 auto; padding: 16px; }
        h1 { text-align: center; color: #e94560; margin: 8px 0; font-size: 22px; }

        .top-bar { display: flex; align-items: center; justify-content: space-between;
                   flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
        .info { font-size: 15px; color: #aaa; }

        .mode-bar { display: flex; gap: 10px; align-items: center; justify-content: center; margin: 8px 0; }
        .mode-btn { padding: 8px 20px; font-size: 14px; font-weight: bold; border: 2px solid;
                    border-radius: 6px; cursor: pointer; background: transparent; transition: all .15s; }
        .mode-btn.adjust { border-color: #4488ff; color: #4488ff; }
        .mode-btn.centroid { border-color: #ffff00; color: #ffff00; }
        .mode-btn.active.adjust { background: #4488ff; color: white; }
        .mode-btn.active.centroid { background: #ffff00; color: black; }

        #hint { text-align: center; font-size: 15px; color: #4CAF50; min-height: 22px; margin: 8px 0; }

        #canvas-wrap { position: relative; display: flex; justify-content: center; }
        #canvas { border: 2px solid #444; cursor: crosshair; display: block; max-width: 100%; }

        .controls { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; margin: 10px 0; }
        button { padding: 9px 20px; font-size: 15px; cursor: pointer; border: none; border-radius: 4px; }
        .btn-save  { background: #4CAF50; color: white; font-weight: bold; }
        .btn-delete { background: #e94560; color: white; }
        .btn-nav   { background: #0f3460; color: white; }

        #status { text-align: center; font-size: 15px; min-height: 24px; margin: 6px 0; }

        .legend { display: flex; justify-content: center; gap: 30px; margin: 6px 0; font-size: 14px; }
        .legend-item { display: flex; align-items: center; gap: 6px; }
        .dot { width: 14px; height: 14px; border-radius: 3px; display: inline-block; }
        .dot-left  { background: #4488ff; }
        .dot-right { background: #ff4444; }
        .dot-centroid { background: #ffff00; }

        .shortcut-hint { text-align: center; font-size: 12px; color: #666; margin-top: 4px; }
    </style>
</head>
<body>
<div id="container">
    <h1>Annotation Re-labeling Tool</h1>

    <div class="top-bar">
        <div class="info" id="progress">Frame 0 / 0</div>
        <div class="info" id="frame_name">-</div>
        <div class="info" id="save_status">-</div>
    </div>

    <div class="mode-bar">
        <button class="mode-btn adjust active" id="btnAdjust" onclick="setMode('adjust')">
            Adjust Box (A)
        </button>
        <button class="mode-btn centroid" id="btnCentroid" onclick="setMode('centroid')">
            Set Centroid (C)
        </button>
    </div>

    <div id="hint">Drag bbox to move, drag handles to resize</div>

    <div id="canvas-wrap">
        <canvas id="canvas"></canvas>
    </div>

    <div class="legend">
        <div class="legend-item"><span class="dot dot-left"></span> Left gripper</div>
        <div class="legend-item"><span class="dot dot-right"></span> Right gripper</div>
        <div class="legend-item"><span class="dot dot-centroid"></span> Centroid</div>
    </div>

    <div class="controls">
        <button class="btn-nav"  onclick="prevFrame()">← Prev</button>
        <button class="btn-delete" onclick="deleteSelected()">Delete (Del)</button>
        <button class="btn-save" onclick="saveAnnotation()">Save (S)</button>
        <button class="btn-nav"  onclick="nextFrame()">Next →</button>
    </div>

    <div id="status"></div>
    <div class="shortcut-hint">
        A = Adjust mode &nbsp;|&nbsp; C = Centroid mode &nbsp;|&nbsp;
        S = Save &nbsp;|&nbsp; Del = Delete selected &nbsp;|&nbsp; ← → = Navigate
    </div>
</div>

<script>
const canvas = document.getElementById('canvas');
const ctx    = canvas.getContext('2d');

const COLOR_LEFT  = '#4488ff';
const COLOR_RIGHT = '#ff4444';
const COLOR_CENTROID = '#ffff00';
const HANDLE_SIZE = 8;

let currentImage = null;
let frameData    = null;
let mode         = 'adjust';  // 'adjust' | 'centroid'
let annotations  = [];  // [{ann_id, category_id, bbox:[x,y,w,h], centroid:[cx,cy], modified:bool}, ...]
let selectedIdx  = null;
let dragState    = null;
// dragState = { type: 'move'|'resize', idx, startX, startY, origBox, handle }

function canvasCoords(e) {
    const rect = canvas.getBoundingClientRect();
    return {
        x: (e.clientX - rect.left) * (canvas.width / rect.width),
        y: (e.clientY - rect.top)  * (canvas.height / rect.height),
    };
}

function setMode(m) {
    mode = m;
    document.getElementById('btnAdjust').classList.toggle('active', m === 'adjust');
    document.getElementById('btnCentroid').classList.toggle('active', m === 'centroid');
    updateHint();
}

function updateHint() {
    const el = document.getElementById('hint');
    if (mode === 'adjust') {
        el.innerHTML = 'Drag bbox to move, drag handles to resize, click to select';
        el.style.color = '#4488ff';
    } else {
        el.innerHTML = 'Click inside bbox to set new centroid';
        el.style.color = '#ffff00';
    }
}

function colorForCat(cat) { return cat === 1 ? COLOR_LEFT : COLOR_RIGHT; }
function labelForCat(cat) { return cat === 1 ? 'LEFT' : 'RIGHT'; }

function normalizeBox(x1, y1, x2, y2) {
    return {
        x: Math.min(x1, x2), y: Math.min(y1, y2),
        w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    };
}

function clampBox(box) {
    const x = Math.max(0, Math.min(box.x, canvas.width - box.w));
    const y = Math.max(0, Math.min(box.y, canvas.height - box.h));
    const w = Math.min(box.w, canvas.width);
    const h = Math.min(box.h, canvas.height);
    return {x, y, w, h};
}

function hitHandle(box, px, py) {
    if (!box) return null;
    const [bx, by, bw, bh] = box;
    const hs = HANDLE_SIZE;
    const handles = {
        nw: [bx, by], n: [bx+bw/2, by], ne: [bx+bw, by],
        e: [bx+bw, by+bh/2], se: [bx+bw, by+bh], s: [bx+bw/2, by+bh],
        sw: [bx, by+bh], w: [bx, by+bh/2],
    };
    for (const [name, [hx, hy]] of Object.entries(handles)) {
        if (Math.abs(px - hx) <= hs && Math.abs(py - hy) <= hs) return name;
    }
    return null;
}

function insideBox(box, px, py) {
    if (!box) return false;
    const [bx, by, bw, bh] = box;
    return px >= bx && px <= bx + bw && py >= by && py <= by + bh;
}

function drawBox(ann, idx) {
    const [bx, by, bw, bh] = ann.bbox;
    const color = colorForCat(ann.category_id);
    const selected = (idx === selectedIdx);

    // Box
    ctx.strokeStyle = color;
    ctx.lineWidth = selected ? 3 : 2;
    ctx.strokeRect(bx, by, bw, bh);
    ctx.fillStyle = color + '22';
    ctx.fillRect(bx, by, bw, bh);

    // Label
    ctx.font = 'bold 13px Arial';
    const label = labelForCat(ann.category_id) + (ann.modified ? ' *' : '');
    const tw = ctx.measureText(label).width + 8;
    ctx.fillStyle = color;
    ctx.fillRect(bx, by - 20, tw, 20);
    ctx.fillStyle = 'white';
    ctx.fillText(label, bx + 4, by - 5);

    // Centroid
    if (ann.centroid) {
        const [cx, cy] = ann.centroid;
        ctx.strokeStyle = COLOR_CENTROID;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(cx - 12, cy); ctx.lineTo(cx + 12, cy);
        ctx.moveTo(cx, cy - 12); ctx.lineTo(cx, cy + 12);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(cx, cy, 6, 0, Math.PI * 2);
        ctx.stroke();
    }

    // Handles (if selected)
    if (selected) {
        const hs = HANDLE_SIZE;
        const pts = [
            [bx, by], [bx+bw/2, by], [bx+bw, by],
            [bx+bw, by+bh/2], [bx+bw, by+bh], [bx+bw/2, by+bh],
            [bx, by+bh], [bx, by+bh/2],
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
    annotations.forEach((ann, idx) => drawBox(ann, idx));
}

// Mouse events
canvas.addEventListener('mousedown', (e) => {
    const {x, y} = canvasCoords(e);

    if (mode === 'centroid') {
        // Find smallest bbox containing click
        let best = null, bestArea = Infinity, bestIdx = null;
        annotations.forEach((ann, idx) => {
            if (insideBox(ann.bbox, x, y)) {
                const [bx, by, bw, bh] = ann.bbox;
                const area = bw * bh;
                if (area < bestArea) { best = ann; bestArea = area; bestIdx = idx; }
            }
        });
        if (best) {
            best.centroid = [Math.round(x * 10) / 10, Math.round(y * 10) / 10];
            best.modified = true;
            selectedIdx = bestIdx;
            redraw();
        }
        return;
    }

    // Adjust mode: check handles first, then move
    if (selectedIdx !== null) {
        const ann = annotations[selectedIdx];
        const handle = hitHandle(ann.bbox, x, y);
        if (handle) {
            dragState = {
                type: 'resize', idx: selectedIdx, startX: x, startY: y,
                origBox: [...ann.bbox], handle
            };
            return;
        }
        if (insideBox(ann.bbox, x, y)) {
            dragState = {
                type: 'move', idx: selectedIdx, startX: x, startY: y,
                origBox: [...ann.bbox]
            };
            return;
        }
    }

    // Select a box
    for (let i = annotations.length - 1; i >= 0; i--) {
        if (insideBox(annotations[i].bbox, x, y)) {
            selectedIdx = i;
            redraw();
            return;
        }
    }
    selectedIdx = null;
    redraw();
});

canvas.addEventListener('mousemove', (e) => {
    if (!dragState) {
        const {x, y} = canvasCoords(e);
        let cursor = 'crosshair';
        if (mode === 'adjust' && selectedIdx !== null) {
            const ann = annotations[selectedIdx];
            if (hitHandle(ann.bbox, x, y)) cursor = 'nwse-resize';
            else if (insideBox(ann.bbox, x, y)) cursor = 'move';
        }
        canvas.style.cursor = cursor;
        return;
    }

    const {x, y} = canvasCoords(e);
    const ds = dragState;
    const ann = annotations[ds.idx];

    if (ds.type === 'move') {
        const dx = x - ds.startX, dy = y - ds.startY;
        const [bx, by, bw, bh] = ds.origBox;
        const newBox = clampBox({x: bx + dx, y: by + dy, w: bw, h: bh});
        ann.bbox = [newBox.x, newBox.y, newBox.w, newBox.h];
        ann.modified = true;
    } else if (ds.type === 'resize') {
        const [bx, by, bw, bh] = ds.origBox;
        let nx = bx, ny = by, nw = bw, nh = bh;
        const dx = x - ds.startX, dy = y - ds.startY;
        const h = ds.handle;
        if (h.includes('e')) nw = Math.max(10, bw + dx);
        if (h.includes('s')) nh = Math.max(10, bh + dy);
        if (h.includes('w')) { nx = bx + dx; nw = Math.max(10, bw - dx); }
        if (h.includes('n')) { ny = by + dy; nh = Math.max(10, bh - dy); }
        const newBox = clampBox({x: nx, y: ny, w: nw, h: nh});
        ann.bbox = [newBox.x, newBox.y, newBox.w, newBox.h];
        ann.modified = true;
    }

    redraw();
});

canvas.addEventListener('mouseup', () => { dragState = null; });
canvas.addEventListener('mouseleave', () => { dragState = null; });

// Frame loading
function loadFrame() {
    fetch('/get_frame')
        .then(r => r.json())
        .then(data => {
            if (data.error) {
                document.getElementById('status').innerHTML =
                    '<b style="color:red">' + data.error + '</b>';
                return;
            }
            frameData = data;
            const img = new Image();
            img.onload = function() {
                canvas.width  = img.width;
                canvas.height = img.height;
                currentImage  = img;
                annotations = data.annotations.map(a => ({
                    ann_id: a.ann_id,
                    category_id: a.category_id,
                    bbox: [...a.bbox],
                    centroid: a.centroid ? [...a.centroid] : null,
                    modified: false,
                }));
                selectedIdx = null;
                dragState = null;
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
    document.getElementById('save_status').textContent =
        frameData.saved_count + ' / ' + frameData.total + ' saved';
}

function deleteSelected() {
    if (selectedIdx === null) {
        alert('No annotation selected');
        return;
    }
    if (!confirm('Delete this annotation?')) return;
    annotations.splice(selectedIdx, 1);
    selectedIdx = null;
    redraw();
}

function saveAnnotation() {
    const payload = annotations.map(a => ({
        ann_id: a.ann_id,
        bbox: a.bbox,
        centroid: a.centroid,
    }));
    fetch('/save', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload),
    })
    .then(r => r.json())
    .then(data => {
        document.getElementById('status').innerHTML =
            '<span style="color:#4CAF50">&#10003; Saved</span>';
        setTimeout(() => loadFrame(), 300);
    });
}

function nextFrame() { fetch('/next', {method:'POST'}).then(() => loadFrame()); }
function prevFrame() { fetch('/prev', {method:'POST'}).then(() => loadFrame()); }

document.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT') return;
    if (e.key === 's' || e.key === 'S') saveAnnotation();
    if (e.key === 'a' || e.key === 'A') setMode('adjust');
    if (e.key === 'c' || e.key === 'C') setMode('centroid');
    if (e.key === 'Delete' || e.key === 'Backspace') deleteSelected();
    if (e.key === 'ArrowLeft')  prevFrame();
    if (e.key === 'ArrowRight') nextFrame();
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
    if current_idx < 0 or current_idx >= len(image_list):
        return jsonify({"error": "No more frames"})

    item = image_list[current_idx]
    img_path = IMG_DIR / item["file_name"]

    if not img_path.exists():
        return jsonify({"error": f"Image not found: {item['file_name']}"})

    with open(img_path, "rb") as f:
        img_base64 = base64.b64encode(f.read()).decode('utf-8')

    saved_count = current_idx

    return jsonify({
        "image": img_base64,
        "name": item["file_name"],
        "current": current_idx,
        "total": len(image_list),
        "saved_count": saved_count,
        "annotations": [
            {
                "ann_id": ann["id"],
                "category_id": ann["category_id"],
                "bbox": ann["bbox"],
                "centroid": ann.get("centroid"),
            }
            for ann in item["annotations"]
        ],
    })


@app.route('/save', methods=['POST'])
def save():
    global current_idx, coco, image_list
    data = request.json  # [{ann_id, bbox, centroid}, ...]

    item = image_list[current_idx]
    image_id = item["id"]

    # Remove old annotations for this image
    coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] != image_id]

    # Add updated annotations
    new_anns = []
    for update in data:
        ann_id = update["ann_id"]
        bbox = update["bbox"]
        centroid = update["centroid"]

        # Find category_id from original
        cat_id = None
        for ann in item["annotations"]:
            if ann["id"] == ann_id:
                cat_id = ann["category_id"]
                break

        if cat_id:
            new_ann = {
                "id": ann_id,
                "image_id": image_id,
                "category_id": cat_id,
                "bbox": bbox,
                "area": bbox[2] * bbox[3],
                "iscrowd": 0,
                "centroid": centroid,
            }
            coco["annotations"].append(new_ann)
            new_anns.append(new_ann)

    # Update image_list so navigating back shows updated data
    item["annotations"] = new_anns

    # Write to JSON
    with open(JSON_PATH, 'w') as f:
        json.dump(coco, f, indent=2)

    # Save progress
    current_idx += 1
    with open(PROGRESS_PATH, 'w') as f:
        json.dump({"current_idx": current_idx}, f)

    return jsonify({"success": True})


@app.route('/next', methods=['POST'])
def next_frame():
    global current_idx
    current_idx = min(current_idx + 1, len(image_list) - 1)
    # Save progress
    with open(PROGRESS_PATH, 'w') as f:
        json.dump({"current_idx": current_idx}, f)
    return jsonify({"success": True})


@app.route('/prev', methods=['POST'])
def prev_frame():
    global current_idx
    current_idx = max(current_idx - 1, 0)
    # Save progress
    with open(PROGRESS_PATH, 'w') as f:
        json.dump({"current_idx": current_idx}, f)
    return jsonify({"success": True})


if __name__ == '__main__':
    print(f"\n{'='*60}")
    print(f"Annotation Re-labeling Tool")
    print(f"{'='*60}")
    print(f"Total images: {len(image_list)}")
    print(f"Total annotations: {len(coco['annotations'])}")
    print(f"Backup saved to: {BACKUP_PATH}")
    if current_idx > 0:
        print(f"\n>>> Resuming from frame {current_idx + 1} / {len(image_list)} <<<")
    print(f"\nOpen: http://localhost:5000")
    print(f"SSH:  ssh -L 5000:localhost:5000 <server>")
    print(f"\nControls:")
    print(f"  A / C        — switch Adjust / Centroid mode")
    print(f"  Adjust mode  — drag bbox to move, drag handles to resize")
    print(f"  Centroid mode— click inside bbox to set centroid")
    print(f"  S            — save & next")
    print(f"  Del          — delete selected annotation")
    print(f"  ← →          — navigate frames")
    print(f"{'='*60}\n")

    app.run(host='0.0.0.0', port=5000, debug=False)

