#!/usr/bin/env python3
"""
Web-based dual-gripper annotation tool.
Annotates both LEFT and RIGHT gripper per frame for DETR training.

Run: python3 web_annotate.py
Then open: http://localhost:5000

Workflow per frame:
  1. Click LEFT gripper center (shown in BLUE)
  2. Click RIGHT gripper center (shown in RED)
  3. Press 'S' or click Save (saves both annotations with category_id 1=left, 2=right)
  4. Press 'N' to skip frame entirely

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
from annotate_gripper import get_video_frame, get_episode_length

app = Flask(__name__)

ANN_DIR = Path("/mnt/vepfs01/output/klayzhou/data_preparation/annotations")
IMG_DIR = ANN_DIR / "images"
JSON_PATH = ANN_DIR / "gripper_annotations.json"

# Load or create annotations with dual-gripper categories
if JSON_PATH.exists():
    with open(JSON_PATH) as f:
        coco = json.load(f)
    # Upgrade categories if needed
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

# Generate frame list
EPISODES = list(range(10))   # episodes 0-9
FRAMES_PER_EP = 15

frame_list = []
for ep_idx in EPISODES:
    try:
        length = get_episode_length(ep_idx)
    except Exception:
        continue
    start = int(length * 0.1)
    end   = int(length * 0.9)
    step  = max(1, (end - start) // FRAMES_PER_EP)
    frames = list(range(start, end, step))[:FRAMES_PER_EP]
    for fid in frames:
        frame_list.append({"ep": ep_idx, "frame": fid})

current_idx = 0

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Dual-Gripper Annotation</title>
    <style>
        body { font-family: Arial; margin: 20px; background: #1a1a2e; color: #eee; }
        #container { max-width: 1500px; margin: 0 auto; background: #16213e; padding: 20px;
                     border-radius: 8px; box-shadow: 0 4px 20px rgba(0,0,0,0.5); }
        h1 { text-align: center; color: #e94560; }
        #canvas { border: 2px solid #444; cursor: crosshair; display: block; margin: 15px auto; }
        .controls { text-align: center; margin: 15px; }
        button { padding: 10px 22px; margin: 5px; font-size: 15px; cursor: pointer;
                 border: none; border-radius: 4px; }
        .btn-save  { background: #4CAF50; color: white; }
        .btn-skip  { background: #ff9800; color: white; }
        .btn-clear { background: #e94560; color: white; }
        .btn-nav   { background: #0f3460; color: white; }
        .info { text-align: center; font-size: 16px; margin: 8px; }
        .legend { display: flex; justify-content: center; gap: 40px; margin: 10px; }
        .legend-item { display: flex; align-items: center; gap: 8px; font-size: 15px; }
        .dot { width: 16px; height: 16px; border-radius: 50%; display: inline-block; }
        .dot-left  { background: #4488ff; }
        .dot-right { background: #ff4444; }
        #status { text-align: center; font-size: 16px; min-height: 26px; margin: 8px; }
        .mode-indicator { font-size: 20px; font-weight: bold; text-align: center; padding: 8px;
                          border-radius: 6px; margin: 8px 0; }
        .mode-left  { background: rgba(68,136,255,0.2); color: #4488ff;
                      border: 2px solid #4488ff; }
        .mode-right { background: rgba(255,68,68,0.2); color: #ff4444;
                      border: 2px solid #ff4444; }
        .mode-done  { background: rgba(76,175,80,0.2); color: #4CAF50;
                      border: 2px solid #4CAF50; }
    </style>
</head>
<body>
    <div id="container">
        <h1>Dual-Gripper Annotation Tool</h1>
        <div class="legend">
            <div class="legend-item"><span class="dot dot-left"></span> Left gripper (class 1)</div>
            <div class="legend-item"><span class="dot dot-right"></span> Right gripper (class 2)</div>
        </div>
        <div class="info">
            <span id="progress">Frame 0 / 0</span> &nbsp;|&nbsp;
            <span id="episode">Episode: -</span> &nbsp;|&nbsp;
            <span id="frame_num">Frame: -</span>
        </div>
        <div class="mode-indicator mode-left" id="modeBox">
            Step 1: Click LEFT gripper center
        </div>
        <canvas id="canvas"></canvas>
        <div class="controls">
            <button class="btn-nav"   onclick="prevFrame()">← Prev</button>
            <button class="btn-skip"  onclick="skipFrame()">Skip (N)</button>
            <button class="btn-clear" onclick="clearPoints()">Clear Points</button>
            <button class="btn-save"  onclick="saveAnnotation()">Save Both (S)</button>
            <button class="btn-nav"   onclick="nextFrame()">Next →</button>
        </div>
        <div id="status"></div>
    </div>

    <script>
        const canvas = document.getElementById('canvas');
        const ctx = canvas.getContext('2d');
        const modeBox = document.getElementById('modeBox');

        let currentImage = null;
        let leftPoint  = null;   // {x, y}
        let rightPoint = null;
        let frameData  = null;

        const COLOR_LEFT  = '#4488ff';
        const COLOR_RIGHT = '#ff4444';
        const BBOX_HALF   = 80;

        function updateModeBox() {
            if (!leftPoint) {
                modeBox.className = 'mode-indicator mode-left';
                modeBox.textContent = 'Step 1: Click LEFT gripper center';
            } else if (!rightPoint) {
                modeBox.className = 'mode-indicator mode-right';
                modeBox.textContent = 'Step 2: Click RIGHT gripper center';
            } else {
                modeBox.className = 'mode-indicator mode-done';
                modeBox.textContent = 'Both grippers marked — press S to Save';
            }
        }

        function drawPoint(x, y, color, label) {
            const h = BBOX_HALF;
            // Bounding box
            ctx.strokeStyle = color;
            ctx.lineWidth = 2;
            ctx.strokeRect(x - h, y - h, h * 2, h * 2);
            // Crosshair
            ctx.beginPath();
            ctx.moveTo(x - 30, y); ctx.lineTo(x + 30, y);
            ctx.moveTo(x, y - 30); ctx.lineTo(x, y + 30);
            ctx.stroke();
            // Center dot
            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.arc(x, y, 6, 0, 2 * Math.PI);
            ctx.fill();
            // Label
            ctx.font = 'bold 14px Arial';
            ctx.fillStyle = color;
            ctx.fillText(label + ' (' + x + ',' + y + ')', x + BBOX_HALF + 5, y - 5);
        }

        function redraw() {
            if (!currentImage) return;
            ctx.drawImage(currentImage, 0, 0);
            if (leftPoint)  drawPoint(leftPoint.x,  leftPoint.y,  COLOR_LEFT,  'LEFT');
            if (rightPoint) drawPoint(rightPoint.x, rightPoint.y, COLOR_RIGHT, 'RIGHT');
        }

        function updateInfo() {
            if (!frameData) return;
            document.getElementById('progress').textContent =
                'Frame ' + (frameData.current + 1) + ' / ' + frameData.total;
            document.getElementById('episode').textContent  = 'Episode: ' + frameData.ep;
            document.getElementById('frame_num').textContent = 'Frame: ' + frameData.frame;
        }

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
                        leftPoint     = null;
                        rightPoint    = null;
                        updateModeBox();
                        redraw();
                        updateInfo();
                    };
                    img.src = 'data:image/png;base64,' + data.image;
                });
        }

        canvas.addEventListener('click', (e) => {
            const rect = canvas.getBoundingClientRect();
            const scaleX = canvas.width  / rect.width;
            const scaleY = canvas.height / rect.height;
            const x = Math.round((e.clientX - rect.left) * scaleX);
            const y = Math.round((e.clientY - rect.top)  * scaleY);

            if (!leftPoint) {
                leftPoint = {x, y};
            } else if (!rightPoint) {
                rightPoint = {x, y};
            } else {
                // Third click: reset left, start over
                leftPoint  = {x, y};
                rightPoint = null;
            }
            updateModeBox();
            redraw();
        });

        function clearPoints() {
            leftPoint  = null;
            rightPoint = null;
            updateModeBox();
            redraw();
        }

        function saveAnnotation() {
            if (!leftPoint && !rightPoint) {
                alert('Please click at least one gripper center!');
                return;
            }
            fetch('/save', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    left:  leftPoint  ? {x: leftPoint.x,  y: leftPoint.y}  : null,
                    right: rightPoint ? {x: rightPoint.x, y: rightPoint.y} : null,
                })
            })
            .then(r => r.json())
            .then(data => {
                document.getElementById('status').innerHTML =
                    '<span style="color:#4CAF50">&#10003; Saved (total images: ' + data.count + ')</span>';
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

        document.addEventListener('keydown', (e) => {
            if (e.key === 's' || e.key === 'S') saveAnnotation();
            if (e.key === 'n' || e.key === 'N') skipFrame();
            if (e.key === 'c' || e.key === 'C') clearPoints();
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
    if current_idx >= len(frame_list):
        return jsonify({"done": True})

    item  = frame_list[current_idx]
    frame = get_video_frame(item["ep"], item["frame"], camera="cam_high")
    if frame is None:
        return jsonify({"done": False, "error": "frame_not_found",
                        "ep": item["ep"], "frame": item["frame"],
                        "current": current_idx, "total": len(frame_list),
                        "image": ""})

    _, buffer = cv2.imencode('.png', frame)
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    return jsonify({
        "image":   img_base64,
        "ep":      item["ep"],
        "frame":   item["frame"],
        "current": current_idx,
        "total":   len(frame_list),
        "done":    False,
    })


@app.route('/save', methods=['POST'])
def save():
    global current_idx, coco
    data = request.json  # {"left": {x,y} or null, "right": {x,y} or null}

    item  = frame_list[current_idx]
    frame = get_video_frame(item["ep"], item["frame"], camera="cam_high")
    if frame is None:
        current_idx += 1
        return jsonify({"success": False, "error": "frame_not_found"})

    h, w = frame.shape[:2]

    fname = f"ep{item['ep']:06d}_f{item['frame']:06d}.png"
    IMG_DIR.mkdir(exist_ok=True)
    cv2.imwrite(str(IMG_DIR / fname), frame)

    image_id = len(coco["images"]) + 1
    coco["images"].append({
        "id":        image_id,
        "file_name": fname,
        "width":     w,
        "height":    h,
    })

    # Save left gripper (category_id=1)
    if data.get("left"):
        cx, cy = data["left"]["x"], data["left"]["y"]
        ann_id = len(coco["annotations"]) + 1
        coco["annotations"].append({
            "id":          ann_id,
            "image_id":    image_id,
            "category_id": 1,   # left_gripper
            "bbox":        [cx - 80, cy - 80, 160, 160],
            "area":        25600,
            "iscrowd":     0,
            "centroid":    [cx, cy],
        })

    # Save right gripper (category_id=2)
    if data.get("right"):
        cx, cy = data["right"]["x"], data["right"]["y"]
        ann_id = len(coco["annotations"]) + 1
        coco["annotations"].append({
            "id":          ann_id,
            "image_id":    image_id,
            "category_id": 2,   # right_gripper
            "bbox":        [cx - 80, cy - 80, 160, 160],
            "area":        25600,
            "iscrowd":     0,
            "centroid":    [cx, cy],
        })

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
    print(f"Dual-Gripper Annotation Tool")
    print(f"{'='*60}")
    print(f"Total frames to annotate: {len(frame_list)}")
    print(f"Existing annotations: {len(coco['images'])} images, "
          f"{len(coco['annotations'])} annotations")
    print(f"\nOpen in browser: http://localhost:5000")
    print(f"Or via SSH tunnel: ssh -L 5000:localhost:5000 <server>")
    print(f"\nWorkflow per frame:")
    print(f"  1. Click LEFT gripper center  (shown in BLUE)")
    print(f"  2. Click RIGHT gripper center (shown in RED)")
    print(f"  3. Press 'S' to save both | 'N' to skip | 'C' to clear")
    print(f"  Arrow keys to navigate frames")
    print(f"\nCOCO categories: 1=left_gripper  2=right_gripper")
    print(f"BBox size: 160×160 pixels around each centroid")
    print(f"{'='*60}\n")

    app.run(host='0.0.0.0', port=5000, debug=False)
