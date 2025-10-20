from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import cv2
import numpy as np
from PIL import Image
import io
import base64
import os
from pathlib import Path

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'static/uploads'
Path(UPLOAD_FOLDER).mkdir(parents=True, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

COCO_NAMES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane',
    5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light',
    10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird',
    15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow',
    20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack',
    25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee',
    30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite', 34: 'baseball bat',
    35: 'baseball glove', 36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle',
    40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon',
    45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange',
    50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut',
    55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed',
    60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse',
    65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave', 69: 'oven',
    70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book', 74: 'clock',
    75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush'
}

model = None
CLASS_MAPPING = {}

def load_model():
    global model, CLASS_MAPPING
    
    try:
        from ultralytics import YOLO
        
        model = YOLO('yolov8m.pt')
        original_names = model.names
        
        name_to_correct_idx = {v: k for k, v in COCO_NAMES.items()}
        
        CLASS_MAPPING = {}
        for model_idx, model_class_name in original_names.items():
            if model_class_name in name_to_correct_idx:
                correct_idx = name_to_correct_idx[model_class_name]
                correct_name = COCO_NAMES[correct_idx]
                CLASS_MAPPING[model_idx] = correct_name
        
        print(f"Model loaded: {len(CLASS_MAPPING)} classes mapped")
        return True
        
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

@app.route('/')
def index():
    if model is None:
        return "Model not loaded", 500
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect_objects():
    if model is None:
        return jsonify({'error': 'Model not initialized'}), 500
    
    try:
        if 'image' in request.files:
            file = request.files['image']
            image_bytes = file.read()
            image = Image.open(io.BytesIO(image_bytes))
        elif request.json and 'imageData' in request.json:
            image_data = request.json['imageData'].split(',')[1]
            image_bytes = base64.b64decode(image_data)
            image = Image.open(io.BytesIO(image_bytes))
        else:
            return jsonify({'error': 'No image provided'}), 400

        img_array = np.array(image.convert('RGB'))
        
        results = model.predict(
            source=img_array,
            conf=0.35,
            iou=0.5,
            max_det=50,
            imgsz=640,
            verbose=False
        )
        
        result = results[0]
        boxes = result.boxes
        
        detections = []
        detection_counts = {}
        
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            confidence = float(box.conf[0])
            model_class_id = int(box.cls[0])
            
            model_class_name = model.names[model_class_id]
            correct_class_name = CLASS_MAPPING.get(model_class_id, model_class_name)
            
            detections.append({
                'class': correct_class_name,
                'confidence': round(confidence * 100, 2),
                'bbox': [float(x1), float(y1), float(x2), float(y2)],
                'class_id': model_class_id
            })
            
            detection_counts[correct_class_name] = detection_counts.get(correct_class_name, 0) + 1
        
        annotated_img = img_array.copy()
        
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            confidence = float(box.conf[0])
            model_class_id = int(box.cls[0])
            model_class_name = model.names[model_class_id]
            correct_class_name = CLASS_MAPPING.get(model_class_id, model_class_name)
            
            color = (255, 0, 255)
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
            
            label = f"{correct_class_name} {confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated_img, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            cv2.putText(annotated_img, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        pil_img = Image.fromarray(annotated_img)
        buffer = io.BytesIO()
        pil_img.save(buffer, format='JPEG', quality=95)
        img_base64 = base64.b64encode(buffer.getvalue()).decode()

        return jsonify({
            'success': True,
            'detections': detections,
            'detection_counts': detection_counts,
            'total_objects': len(detections),
            'annotated_image': f'data:image/jpeg;base64,{img_base64}'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/detect-video', methods=['POST'])
def detect_video():
    if model is None:
        return jsonify({'error': 'Model not initialized'}), 500
        
    try:
        if 'video' not in request.files:
            return jsonify({'error': 'No video provided'}), 400

        file = request.files['video']
        input_path = os.path.join(app.config['UPLOAD_FOLDER'], 'temp_input.mp4')
        output_path = os.path.join(app.config['UPLOAD_FOLDER'], 'temp_output.mp4')
        file.save(input_path)

        cap = cv2.VideoCapture(input_path)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_count = 0
        all_detections = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(frame, conf=0.35, iou=0.5, verbose=False)
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                model_class_id = int(box.cls[0])
                correct_name = CLASS_MAPPING.get(model_class_id, model.names[model_class_id])
                
                cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), (255, 0, 255), 2)
                label = f"{correct_name} {conf:.2f}"
                cv2.putText(frame_rgb, label, (x1, y1-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                all_detections.append(correct_name)
            
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            out.write(frame_bgr)
            frame_count += 1

        cap.release()
        out.release()

        detection_counts = {}
        for obj in all_detections:
            detection_counts[obj] = detection_counts.get(obj, 0) + 1

        return jsonify({
            'success': True,
            'frames_processed': frame_count,
            'detection_counts': detection_counts,
            'total_detections': len(all_detections),
            'video_url': '/download-video'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download-video')
def download_video():
    output_path = os.path.join(app.config['UPLOAD_FOLDER'], 'temp_output.mp4')
    return send_file(output_path, as_attachment=True, download_name='detected_video.mp4')

@app.route('/available-classes')
def available_classes():
    if model is None:
        return jsonify({'error': 'Model not initialized'}), 500
    return jsonify({
        'classes': list(COCO_NAMES.values()),
        'total': len(COCO_NAMES)
    })

@app.route('/model-status')
def model_status():
    return jsonify({
        'loaded': model is not None,
        'classes': len(COCO_NAMES),
        'mapping_fixed': len(CLASS_MAPPING) > 0
    })

if __name__ == '__main__':
    print("Loading Object Detection Model...")
    if load_model():
        print("Server starting at http://localhost:5000")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load model")
