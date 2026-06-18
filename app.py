import logging
import os
import threading
import time
import subprocess
import cv2
import psutil
from flask import Flask, jsonify, render_template, Response

from tracker import PersonTracker
import zeroconf_utils

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

RTSP_URL = os.environ.get(
    "RTSP_URL",
    "rtsp://admin:L26DDDDF@10.40.90.235:554/cam/realmonitor?channel=1&subtype=1",
)

latest_frame: bytes | None = None
latest_dets: list[dict] = []
frame_idx: int = 0
linked_targets: dict[int, str] = {}
pending_targets: list[str] = []
pending_capture: dict[str, int] = {}
lock = threading.Lock()

tracker_app: PersonTracker | None = None

_proc = psutil.Process()
_proc.cpu_percent()


def _get_gpu_percent() -> float:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5
        )
        vals = [float(v.strip()) for v in out.stdout.strip().split('\n') if v.strip()]
        return vals[0] if vals else 0.0
    except Exception:
        return 0.0


def _get_cpu_percent() -> float:
    return _proc.cpu_percent(interval=0) / psutil.cpu_count()


def _resolve_zmq_endpoint():
    info = zeroconf_utils.discover_service("_gateway-zmq._tcp", timeout=2.0)
    if info:
        _, ip, port = zeroconf_utils.resolve_service(info)
        return f"tcp://{ip}:{port}"
    return os.environ.get("ZMQ_ENDPOINT", "tcp://10.40.90.214:5557")

def _zmq_listener():
    import zmq

    context = zmq.Context()
    pull = context.socket(zmq.PULL)
    current_endpoint = None
    
    #check connection to zmq endpoint and reconnect if lost
    while True:
        if current_endpoint is None:
            endpoint = _resolve_zmq_endpoint()
            if endpoint:
                pull.connect(endpoint)
                current_endpoint = endpoint
                logger.info("[ZMQ] Connected to gateway at %s", endpoint)
            else:
                time.sleep(2)
                continue

        #
        try:
            msg = pull.recv_json()
            if msg["action"] == "track":
                name = msg["name"]
                with lock:
                    if tracker_app is not None:
                        if name not in tracker_app.pending_targets:
                            if name in tracker_app._name_to_global_id:
                                tracker_app.pending_capture[name] = tracker_app.pending_capture.get(name, 0) + 1
                                logger.info("[FLASK] Target already linked, capture queued: %s", name)
                            else:
                                tracker_app.pending_targets.append(name)
                                logger.info("[FLASK] Target added via ZMQ: %s — queue size: %d",
                                            name, len(tracker_app.pending_targets))
                        else:
                            tracker_app.pending_capture[name] = tracker_app.pending_capture.get(name, 0) + 1
                            logger.info("[FLASK] Target already pending, capture queued: %s", name)
                    else:
                        if name not in pending_targets:
                            pending_targets.append(name)
                            logger.info("[FLASK] Target buffered (tracker loading): %s — queue size: %d",
                                        name, len(pending_targets))
                        else:
                            pending_capture[name] = pending_capture.get(name, 0) + 1
                            logger.info("[FLASK] Target buffered (already pending, capture queued): %s", name)

                print(f"[TRACK SIGNAL] name={name}  capture_count={tracker_app.pending_capture.get(name, 0) if tracker_app is not None else pending_capture.get(name, 0)}")
        except zmq.ZMQError as e:
            logger.warning("[ZMQ] Connection lost: %s — reconnecting...", e)
            current_endpoint = None
            time.sleep(1)
        except Exception as e:
            logger.error("[FLASK] ZMQ error: %s", e)


def _track_worker():
    global latest_frame, latest_dets, frame_idx, linked_targets, pending_targets, tracker_app

    tracker_app = PersonTracker(
        model_path="yolo11s.pt",
        reid_weights="osnet_x1_0_msmt17.pth",
    )

    with lock:
        for name in pending_targets:
            if name not in tracker_app.pending_targets:
                tracker_app.pending_targets.append(name)
        for name, count in pending_capture.items():
            tracker_app.pending_capture[name] = tracker_app.pending_capture.get(name, 0) + count
        pending_targets.clear()
        pending_capture.clear()

    linked_targets = tracker_app._linked_targets
    pending_targets = tracker_app.pending_targets

    for frame, detections in tracker_app.track(RTSP_URL):
        ret, jpeg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ret:
            continue

        with lock:
            latest_frame = jpeg.tobytes()
            latest_dets = detections
            frame_idx = tracker_app.frame_idx
            linked_targets = tracker_app._linked_targets


def _generate_frames():
    while True:
        with lock:
            frame_bytes = latest_frame

        if frame_bytes is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
        else:
            time.sleep(0.05)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        _generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/status")
def status():
    with lock:
        total_tracked = len(tracker_app.trackid_to_global) if tracker_app is not None else 0
        frame_gids = [d["global_id"] for d in latest_dets]
        linked_in_frame = sum(1 for gid in frame_gids if gid in linked_targets)
        linked_in_frame_names = [d["name"] for d in latest_dets if d["global_id"] in linked_targets]

        known_list = []
        known_names_seen = set()
        for gid, name in linked_targets.items():
            slot_count = 0
            if tracker_app is not None:
                slot_count = sum(1 for sid, n in tracker_app.slot_faiss_id_to_name.items() if n == name)
            known_list.append({"name": name, "global_id": gid, "slot_count": slot_count})
            known_names_seen.add(name)

        unknown_list = []
        if tracker_app is not None:
            for gid in tracker_app.embeddings:
                if gid not in linked_targets:
                    unknown_list.append(gid)

        return jsonify(
            linked_targets={str(gid): name for gid, name in linked_targets.items()},
            pending_targets=pending_targets,
            detection_count=len(latest_dets),
            total_tracked=total_tracked,
            linked_in_frame=linked_in_frame,
            linked_in_frame_names=linked_in_frame_names,
            embedding_known=known_list,
            embedding_unknown=unknown_list,
            cpu_percent=_get_cpu_percent(),
            gpu_percent=_get_gpu_percent(),
        )

@app.route("/embeddings")
def embeddings_status():
    if tracker_app is None:
        return jsonify({"error": "tracker not ready"})
    return jsonify({
        "index_ntotal": tracker_app.index.ntotal,
        "global_embeddings": {
            str(gid): {
                "linked_name": tracker_app._linked_targets.get(gid),
                "vector_preview": emb.tolist()[:8],
            }
            for gid, emb in tracker_app.embeddings.items()
        },
        "slot_embeddings": {
            str(sid): name
            for sid, name in tracker_app.slot_faiss_id_to_name.items()
        },
        "linked_targets": {str(gid): name for gid, name in tracker_app._linked_targets.items()},
        "pending_targets": tracker_app.pending_targets,
    })

if __name__ == "__main__":
    _zc_camera = zeroconf_utils.advertise_service(
        "_camera-http._tcp", "CameraHTTP", 5150
    )
    logger.info("Zeroconf: advertising _camera-http._tcp (port 5150)")

    threading.Thread(target=_zmq_listener, daemon=True).start()

    threading.Thread(target=_track_worker, daemon=True).start()

    app.run(host="10.40.91.188", port=5150, threaded=True, debug=False)
#Note
#Các tính năng cần implement và fix:
#OK: Thay đổi pipeline gán tên: chuyển thành kết hợp giữa instant và cách cũ: tên đến -> gán liền, nếu không có thì chờ một lát
#OK: Thêm các embedding slot, mỗi name sẽ có 3 embedding, embedding mới sẽ được thêm vào slot trống mỗi khi người dùng quét mặt hoặc có sự thay đổi đặc trung lớn (mặc áo khoác,..)?
#Implement dotenv
#Auto chọn ip cho các flask app.
#Mô hình nhận diện mặt bị ảnh hưởng bởi ánh sáng
#Chỉnh lại để strict hơn trong nhận diện mặt.

