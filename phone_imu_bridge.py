"""Zero-install phone IMU orientation receiver over USB ADB reverse (HTTP + WebSocket).

Serves a lightweight touch-friendly webpage on http://localhost:8765 (tunneled to the
connected Android phone via ``adb reverse tcp:8765 tcp:8765``). Supports both Web
Generic Sensor API (RelativeOrientationSensor quaternion) and DeviceOrientationEvent
(alpha/beta/gamma), plus direct JSON POST /imu for custom scripts.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import socket
import struct
import subprocess
import threading
import time
from typing import Callable

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85111"

PHONE_PAGE_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<title>FingerControl Phone IMU</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#101010;color:#f2f2f2;font:14px/1.5 -apple-system,sans-serif;padding:18px;display:flex;flex-direction:column;gap:14px;min-height:100vh}
.card{background:#1a1a1a;border:1px solid #2f2f2f;border-radius:2px;padding:14px}
h1{font-size:16px;font-weight:700;letter-spacing:.4px}
.sub{font-size:12px;color:#a8a8a8;margin-top:2px}
.kv{display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px dashed #262626;font-family:monospace;font-size:14px}
.kv:last-child{border-bottom:none}
.btn{width:100%;padding:14px;border:1px solid #2f2f2f;border-radius:2px;background:#232323;color:#f2f2f2;font-size:15px;font-weight:600;cursor:pointer}
.btn.primary{background:#f2f2f2;color:#101010;border-color:#f2f2f2}
.pill{display:inline-block;padding:4px 10px;border:1px solid #2f2f2f;background:#161616;font-size:12px;font-family:monospace}
.ok{color:#8fbf7f}.warn{color:#d8b26a}.err{color:#d97a7a}
</style>
</head>
<body>
<div class="card">
  <h1>⟐ FingerControl 手机 IMU 遥操作</h1>
  <div class="sub">球面姿态 IK 端 · USB ADB 通道</div>
  <div style="margin-top:10px"><span id="pill" class="pill warn">等待开启传感器...</span></div>
</div>
<div class="card">
  <div class="kv"><span>Pitch (前后俯仰)</span><span id="vp">--.-°</span></div>
  <div class="kv"><span>Yaw / Azimuth (左右偏航)</span><span id="vy">--.-°</span></div>
  <div class="kv"><span>Roll (横滚)</span><span id="vr">--.-°</span></div>
  <div class="kv"><span>发送速率</span><span id="vhz">0 Hz</span></div>
</div>
<button id="btnStart" class="btn primary">开启 IMU 实时回传</button>
<button id="btnZero" class="btn">设当前手机姿态为零点 (Zero)</button>
<script>
const pill=document.getElementById('pill'),vp=document.getElementById('vp'),vy=document.getElementById('vy'),vr=document.getElementById('vr'),vhz=document.getElementById('vhz');
let ws=null, wsOk=false, sent=0, t0=performance.now(), latest=null, started=false;
let postInFlight=false, lastPostAt=0, wsTimer=null;
function connectWS(){
  if(ws && (ws.readyState===0 || ws.readyState===1)) return;
  const proto=location.protocol==='https:'?'wss':'ws';
  ws=new WebSocket(`${proto}://${location.host}/ws`);
  ws.onopen=()=>{wsOk=true;pill.textContent='WebSocket 实时直连 (60Hz)';pill.className='pill ok';};
  ws.onclose=(ev)=>{
    wsOk=false;
    pill.textContent=`HTTP 30Hz 传输中 (WS=${ev.code})`;
    pill.className='pill ok';
    if(!wsTimer) wsTimer=setTimeout(()=>{wsTimer=null;connectWS();},1500);
  };
  ws.onerror=()=>{wsOk=false;};
}
function sendPayload(obj){
  if(ws && ws.readyState===1){
    ws.send(JSON.stringify(obj));
    sent++;
  }else{
    const nowMs=performance.now();
    if(!postInFlight && nowMs-lastPostAt>=32){
      postInFlight=true;
      lastPostAt=nowMs;
      fetch('/imu',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(obj)})
        .then(()=>{sent++;})
        .catch(()=>{})
        .finally(()=>{postInFlight=false;});
    }
  }
  const now=performance.now();
  if(now-t0>=500){vhz.textContent=(sent*1000/(now-t0)).toFixed(0)+' Hz';sent=0;t0=now;}
}
function eulerDegToQuat(alphaDeg, betaDeg, gammaDeg){
  const _x=betaDeg*Math.PI/180, _y=gammaDeg*Math.PI/180, _z=alphaDeg*Math.PI/180;
  const cX=Math.cos(_x/2), cY=Math.cos(_y/2), cZ=Math.cos(_z/2);
  const sX=Math.sin(_x/2), sY=Math.sin(_y/2), sZ=Math.sin(_z/2);
  return [
    cX*cY*cZ - sX*sY*sZ,
    sX*cY*cZ - cX*sY*sZ,
    cX*sY*cZ + sX*cY*sZ,
    cX*cY*sZ + sX*sY*cZ
  ];
}
function startSensors(){
  if(started) return;
  started=true;
  if(!ws) connectWS();
  let usedGeneric=false;
  if('RelativeOrientationSensor' in window){
    try{
      const s=new RelativeOrientationSensor({frequency:60,referenceFrame:'device'});
      s.addEventListener('reading',()=>{
        const q=s.quaternion; // [x,y,z,w]
        latest={qw:q[3],qx:q[0],qy:q[1],qz:q[2],src:'rel_sensor'};
        sendPayload(latest);
        const w=q[3],x=q[0],y=q[1],z=q[2];
        const r=Math.atan2(2*(w*x+y*z),1-2*(x*x+y*y))*180/Math.PI;
        const p=Math.asin(Math.max(-1,Math.min(1,2*(w*y-z*x))))*180/Math.PI;
        const yw=Math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))*180/Math.PI;
        vp.textContent=r.toFixed(1)+'°'; vy.textContent=yw.toFixed(1)+'°'; vr.textContent=p.toFixed(1)+'°';
      });
      s.addEventListener('error',()=>{fallbackDevOrient();});
      s.start();
      usedGeneric=true;
      pill.textContent='RelativeOrientationSensor 运行中';pill.className='pill ok';
    }catch(e){}
  }
  if(!usedGeneric) fallbackDevOrient();
}
function fallbackDevOrient(){
  if(typeof DeviceOrientationEvent!=='undefined' && typeof DeviceOrientationEvent.requestPermission==='function'){
    DeviceOrientationEvent.requestPermission().then(res=>{if(res==='granted') attachDevOrient();});
  }else{
    attachDevOrient();
  }
}
let lastSend=0;
function attachDevOrient(){
  window.addEventListener('deviceorientation',(ev)=>{
    const now=performance.now();
    if(now-lastSend<16) return;
    lastSend=now;
    const a=ev.alpha||0, b=ev.beta||0, g=ev.gamma||0;
    const [qw,qx,qy,qz]=eulerDegToQuat(a,b,g);
    latest={qw,qx,qy,qz,alpha:a,beta:b,gamma:g,src:'dev_orient'};
    sendPayload(latest);
    vp.textContent=b.toFixed(1)+'°'; vy.textContent=a.toFixed(1)+'°'; vr.textContent=g.toFixed(1)+'°';
    pill.textContent='DeviceOrientation 运行中';pill.className='pill ok';
  });
}
document.getElementById('btnStart').onclick=startSensors;
document.getElementById('btnZero').onclick=()=>{
  if(ws && ws.readyState===1) ws.send(JSON.stringify({cmd:'zero'}));
  else fetch('/imu',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({cmd:'zero'})}).catch(()=>{});
};
connectWS();
startSensors();
</script>
</body>
</html>
"""


def _quat_mul(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _quat_conj(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (w / n, -x / n, -y / n, -z / n)


def _quat_to_euler_deg(q: tuple[float, float, float, float]) -> tuple[float, float, float]:
    """Return (roll_deg, pitch_deg, yaw_deg) from unit quaternion (w, x, y, z)."""
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return (0.0, 0.0, 0.0)
    w, x, y, z = w / n, x / n, y / n, z / n
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.degrees(math.atan2(sinr_cosp, cosr_cosp))

    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.degrees(math.asin(sinp))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.degrees(math.atan2(siny_cosp, cosy_cosp))
    return (roll, pitch, yaw)


@dataclass(frozen=True)
class PhoneOrientationSample:
    roll_deg: float
    pitch_deg: float
    yaw_deg: float
    source: str
    stamp_s: float
    hz: float


class PhoneOrientationTracker:
    """Thread-safe gimbal-free quaternion zero-referencing for phone IMU packets."""

    def __init__(self):
        self._lock = threading.Lock()
        self._ref_conj: tuple[float, float, float, float] | None = None
        self._last_quat: tuple[float, float, float, float] | None = None
        self._last_sample: PhoneOrientationSample | None = None
        self._rate_t0 = time.monotonic()
        self._rate_cnt = 0
        self._hz = 0.0

    def calibrate_zero(self) -> bool:
        with self._lock:
            if self._last_quat is None:
                return False
            self._ref_conj = _quat_conj(self._last_quat)
            src = self._last_sample.source if self._last_sample is not None else "phone"
            self._last_sample = PhoneOrientationSample(
                roll_deg=0.0,
                pitch_deg=0.0,
                yaw_deg=0.0,
                source=src,
                stamp_s=time.monotonic(),
                hz=self._hz,
            )
            return True

    def clear_zero(self) -> None:
        with self._lock:
            self._ref_conj = None
            if self._last_quat is not None:
                pitch_p, roll_p, yaw_p = _quat_to_euler_deg(self._last_quat)
                src = self._last_sample.source if self._last_sample is not None else "phone"
                self._last_sample = PhoneOrientationSample(
                    roll_deg=roll_p,
                    pitch_deg=pitch_p,
                    yaw_deg=yaw_p,
                    source=src,
                    stamp_s=time.monotonic(),
                    hz=self._hz,
                )

    def latest(self) -> PhoneOrientationSample | None:
        with self._lock:
            return self._last_sample

    def update_packet(self, payload: dict) -> PhoneOrientationSample | None:
        if payload.get("cmd") == "zero":
            self.calibrate_zero()
            return self.latest()
        try:
            qw = float(payload["qw"])
            qx = float(payload["qx"])
            qy = float(payload["qy"])
            qz = float(payload["qz"])
        except (KeyError, TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (qw, qx, qy, qz)):
            return None
        norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if norm < 1e-6:
            return None
        q = (qw / norm, qx / norm, qy / norm, qz / norm)
        now = time.monotonic()
        with self._lock:
            self._last_quat = q
            if self._ref_conj is None:
                self._ref_conj = _quat_conj(q)
            q_rel = _quat_mul(self._ref_conj, q)
            # Phone frame: X right -> pitch, Y forward -> roll, Z up -> yaw
            # Map consistently: tilt forward/back -> pitch_deg, lateral -> yaw_deg, twist -> roll_deg
            pitch_phone, roll_phone, yaw_phone = _quat_to_euler_deg(q_rel)
            self._rate_cnt += 1
            dt = now - self._rate_t0
            if dt >= 0.5:
                self._hz = self._rate_cnt / dt
                self._rate_cnt = 0
                self._rate_t0 = now
            sample = PhoneOrientationSample(
                roll_deg=roll_phone,
                pitch_deg=pitch_phone,
                yaw_deg=yaw_phone,
                source=str(payload.get("src", "phone")),
                stamp_s=now,
                hz=self._hz,
            )
            self._last_sample = sample
            return sample


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    chunks = []
    remaining = n
    while remaining > 0:
        try:
            data = sock.recv(remaining)
        except TimeoutError:
            if not chunks:
                raise
            continue
        except OSError:
            return None
        if not data:
            return None
        chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)


def _read_ws_frame(sock: socket.socket) -> tuple[int, bytes] | None:
    hdr = _recv_exact(sock, 2)
    if hdr is None:
        return None
    b1, b2 = hdr[0], hdr[1]
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F
    if length == 126:
        ext = _recv_exact(sock, 2)
        if ext is None:
            return None
        length = struct.unpack("!H", ext)[0]
    elif length == 127:
        ext = _recv_exact(sock, 8)
        if ext is None:
            return None
        length = struct.unpack("!Q", ext)[0]
    if length > 65536:
        return None
    mask = _recv_exact(sock, 4) if masked else b""
    if masked and mask is None:
        return None
    payload = _recv_exact(sock, length) if length else b""
    if payload is None:
        return None
    if masked and mask:
        payload = bytes(payload[i] ^ mask[i % 4] for i in range(length))
    return opcode, payload


class PhoneImuServer:
    """Background HTTP + WebSocket server receiving phone 3D orientation."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        on_sample: Callable[[PhoneOrientationSample], None] | None = None,
    ):
        self.host = host
        self.port = int(port)
        self.tracker = PhoneOrientationTracker()
        self._on_sample = on_sample
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> tuple[bool, str]:
        if self._httpd is not None:
            return True, f"Phone IMU 服务已运行于 {self.host}:{self.port}"
        server_ref = self

        class _ReuseHTTPServer(ThreadingHTTPServer):
            allow_reuse_address = True

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            rbufsize = 0

            def log_message(self, format, *args):  # noqa: A002
                return

            def do_GET(self):  # noqa: N802
                if self.path == "/ws" and self.headers.get("Upgrade", "").lower() == "websocket":
                    key = self.headers.get("Sec-WebSocket-Key")
                    if not key:
                        self.send_error(HTTPStatus.BAD_REQUEST)
                        return
                    accept = base64.b64encode(
                        hashlib.sha1((key.strip() + WS_GUID).encode("ascii")).digest()
                    ).decode("ascii")
                    self.send_response(HTTPStatus.SWITCHING_PROTOCOLS)
                    self.send_header("Upgrade", "websocket")
                    self.send_header("Connection", "Upgrade")
                    self.send_header("Sec-WebSocket-Accept", accept)
                    self.end_headers()
                    self.wfile.flush()
                    self.close_connection = True
                    try:
                        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    except OSError:
                        pass
                    self.connection.settimeout(1.0)
                    while server_ref._httpd is not None:
                        try:
                            frame = _read_ws_frame(self.connection)
                        except TimeoutError:
                            continue
                        except OSError:
                            break
                        if frame is None:
                            break
                        opcode, payload = frame
                        if opcode == 0x8:  # close
                            break
                        if opcode == 0x9:  # ping -> pong
                            try:
                                self.connection.sendall(b"\x8a\x00")
                            except OSError:
                                break
                            continue
                        if opcode == 0x1:
                            try:
                                obj = json.loads(payload.decode("utf-8"))
                            except (UnicodeDecodeError, json.JSONDecodeError):
                                continue
                            if isinstance(obj, dict):
                                sample = server_ref.tracker.update_packet(obj)
                                if sample is not None and server_ref._on_sample is not None:
                                    server_ref._on_sample(sample)
                    return

                body = PHONE_PAGE_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                self.close_connection = True

            def do_POST(self):  # noqa: N802
                if self.path != "/imu":
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                raw = self.rfile.read(min(n, 16384))
                try:
                    obj = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                if isinstance(obj, dict):
                    sample = server_ref.tracker.update_packet(obj)
                    if sample is not None and server_ref._on_sample is not None:
                        server_ref._on_sample(sample)
                self.send_response(HTTPStatus.NO_CONTENT)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

        try:
            httpd = _ReuseHTTPServer((self.host, self.port), Handler)
            httpd.daemon_threads = True
        except OSError as exc:
            return False, f"Phone IMU 端口 {self.port} 启动失败: {exc}"
        self.port = httpd.server_address[1]
        self._httpd = httpd
        self._thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        self._thread.start()
        return True, f"Phone IMU 监听 {self.host}:{self.port}"

    def stop(self) -> None:
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            try:
                httpd.shutdown()
                httpd.server_close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None


def setup_adb_phone_bridge(port: int = 8765, open_browser: bool = True) -> tuple[bool, str]:
    """Configure ``adb reverse`` and optionally open http://localhost:<port> on Android."""
    try:
        devs = subprocess.run(
            ["adb", "get-state"], capture_output=True, text=True, timeout=3, check=False
        )
    except OSError as exc:
        return False, f"未找到 adb: {exc}"
    if devs.returncode != 0 or "device" not in (devs.stdout or ""):
        return False, "未检测到已连接的 ADB 手机"

    rev = subprocess.run(
        ["adb", "reverse", f"tcp:{int(port)}", f"tcp:{int(port)}"],
        capture_output=True, text=True, timeout=4, check=False,
    )
    if rev.returncode != 0:
        err = (rev.stderr or rev.stdout or "").strip()
        return False, f"adb reverse 失败: {err}"

    if open_browser:
        subprocess.run(
            [
                "adb", "shell", "am", "start",
                "-a", "android.intent.action.VIEW",
                "-d", f"http://localhost:{int(port)}",
            ],
            capture_output=True, text=True, timeout=4, check=False,
        )
    return True, f"已建立 adb reverse tcp:{int(port)} 并打开手机端页面"
