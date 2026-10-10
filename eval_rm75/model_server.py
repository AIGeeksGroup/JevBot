"""极简模型 HTTP 服务（零额外依赖），POST /decide -> 答案。

跑在模型 venv 里：
    setsid nohup python -u model_server.py > logs/server.log 2>&1 &
请求体:
    {"state": <str|obj>, "questions": {"k": {"instructions": str, "criteria": {label: desc}}}}
返回:
    {"answers": {"k": {"choice": str, "confidence": float, "probabilities": {...}}}}
"""
import sys, json, time, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np

CKPT = "/root/autodl-tmp/models/matilda-jev-fp4"
sys.path.insert(0, CKPT)

print("[boot] loading FP4DecisionModel ...", flush=True)
from jev_fp4 import FP4DecisionModel
MODEL = FP4DecisionModel(CKPT, device="cuda:0", backend="portable")
print(f"[boot] ready. temperature={MODEL.temperature}", flush=True)

LOCK = threading.Lock()

def guess_population_size(criteria):
    return len(criteria)

def run_decide(state, questions):
    keys = list(questions.keys())
    rows = [{"state": state,
             "question": {"type": "choice",
                          "instructions": questions[k]["instructions"],
                          "criteria": questions[k]["criteria"]}}
            for k in keys]
    t0 = time.time()
    with LOCK:
        outs = MODEL.predict(rows)
    dt = time.time() - t0
    answers = {}
    for k, probs in zip(keys, outs):
        labels = list(questions[k]["criteria"].keys())
        p = np.asarray(probs[:len(labels)], dtype=float)
        best = int(np.argmax(p))
        conf = 1.0 if len(labels) == 1 else (p[best] - 1.0/len(labels)) / (1.0 - 1.0/len(labels))
        answers[k] = {"choice": labels[best],
                      "confidence": float(max(0.0, min(1.0, conf))),
                      "probabilities": {lab: float(v) for lab, v in zip(labels, p)}}
    return {"answers": answers, "n_questions": len(keys), "seconds": round(dt, 3)}


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            self._send(200, {"ok": True, "model": "matilda-jev-fp4", "temp": MODEL.temperature})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.startswith("/decide"):
            self._send(404, {"error": "not found"}); return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            out = run_decide(req["state"], req["questions"])
            self._send(200, out)
        except Exception as e:
            import traceback
            self._send(500, {"error": f"{type(e).__name__}: {e}",
                             "trace": traceback.format_exc()[-800:]})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8899
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"[boot] listening on 127.0.0.1:{port}", flush=True)
    srv.serve_forever()
