"""TraceVLM Live Evidence-Grounded Procedural Video Inference & Timeline Demo Server."""
from __future__ import annotations
import argparse
import base64
import json
import os
import sys
import tempfile
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, "src/tracevlm")
from contracts import SYSTEM_PROMPT, build_user_prompt, parse_tracevlm_output


def extract_uniform_frames(video_path: str, n_frames: int = 8, max_side: int = 448):
    import cv2
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    dur = total / fps if fps > 0 else 4.0
    rel_ts = [round(dur * (i + 0.5) / n_frames, 2) for i in range(n_frames)]
    out_dir = tempfile.mkdtemp(prefix="tracevlm_demo_")
    paths, b64s = [], []
    try:
        for i, t in enumerate(rel_ts):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            sc = min(1.0, max_side / max(h, w))
            if sc < 1.0:
                frame = cv2.resize(frame, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
            p = os.path.join(out_dir, f"f{i}.jpg")
            cv2.imwrite(p, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            paths.append(p)
            with open(p, "rb") as f:
                b64s.append("data:image/jpeg;base64," + base64.b64encode(f.read()).decode())
    finally:
        cap.release()
    return dur, rel_ts[:len(paths)], paths, b64s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--port", type=int, default=8088)
    args = parser.parse_args()

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model, min_pixels=64*28*28, max_pixels=150528, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0", trust_remote_code=True)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    print(f"TraceVLM Demo Server ready on http://127.0.0.1:{args.port}", flush=True)

    html_path = Path(__file__).parent / "index.html"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = html_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path != "/api/analyze":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length).decode())
            video_path = payload["video_path"]
            instruction = payload["instruction"]
            dur, ts, paths, b64s = extract_uniform_frames(video_path)
            user_text = build_user_prompt(instruction, ts, dur, domain_hint="procedural video")
            imgs = [Image.open(p).convert("RGB") for p in paths]
            parts = user_text.split("<image>")
            content = []
            for idx, part in enumerate(parts):
                if part:
                    content.append({"type": "text", "text": part})
                if idx < len(imgs):
                    content.append({"type": "image", "image": imgs[idx]})
            messages = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                {"role": "user", "content": content},
            ]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[prompt], images=imgs, return_tensors="pt", padding=True).to(model.device)
            with torch.inference_mode():
                out_ids = model.generate(**inputs, max_new_tokens=384, do_sample=False)
            raw_text = processor.decode(out_ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            parsed, has_think, valid = parse_tracevlm_output(raw_text)
            resp = json.dumps({
                "duration": dur, "timestamps": ts, "frames_b64": b64s,
                "raw_output": raw_text, "parsed": parsed, "has_think": has_think, "schema_valid": valid,
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(resp)

    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
