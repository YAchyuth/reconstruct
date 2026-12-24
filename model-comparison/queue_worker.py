#!/usr/bin/env python3
"""Runs the jobs in queue.json, one per GPU, without needing anyone connected.  queue_worker.py GPU
A failed job is recorded and skipped. Waits politely if someone else is using the GPU or the disk is nearly full."""
import fcntl, json, os, shutil, subprocess, sys, time
from pathlib import Path
R = Path(__file__).resolve().parent; gpu = sys.argv[1]; SF = R / "status.json"

def locked(fn):
    with open(R / ".qlock", "w") as l:
        fcntl.flock(l, fcntl.LOCK_EX)
        st = json.loads(SF.read_text()) if SF.exists() else {}
        out = fn(st); SF.write_text(json.dumps(st, indent=1))
    for f in ("status.json", "results.json", "queue.json"):
        if (R / f).exists(): shutil.copy(R / f, R / "docs" / f)
    return out

def pick(st):
    jobs = json.loads((R / "queue.json").read_text()); waiting = False
    for j in jobs:
        if j.get("cpu", False) != (gpu == "cpu"): continue
        s = st.get(j["id"], {}).get("state")
        if s: waiting |= s == "running"; continue
        f = j.get("file")
        if f and (not (R / f).exists() or (R / (f + ".part")).exists()): waiting = True; continue
        need = [st.get(d, {}).get("state") for d in j.get("after", [])]
        if any(n in ("failed", "skipped") for n in need):
            st[j["id"]] = {"state": "skipped", "why": "an earlier step it needs failed"}; continue
        if all(n == "done" for n in need):
            st[j["id"]] = {"state": "running", "gpu": gpu, "start": time.strftime("%m-%d %H:%M")}; return j
        waiting = True
    return "wait" if waiting else None

def gpu_busy():
    if gpu == "cpu": return False
    q = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return int(q.strip() or 0) > 1500

while True:
    if gpu_busy() or shutil.disk_usage(R).free < 22e9: time.sleep(60); continue
    j = locked(pick)
    if j is None: print("queue finished"); break
    if j == "wait": time.sleep(20); continue
    t = time.time(); env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="" if gpu == "cpu" else gpu)
    with open(R / f"logs/{j['id']}.log", "w") as log:
        p = subprocess.Popen(["bash", "job.sh", *j["run"]], cwd=R, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try: code = p.wait(j.get("limit", 180) * 60)
        except subprocess.TimeoutExpired: os.killpg(p.pid, 15); time.sleep(10); code = "time limit"
    def done(st):
        st[j["id"]].update(state="done" if code == 0 else "failed", minutes=round((time.time() - t) / 60, 1))
        if code: st[j["id"]]["why"] = str(code)
    locked(done); print(time.strftime("%H:%M"), j["id"], code, flush=True)
