"""Leaf2Lead docking worker, made to run on GitHub Actions (also works on any computer).

Picks up queued docking jobs from the database, runs them with AutoDock Vina and saves the results.
Needs two environment variables: SUPABASE_URL and SUPABASE_SECRET_KEY.
"""
import datetime
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import requests

import docking

URL = os.environ["SUPABASE_URL"].rstrip("/")
KEY = os.environ["SUPABASE_SECRET_KEY"]
H = {"apikey": KEY, "Authorization": "Bearer " + KEY, "Content-Type": "application/json"}
MAX_MINUTES = float(os.getenv("MAX_MINUTES", "25"))
WORKERS = int(os.getenv("WORKERS", str(min(4, os.cpu_count() or 2))))
MAX_EXHAUSTIVENESS = 16
MAX_SMILES_LENGTH = 400
_pdb_cache = {}


def now(delta_minutes=0):
    return (datetime.datetime.utcnow() - datetime.timedelta(minutes=delta_minutes)).isoformat() + "Z"


def get_pdb(pdb_id):
    if pdb_id not in _pdb_cache:
        r = requests.get("https://files.rcsb.org/download/%s.pdb" % pdb_id.upper(), timeout=60)
        r.raise_for_status()
        _pdb_cache[pdb_id] = r.text
    return _pdb_cache[pdb_id]


def fetch_queued(n):
    r = requests.get(URL + "/rest/v1/docking_jobs", headers=H, timeout=60, params={
        "status": "eq.queued", "order": "created_at.asc", "limit": str(n),
        "select": "id,pdb_id,exhaustiveness,compounds(smiles)"})
    r.raise_for_status()
    return r.json()


def claim(job_id):
    """Marks the job as running. Returns True only if this worker got it first."""
    h = dict(H)
    h["Prefer"] = "return=representation"
    r = requests.patch(URL + "/rest/v1/docking_jobs", headers=h, timeout=60,
                       params={"id": "eq.%s" % job_id, "status": "eq.queued"},
                       json={"status": "running", "started_at": now()})
    return r.status_code < 300 and len(r.json()) > 0


def patch(job_id, fields):
    r = requests.patch(URL + "/rest/v1/docking_jobs", headers=H, timeout=60, params={"id": "eq.%s" % job_id}, json=fields)
    r.raise_for_status()


def reset_stale():
    """Puts jobs that were interrupted (running for over 30 minutes) back in the queue."""
    for params in ({"status": "eq.running", "started_at": "lt." + now(30)},
                   {"status": "eq.running", "started_at": "is.null", "created_at": "lt." + now(60)}):
        requests.patch(URL + "/rest/v1/docking_jobs", headers=H, timeout=60, params=params, json={"status": "queued"})


def finish_ok(job_id, res):
    first_pose = res["pose"].split("ENDMDL")[0] + "ENDMDL\n"
    patch(job_id, {"status": "done", "score_kcal_mol": round(res["score"], 2), "search_mode": res["mode"],
                   "pose_pdbqt": first_pose, "finished_at": now(), "error": None})


def finish_fail(job_id, msg):
    patch(job_id, {"status": "failed", "error": str(msg)[:300], "finished_at": now()})


def run_batch(pool, jobs):
    futures = {}
    for j in jobs:
        try:
            smiles = (j.get("compounds") or {}).get("smiles") or ""
            if not smiles or len(smiles) > MAX_SMILES_LENGTH:
                raise ValueError("This molecule is too large or has no structure, so it was not docked.")
            payload = {"smiles": smiles, "pdb_text": get_pdb(j["pdb_id"]),
                       "exhaustiveness": min(int(j.get("exhaustiveness") or 8), MAX_EXHAUSTIVENESS), "cpus": 1}
            futures[j["id"]] = pool.submit(docking.run_job, payload)
        except Exception as e:
            finish_fail(j["id"], e)
    for job_id, f in futures.items():
        try:
            finish_ok(job_id, f.result())
        except Exception as e:
            finish_fail(job_id, e)
    return len(jobs)


def main():
    reset_stale()
    deadline = time.time() + MAX_MINUTES * 60
    total = 0
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        while time.time() < deadline:
            claimed = [j for j in fetch_queued(WORKERS * 2) if claim(j["id"])]
            if not claimed:
                break
            total += run_batch(pool, claimed)
            print("Processed %d job(s) so far" % total, flush=True)
    print("Finished. Jobs processed in this run: %d" % total)


if __name__ == "__main__":
    main()
