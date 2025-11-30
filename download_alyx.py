
# download_alyx.py
# Cross-platform Python script that clones and pulls the "Who Is Alyx?" dataset
# with robust retries. Useful if you prefer double-clicking a .py file.
# Requires: Python 3.10+, Git installed, and network access.

import os
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = os.environ.get("ALYX_REPO", "https://github.com/cschell/who-is-alyx.git")
TARGET_DIR = Path(os.environ.get("ALYX_DIR", Path.cwd() / "who-is-alyx"))
MAX_ATTEMPTS = int(os.environ.get("ALYX_MAX_ATTEMPTS", "20"))
JOBS = os.environ.get("ALYX_JOBS", "4")

def run(cmd, cwd=None, check=True):
    print(f"$ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(proc.stdout)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")
    return proc

def ensure_git():
    try:
        run(["git", "--version"], check=True)
    except Exception as e:
        print("Git not found. Install from https://git-scm.com/downloads and retry.")
        sys.exit(1)

def ensure_python():
    print(f"Using Python {sys.version.split()[0]}")

def ensure_dvc():
    try:
        run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"], check=True)
        run([sys.executable, "-m", "pip", "install", 'dvc[s3,gdrive,azure,gs,ssh]'], check=True)
        run(["dvc", "--version"], check=True)
    except Exception as e:
        print("Failed to install DVC:", e)
        sys.exit(1)

def git_clone_or_update():
    if not (TARGET_DIR / ".git").exists():
        TARGET_DIR.mkdir(parents=True, exist_ok=True)
        for attempt in range(1, 6):
            try:
                run(["git", "clone", "--depth", "1", REPO_URL, str(TARGET_DIR)], check=True)
                return
            except Exception as e:
                print(f"git clone failed (attempt {attempt}/5). Sleeping 5s...")
                time.sleep(5)
        print("git clone failed after 5 attempts.")
        sys.exit(1)
    else:
        try:
            run(["git", "fetch", "--all", "--prune"], cwd=TARGET_DIR, check=True)
            run(["git", "reset", "--hard", "origin/HEAD"], cwd=TARGET_DIR, check=True)
        except Exception as e:
            print("git update failed:", e)
            # Not fatal; continue

def dvc_pull_with_retry():
    # Tweak git low speed (helpful on flaky networks)
    try:
        run(["git", "config", "--global", "http.lowSpeedLimit", "1000"], check=False)
        run(["git", "config", "--global", "http.lowSpeedTime", "120"], check=False)
    except Exception:
        pass

    delay = 3
    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"\n=== dvc pull attempt {attempt}/{MAX_ATTEMPTS} (jobs={JOBS}) ===")
        proc = subprocess.run(["dvc", "pull", "--jobs", str(JOBS), "-v"], cwd=TARGET_DIR)
        # Check if data is fully up-to-date
        status = subprocess.run(["dvc", "status", "-c"], cwd=TARGET_DIR, capture_output=True, text=True)
        if status.returncode == 0 and ("Data is up to date" in status.stdout or status.stdout.strip() == ""):
            print("All data pulled successfully.")
            return True
        else:
            print("Partial/failed pull or remaining files detected.")
            print(f"Sleeping {delay}s before retry...")
            time.sleep(delay)
            delay = min(delay * 2, 120)
    return False

def main():
    ensure_git()
    ensure_python()
    ensure_dvc()
    git_clone_or_update()
    ok = dvc_pull_with_retry()
    if not ok:
        print(f"DVC pull did not complete after {MAX_ATTEMPTS} attempts. Re-run the script to resume.")
        sys.exit(2)
    print("\nDone. Dataset at:", TARGET_DIR)

if __name__ == "__main__":
    main()
