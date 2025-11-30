# build_200_seq_npz.py
import os
import re
import numpy as np
import pandas as pd
from glob import glob

# =====================================
# CONFIG
# =====================================
BASE_DIR = r"F:\thesis\dataset\WhoIsAlyx\who-is-alyx"
SUMMARY_PATH = os.path.join(BASE_DIR, "summary.csv")

WINDOW_LEN = 200   # sequence length (time steps)

# Output NPZ (cleaned + normalized, with height & weight)
OUT_PATH_CLEAN = os.path.join(
    BASE_DIR,
    "wia_xr_gender_age_height_weight_seq_200_with_pid_clean.npz"
)


# =====================================
# 1. LOAD SUMMARY (gender + age + height + weight)
# =====================================
summary = pd.read_csv(SUMMARY_PATH)

# Ensure player_id int
summary["player_id"] = summary["player_id"].astype(int)

# Normalize gender text (lowercase, strip)
summary["gender"] = summary["gender"].astype(str).str.strip().str.lower()

# Map gender -> 0/1
gender_map = {"male": 1, "female": 0}
summary["gender_num"] = summary["gender"].map(gender_map)

if summary["gender_num"].isna().any():
    print("[WARN] Some gender values could not be mapped to 0/1:")
    print(summary[summary["gender_num"].isna()][["player_id", "gender"]])

# Build lookup dicts
gender_lookup = summary.set_index("player_id")["gender_num"].to_dict()
age_lookup    = summary.set_index("player_id")["age"].to_dict()

# Height & weight columns from your summary.csv
# Column names in /mnt/data/summary.csv:
#   'height in cm', 'weight in kg'
height_lookup = summary.set_index("player_id")["height in cm"].to_dict()
weight_lookup = summary.set_index("player_id")["weight in kg"].to_dict()

print(f"Loaded {len(gender_lookup)} players with gender.")
print(f"Loaded {len(age_lookup)} players with age.")
print(f"Loaded {len(height_lookup)} players with height.")
print(f"Loaded {len(weight_lookup)} players with weight.")


# =====================================
# 2. HELPER: EXTRACT player_id FROM PATH
# =====================================
def extract_player_id_from_path(path: str):
    """
    Expect path like:
      ...\\players\\01\\2021-12-22\\eye-tracking.csv
    We want '01' -> 1
    """
    parts = os.path.normpath(path).split(os.sep)
    if len(parts) < 3:
        return None
    player_folder = parts[-3]   # e.g. '01'
    m = re.search(r"(\d+)", player_folder)
    if m:
        return int(m.group(1))
    return None


# =====================================
# 3. FIND ALL eye-tracking FILES AND BUILD SEQUENCES
# =====================================
eye_files = glob(os.path.join(BASE_DIR, "players", "*", "*", "eye-tracking.csv"))
print("Found eye-tracking files:", len(eye_files))

all_X = []
all_gender = []
all_age = []
all_height = []
all_weight = []
all_pid = []

eye_feature_cols = None
ctrl_feature_cols = None

skipped_sessions = 0
used_sessions = 0

for eye_path in eye_files:
    pid = extract_player_id_from_path(eye_path)
    if pid is None:
        print("[SKIP] Could not extract player_id from:", eye_path)
        skipped_sessions += 1
        continue

    # We need gender, age, height, weight for this player
    if (pid not in gender_lookup or
        pid not in age_lookup or
        pid not in height_lookup or
        pid not in weight_lookup):
        print(f"[SKIP] player_id {pid} missing gender/age/height/weight in summary for {eye_path}")
        skipped_sessions += 1
        continue

    # Grab meta values
    gender_num = gender_lookup[pid]
    age_val = float(age_lookup[pid])
    h_val = float(height_lookup[pid])
    w_val = float(weight_lookup[pid])

    # If height/weight is NaN, skip this player/session
    if np.isnan(h_val) or np.isnan(w_val):
        print(f"[SKIP] player_id {pid} has NaN height/weight in summary; skipping {eye_path}")
        skipped_sessions += 1
        continue

    # vr-controllers path in same folder
    session_dir = os.path.dirname(eye_path)
    ctrl_path = os.path.join(session_dir, "vr-controllers.csv")
    if not os.path.exists(ctrl_path):
        print(f"[SKIP] No vr-controllers.csv for session {session_dir}")
        skipped_sessions += 1
        continue

    try:
        df_eye = pd.read_csv(eye_path)
        df_ctrl = pd.read_csv(ctrl_path)
    except Exception as e:
        print("[ERROR] reading files:", eye_path, "or", ctrl_path, ":", e)
        skipped_sessions += 1
        continue

    if df_eye.empty or df_ctrl.empty:
        print("[SKIP] Empty eye or ctrl file in", session_dir)
        skipped_sessions += 1
        continue

    # ---- NUMERIC EYE FEATURES ----
    num_eye = df_eye.select_dtypes(include=[np.number]).copy()
    for col in ["player_id", "gender", "age"]:
        if col in num_eye.columns:
            num_eye = num_eye.drop(columns=[col])

    # ---- NUMERIC CONTROLLER FEATURES ----
    num_ctrl = df_ctrl.select_dtypes(include=[np.number]).copy()
    for col in ["player_id", "gender", "age"]:
        if col in num_ctrl.columns:
            num_ctrl = num_ctrl.drop(columns=[col])

    if num_eye.shape[1] == 0 or num_ctrl.shape[1] == 0:
        print("[SKIP] No numeric features in eye or ctrl for", session_dir)
        skipped_sessions += 1
        continue

    # ---- ALIGN FEATURE COLUMNS (EYE) ----
    if eye_feature_cols is None:
        eye_feature_cols = num_eye.columns.tolist()
        print("Using eye feature columns:", eye_feature_cols)
    else:
        # ensure all expected cols exist, fill missing with 0
        for col in eye_feature_cols:
            if col not in num_eye.columns:
                num_eye[col] = 0.0
        # drop any extras
        extra_eye = [c for c in num_eye.columns if c not in eye_feature_cols]
        if extra_eye:
            num_eye = num_eye.drop(columns=extra_eye)
        # reorder
        num_eye = num_eye[eye_feature_cols]

    # ---- ALIGN FEATURE COLUMNS (CTRL) ----
    if ctrl_feature_cols is None:
        ctrl_feature_cols = num_ctrl.columns.tolist()
        print("Using controller feature columns:", ctrl_feature_cols)
    else:
        for col in ctrl_feature_cols:
            if col not in num_ctrl.columns:
                num_ctrl[col] = 0.0
        extra_ctrl = [c for c in num_ctrl.columns if c not in ctrl_feature_cols]
        if extra_ctrl:
            num_ctrl = num_ctrl.drop(columns=extra_ctrl)
        num_ctrl = num_ctrl[ctrl_feature_cols]

    # ---- ALIGN LENGTHS ----
    n_eye = len(num_eye)
    n_ctrl = len(num_ctrl)
    n = min(n_eye, n_ctrl)

    if n < WINDOW_LEN:
        print(f"[SKIP] Session too short after alignment (n={n}) in {session_dir}")
        skipped_sessions += 1
        continue

    num_eye = num_eye.iloc[:n]
    num_ctrl = num_ctrl.iloc[:n]

    eye_data = num_eye.values    # [n, Fe]
    ctrl_data = num_ctrl.values  # [n, Fc]

    combined = np.concatenate([eye_data, ctrl_data], axis=1)  # [n, Fe+Fc]

    # ---- CUT INTO WINDOWS ----
    start = 0
    while start + WINDOW_LEN <= n:
        seq = combined[start:start + WINDOW_LEN]   # [WINDOW_LEN, Fe+Fc]
        all_X.append(seq)
        all_gender.append(gender_num)
        all_age.append(age_val)
        all_height.append(h_val)
        all_weight.append(w_val)
        all_pid.append(pid)
        start += WINDOW_LEN

    used_sessions += 1

print("Used sessions:", used_sessions)
print("Skipped sessions:", skipped_sessions)
print("Total sequences collected:", len(all_X))

if not all_X:
    raise SystemExit("No sequences collected. Check data and settings.")


# =====================================
# 4. STACK ARRAYS
# =====================================
X = np.stack(all_X, axis=0)                     # [N, T, F_total]
y_gender = np.array(all_gender, dtype=np.int64) # [N]
y_age = np.array(all_age, dtype=np.float32)     # [N]
y_height = np.array(all_height, dtype=np.float32)  # [N]
y_weight = np.array(all_weight, dtype=np.float32)  # [N]
pids = np.array(all_pid, dtype=np.int64)        # [N]

Fe = len(eye_feature_cols)
Fc = len(ctrl_feature_cols)
F_total = Fe + Fc

eye_prefixed = ["eye_" + c for c in eye_feature_cols]
ctrl_prefixed = ["ctrl_" + c for c in ctrl_feature_cols]
feature_cols = eye_prefixed + ctrl_prefixed

print("Raw X shape:", X.shape)
print("y_gender shape:", y_gender.shape)
print("y_age shape:", y_age.shape)
print("y_height shape:", y_height.shape)
print("y_weight shape:", y_weight.shape)
print("pids shape:", pids.shape)
print("Total features:", F_total)


# =====================================
# 5. DROP PROBLEMATIC FEATURES (gaze_sensitive) + CLEAN + NORMALIZE
#    (this is your old clean_xr_gender_age_npz.py logic)
# =====================================

print("\n[Cleaning & normalizing features]")

# 5.1 Drop any feature whose name contains "gaze_sensitive"
drop_names = []
for i, name in enumerate(feature_cols):
    if "gaze_sensitive" in name:   # catches eye_gaze_sensitive
        drop_names.append(name)

if drop_names:
    print("Dropping problematic features:", drop_names)
    keep_indices = [i for i, n in enumerate(feature_cols) if n not in drop_names]
    feature_cols = [feature_cols[i] for i in keep_indices]
    X = X[:, :, keep_indices]
else:
    print("No problematic features found to drop.")

print("After drop, X shape:", X.shape)
print("Kept features:", len(feature_cols))

# 5.2 Replace NaN/Inf with 0 in X
nan_count = np.isnan(X).sum()
inf_count = np.isinf(X).sum()
print("NaN count before:", nan_count)
print("Inf count before:", inf_count)

X = np.where(np.isnan(X), 0.0, X)
X = np.where(np.isinf(X), 0.0, X)

# 5.3 Standardize features: (x - mean) / std over all sequences and timesteps
N, T, F = X.shape
X_flat = X.reshape(-1, F)   # [N*T, F]

means = X_flat.mean(axis=0)
stds  = X_flat.std(axis=0)
stds[stds == 0] = 1.0   # avoid division by zero

X_flat_norm = (X_flat - means) / stds
X_norm = X_flat_norm.reshape(N, T, F)

print("Normalized X: mean≈", float(X_norm.mean()), "std≈", float(X_norm.std()))


# =====================================
# 6. SAVE FINAL CLEAN NPZ (WITH HEIGHT & WEIGHT)
# =====================================
np.savez_compressed(
    OUT_PATH_CLEAN,
    X=X_norm.astype(np.float32),
    y_gender=y_gender.astype(np.int64),
    y_age=y_age.astype(np.float32),
    y_height=y_height.astype(np.float32),
    y_weight=y_weight.astype(np.float32),
    player_ids=pids.astype(np.int64),
    feature_cols=np.array(feature_cols),
    means=means,
    stds=stds,
)

print("\nSaved cleaned XR data with height & weight to:")
print(" ", OUT_PATH_CLEAN)
