"""
cmcg_core.py -- feature extraction and CMCG compiler/runtime used by the LAV-DF study.

Written by the notebook CMCG_LAVDF_revalidation.ipynb (cell "Write cmcg_core.py").
Everything here is plain Python so it can be shipped in the replication package.

Learned cross-modal edge function: the OFFICIAL SyncNet (Chung & Zisserman, 2016; Oxford VGG
`syncnet_python`, weights `syncnet_v2.model`). The architecture is imported from the official
repository (cloned at run time), not re-implemented, so the checkpoint loads exactly.
Face detection: OpenCV Haar cascade (+ optional LBF landmarks from opencv-contrib).
"""
import os, sys, subprocess, tempfile, math, hashlib, time, urllib.request, shutil, logging
from dataclasses import dataclass, field

import numpy as np
import cv2
from scipy import signal
from scipy.io import wavfile
from scipy.ndimage import median_filter

log = logging.getLogger("cmcg_core")

SYNCNET_REPO = "https://github.com/joonson/syncnet_python.git"
SYNCNET_WEIGHT_URLS = [
    "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model",
    "http://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model",
]
HAAR_URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_frontalface_default.xml"
LBF_URL = "https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml"


# ----------------------------------------------------------------------------------------------
# Assets
# ----------------------------------------------------------------------------------------------
def _download(urls, dest, min_bytes):
    if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
        return True
    if isinstance(urls, str):
        urls = [urls]
    for u in urls:
        try:
            log.info("downloading %s", u)
            urllib.request.urlretrieve(u, dest)
            if os.path.getsize(dest) >= min_bytes:
                return True
        except Exception as e:  # noqa
            log.warning("download failed (%s): %s", u, e)
    return False


def ensure_assets(asset_dir):
    """Returns dict with keys: syncnet_repo, syncnet_weights, haar, lbf (lbf may be None)."""
    os.makedirs(asset_dir, exist_ok=True)
    out = {}
    repo = os.path.join(asset_dir, "syncnet_python")
    if not os.path.exists(os.path.join(repo, "SyncNetModel.py")):
        subprocess.run(["git", "clone", "--depth", "1", SYNCNET_REPO, repo], check=True)
    out["syncnet_repo"] = repo
    # record the exact commit for the replication package
    try:
        out["syncnet_commit"] = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"],
                                               capture_output=True, text=True).stdout.strip()
    except Exception:
        out["syncnet_commit"] = "unknown"

    w = os.path.join(asset_dir, "syncnet_v2.model")
    if not _download(SYNCNET_WEIGHT_URLS, w, 1_000_000):
        raise RuntimeError(
            "Could not download syncnet_v2.model automatically. Download it manually from\n"
            "  http://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model\n"
            f"and place it at {w}")
    out["syncnet_weights"] = w

    haar = None
    try:
        p = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        if os.path.exists(p) and not cv2.CascadeClassifier(p).empty():
            haar = p
    except Exception:
        pass
    if haar is None:
        haar = os.path.join(asset_dir, "haarcascade_frontalface_default.xml")
        if not _download(HAAR_URL, haar, 100_000):
            raise RuntimeError("Could not obtain the Haar cascade XML.")
    out["haar"] = haar

    lbf = None
    if hasattr(cv2, "face"):
        lbf_path = os.path.join(asset_dir, "lbfmodel.yaml")
        if _download(LBF_URL, lbf_path, 10_000_000):
            lbf = lbf_path
    out["lbf"] = lbf
    return out


# ----------------------------------------------------------------------------------------------
# Video / audio IO
# ----------------------------------------------------------------------------------------------
def read_video_frames(path, max_frames=500):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, float(fps)


def read_audio_16k(path):
    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "a.wav")
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-ac", "1", "-vn",
                            "-acodec", "pcm_s16le", "-ar", "16000", wav], capture_output=True)
        if r.returncode != 0 or not os.path.exists(wav):
            return None
        sr, a = wavfile.read(wav)
    if sr != 16000 or a.size == 0:
        return None
    return a.astype(np.int16)


# ----------------------------------------------------------------------------------------------
# Face tracking and SyncNet-style cropping
# ----------------------------------------------------------------------------------------------
def detect_track(frames, haar, step=5, min_hit_frac=0.3):
    """Haar detection every `step` frames, linear interpolation + median smoothing in between.
    Returns (boxes[N,4] as x1,y1,x2,y2 or None, hit_fraction)."""
    n = len(frames)
    idx = list(range(0, n, step))
    hits = []
    for i in idx:
        g = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        h = g.shape[0]
        m = max(40, h // 8)
        f = haar.detectMultiScale(g, 1.1, 5, minSize=(m, m))
        if len(f):
            x, y, bw, bh = max(f, key=lambda b: b[2] * b[3])
            hits.append((i, x, y, x + bw, y + bh))
    hit_frac = len(hits) / max(len(idx), 1)
    if len(hits) < 2 or hit_frac < min_hit_frac:
        return None, hit_frac
    arr = np.array(hits, dtype=float)
    full = np.stack([np.interp(np.arange(n), arr[:, 0], arr[:, k]) for k in range(1, 5)], axis=1)
    for k in range(4):
        full[:, k] = median_filter(full[:, k], size=13, mode="nearest")
    return full, hit_frac


def crop_faces(frames, boxes, cs=0.4, out=224):
    """Replicates the crop geometry of the official syncnet_python run_pipeline.py (crop_scale 0.4)."""
    s = np.maximum(boxes[:, 3] - boxes[:, 1], boxes[:, 2] - boxes[:, 0]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    crops = np.zeros((len(frames), out, out, 3), dtype=np.uint8)
    for i, f in enumerate(frames):
        bs = s[i]
        bsi = int(bs * (1 + 2 * cs))
        p = cv2.copyMakeBorder(f, bsi, bsi, bsi, bsi, cv2.BORDER_CONSTANT, value=(110, 110, 110))
        my, mx = cy[i] + bsi, cx[i] + bsi
        face = p[int(my - bs): int(my + bs * (1 + 2 * cs)), int(mx - bs * (1 + cs)): int(mx + bs * (1 + cs))]
        if face.size == 0:
            continue
        crops[i] = cv2.resize(face, (out, out))
    return crops


# ----------------------------------------------------------------------------------------------
# Learned edge function: official SyncNet
# ----------------------------------------------------------------------------------------------
class SyncNetScorer:
    def __init__(self, repo_dir, weights_path=None, device=None):
        import torch
        self.torch = torch
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        from SyncNetModel import S  # official architecture
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = S(num_layers_in_fc_layers=1024).to(self.device).eval()
        self.weights_loaded = False
        if weights_path is not None:
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            own = self.model.state_dict()
            # old checkpoints lack BatchNorm `num_batches_tracked` counters (irrelevant at inference);
            # any other missing key means the architecture does not match and is a real error.
            missing = [k for k in own if k not in state and not k.endswith("num_batches_tracked")]
            if missing:
                raise RuntimeError(f"checkpoint is missing {len(missing)} keys, e.g. {missing[:3]}")
            for k, v in state.items():
                if k in own:
                    own[k].copy_(v)
            self.weights_loaded = True

    def score(self, crops, audio, vshift=15, batch=20, win=25):
        """crops: uint8 (N,224,224,3) BGR at 25 fps; audio: int16 @16 kHz.
        Returns dict(conf, offset, fconf[N'], win_means[k]) or None if too short."""
        import python_speech_features
        torch = self.torch
        mfcc = python_speech_features.mfcc(audio, 16000)              # (T,13)
        cct = torch.from_numpy(mfcc.T[None, None].astype(np.float32))  # (1,1,13,T)
        min_len = min(len(crops), int(math.floor(len(audio) / 640)))
        last = min_len - 5
        if last < 2 * vshift + 5:
            return None
        im_feat, cc_feat = [], []
        with torch.no_grad():
            for i in range(0, last, batch):
                hi = min(last, i + batch)
                im = np.stack([crops[v:v + 5] for v in range(i, hi)])           # (b,5,224,224,3)
                im = torch.from_numpy(im.astype(np.float32)).permute(0, 4, 1, 2, 3)  # (b,3,5,H,W)
                im_feat.append(self.model.forward_lip(im.to(self.device)).cpu())
                cc = torch.cat([cct[:, :, :, v * 4: v * 4 + 20] for v in range(i, hi)], 0)
                cc_feat.append(self.model.forward_aud(cc.to(self.device)).cpu())
        im_feat = torch.cat(im_feat, 0)
        cc_feat = torch.cat(cc_feat, 0)

        win_size = vshift * 2 + 1
        pad = torch.nn.functional.pad(cc_feat, (0, 0, vshift, vshift))
        dists = []
        for i in range(len(im_feat)):
            dists.append(torch.nn.functional.pairwise_distance(
                im_feat[[i], :].repeat(win_size, 1), pad[i:i + win_size, :]))
        mdist = torch.mean(torch.stack(dists, 1), 1)
        minval, minidx = torch.min(mdist, 0)
        med = torch.median(mdist)
        conf = float((med - minval).item())
        offset = int(vshift - minidx.item())
        fdist = np.stack([d[minidx].numpy() for d in dists])
        fconf = signal.medfilt(float(med.item()) - fdist, kernel_size=9)
        wm = [float(np.mean(fconf[a:a + win])) for a in range(0, len(fconf), win)
              if len(fconf[a:a + win]) >= win // 2]
        return {"conf": conf, "offset": offset, "fconf": fconf, "win_means": wm}


# ----------------------------------------------------------------------------------------------
# Classical features (V, A, C_va) -- inspectable signal-processing proxies, as in manuscript Sec. 7
# ----------------------------------------------------------------------------------------------
def fft_hf_lf_logratio(gray):
    f = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    mag = np.abs(f)
    h, w = mag.shape
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - h // 2) ** 2 + (xx - w // 2) ** 2)
    r = min(h, w) // 4
    return float(np.log((mag[dist > r].mean() + 1e-8) / (mag[dist <= r].mean() + 1e-8)))


_LBF_CACHE = {}


def landmark_signals(frames, boxes, lbf_model_path, stride=1):
    """Mouth-opening signal (inner-lip gap / face width) and landmark jitter via OpenCV LBF.
    Returns (mouth[N], jitter) or (None, None) if LBF unavailable / too many failures."""
    if lbf_model_path is None or not hasattr(cv2, "face"):
        return None, None
    fm = _LBF_CACHE.get(lbf_model_path)
    if fm is None:  # loading the 56 MB model is slow; do it once per process
        fm = cv2.face.createFacemarkLBF()
        fm.loadModel(lbf_model_path)
        _LBF_CACHE[lbf_model_path] = fm
    n = len(frames)
    mouth = np.full(n, np.nan)
    nose = np.full((n, 2), np.nan)
    for i in range(0, n, stride):
        g = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        x1, y1, x2, y2 = boxes[i]
        face = np.array([[int(x1), int(y1), int(x2 - x1), int(y2 - y1)]], dtype=np.int32)
        try:
            ok, lms = fm.fit(g, face)
        except Exception:
            continue
        if not ok or len(lms) == 0:
            continue
        p = lms[0][:, 0, :]
        width = max(float(x2 - x1), 1.0)
        mouth[i] = np.linalg.norm(p[62] - p[66]) / width
        nose[i] = p[27:36].mean(axis=0) / width
    ok_idx = np.where(~np.isnan(mouth))[0]
    if len(ok_idx) < max(10, 0.3 * (n / stride)):
        return None, None
    mouth = np.interp(np.arange(n), ok_idx, mouth[ok_idx])
    for k in range(2):
        nose[:, k] = np.interp(np.arange(n), ok_idx, nose[ok_idx, k])
    # jitter: std of the second difference of the (face-width-normalised) nose-region position
    jit = float(np.mean(np.std(np.diff(nose, n=2, axis=0), axis=0)))
    return mouth, jit


def audio_rms_25hz(audio, n_frames):
    a = audio.astype(np.float64) / 32768.0
    k = len(a) // 640
    rms = np.sqrt(np.mean(a[: k * 640].reshape(k, 640) ** 2, axis=1))
    return rms[:n_frames]


def max_xcorr(a, b, maxlag=5):
    best = -1.0
    for lag in range(-maxlag, maxlag + 1):
        if lag >= 0:
            x, y = a[lag:], b[: len(b) - lag]
        else:
            x, y = a[:lag], b[-lag:]
        m = min(len(x), len(y))
        if m < 10:
            continue
        x, y = x[:m], y[:m]
        if x.std() < 1e-9 or y.std() < 1e-9:
            continue
        best = max(best, float(np.corrcoef(x, y)[0, 1]))
    return 0.0 if best == -1.0 else best


def audio_features(audio):
    import librosa
    y = audio.astype(np.float32) / 32768.0
    flat = float(np.mean(librosa.feature.spectral_flatness(y=y)))
    try:
        f0, _, _ = librosa.pyin(y, fmin=65, fmax=400, sr=16000, frame_length=1024, hop_length=320)
        f0 = f0[~np.isnan(f0)]
        pitch_std = float(np.std(12 * np.log2(f0 / np.median(f0)))) if f0.size > 8 else np.nan
    except Exception:
        pitch_std = np.nan
    return flat, pitch_std


# ----------------------------------------------------------------------------------------------
# One clip -> raw feature row
# ----------------------------------------------------------------------------------------------
def extract_clip(path, assets, scorer, haar, max_frames=500, lm_stride=1):
    row = {"status": "ok", "fail_reason": ""}
    try:
        frames, fps = read_video_frames(path, max_frames)
        row["n_frames"], row["fps"] = len(frames), fps
        if len(frames) < 40:
            return {**row, "status": "fail", "fail_reason": "too_short"}
        audio = read_audio_16k(path)
        if audio is None or len(audio) < 16000:
            return {**row, "status": "fail", "fail_reason": "no_audio"}
        n = min(len(frames), len(audio) // 640)
        frames = frames[:n]
        boxes, hit = detect_track(frames, haar)
        row["face_hit_frac"] = hit
        if boxes is None:
            return {**row, "status": "fail", "fail_reason": "no_face"}

        crops = crop_faces(frames, boxes)
        # --- learned edge: official SyncNet ---
        sc = scorer.score(crops, audio)
        if sc is None:
            return {**row, "status": "fail", "fail_reason": "syncnet_too_short"}
        wm = sc["win_means"]
        row.update({"sn_conf": sc["conf"], "sn_offset": sc["offset"],
                    "sn_mean_fconf": float(np.mean(sc["fconf"])),
                    "sn_min_win": float(np.min(wm)) if wm else np.nan,
                    "sn_win_means": ";".join(f"{v:.4f}" for v in wm)})
        # --- V components ---
        gray_crops = [cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) for c in crops[::5]]
        row["v_hf_lf"] = float(np.mean([fft_hf_lf_logratio(g) for g in gray_crops]))
        mouth, jit = landmark_signals(frames, boxes, assets.get("lbf"), stride=lm_stride)
        row["v_jitter"] = jit if jit is not None else np.nan
        # --- A components ---
        flat, pstd = audio_features(audio)
        row["a_flat"], row["a_pitch_std"] = flat, pstd
        # --- classical C_va: max xcorr(mouth-opening, audio RMS) within +-5 frames ---
        if mouth is not None:
            rms = audio_rms_25hz(audio, n)
            m = min(len(mouth), len(rms))
            row["cva_classical"] = max_xcorr(mouth[:m], rms[:m])
            row["cva_source"] = "lbf_mouth"
        else:
            # documented fallback: lower-face motion energy instead of landmark mouth opening
            lower = [cv2.cvtColor(f[int(boxes[i][1] + 0.6 * (boxes[i][3] - boxes[i][1])):int(boxes[i][3]),
                                     int(boxes[i][0]):int(boxes[i][2])], cv2.COLOR_BGR2GRAY).astype(np.float32)
                     if int(boxes[i][3]) > int(boxes[i][1] + 0.6 * (boxes[i][3] - boxes[i][1])) else None
                     for i, f in enumerate(frames)]
            sig = np.zeros(n)
            for i in range(1, n):
                if lower[i] is not None and lower[i - 1] is not None and lower[i].shape == lower[i - 1].shape:
                    sig[i] = np.mean(np.abs(lower[i] - lower[i - 1]))
            rms = audio_rms_25hz(audio, n)
            m = min(len(sig), len(rms))
            row["cva_classical"] = max_xcorr(sig[:m], rms[:m])
            row["cva_source"] = "roi_motion_fallback"
    except Exception as e:  # noqa
        return {**row, "status": "fail", "fail_reason": f"exception:{type(e).__name__}:{e}"[:200]}
    return row


# ----------------------------------------------------------------------------------------------
# CMCG compiler + runtime verification (Algorithms 1 and 2 of the manuscript)
# ----------------------------------------------------------------------------------------------
@dataclass
class Contract:
    name: str
    modality_a: str
    modality_b: str
    policy: str
    threshold: float
    severity: str
    action: str

    def content_hash(self):
        payload = f"{self.modality_a}|{self.modality_b}|{self.policy}|{self.threshold}|{self.severity}|{self.action}"
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class CompiledEdge:
    contract: Contract
    edge_fn: object
    content_hash: str


@dataclass
class CMCG:
    nodes: set = field(default_factory=set)
    edges: dict = field(default_factory=dict)


def compile_cmcg(contracts, registry_fn, base_graph=None, incremental=False):
    """Algorithm 1. With incremental=True, edges whose contract content-hash is unchanged are reused."""
    t0 = time.perf_counter()
    g = CMCG()
    recompiled = reused = 0
    for c in contracts:
        g.nodes.update([c.modality_a, c.modality_b])
        h = c.content_hash()
        if incremental and base_graph is not None and c.name in base_graph.edges \
                and base_graph.edges[c.name].content_hash == h:
            g.edges[c.name] = base_graph.edges[c.name]
            reused += 1
            continue
        g.edges[c.name] = CompiledEdge(c, registry_fn(c.name), h)
        recompiled += 1
    return g, {"elapsed_s": time.perf_counter() - t0, "recompiled": recompiled,
               "reused": reused, "total": len(contracts)}


def runtime_verify(graph, X, weights=None, tau_global=None):
    """Algorithm 2. X maps node -> observation; each edge_fn(x_a, x_b) returns a score in [0,1]."""
    viol, score = {}, 0.0
    w_default = 1.0 / max(len(graph.edges), 1)
    for name, e in graph.edges.items():
        c = e.edge_fn(X[e.contract.modality_a], X[e.contract.modality_b])
        if c < e.contract.threshold:
            viol[name] = {"score": c, "severity": e.contract.severity, "action": e.contract.action}
        score += (weights[name] if weights else w_default) * c
    status = None if tau_global is None else ("Consistent" if score >= tau_global else "Inconsistent")
    return {"global_score": score, "violations": viol, "status": status}
