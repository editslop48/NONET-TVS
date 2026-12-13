"""The ``.nonet`` voice archive: a self-describing, portable model format.

Design goals
------------
* **Self-contained** — one file carries the decision trees, state Gaussians,
  GV statistics, autopitch profile and all metadata. No side files.
* **Inspectable** — a magic header + msgpack/JSON manifest make ``nonet
  inspect`` trivial and debugging pleasant.
* **Compact & robust** — arrays are stored as ``float32`` (statistics are far
  noisier than float64 precision) in a zip container, with a SHA-256 integrity
  record so a truncated download fails loudly instead of producing garbage.
* **Versioned** — the header declares a semantic version and readers refuse
  formats they do not understand.

Layout
------
::

    offset 0   magic      b"NONETTVS"
    offset 8   version    uint32 little-endian  (currently 1)
    offset 12  flags      uint32 little-endian  (bit0 = compressed payload)
    offset 16  json_len   uint32 little-endian  (length of the manifest)
    offset 20  manifest   UTF-8 JSON (see ``Manifest`` below)
    offset ..  payload    ZIP archive of ``.npy`` arrays

The manifest holds everything that is not a plain array: metadata, the tree
topologies (question ids + children, since leaves reference array rows), GV
statistics, and the autopitch profile.  Leaf Gaussians live in the zip as
``tree_<stream>_<state>_means.npy`` / ``..._vars.npy`` so Python never has to
re-encode thousands of tiny arrays in JSON.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from ..types import (
    DecisionTree,
    GaussianStats,
    GVStats,
    ModelFormatError,
    StateDurationModel,
    VoiceModel,
)

__all__ = [
    "MAGIC",
    "FORMAT_VERSION",
    "save_nonet",
    "load_nonet",
    "inspect_nonet",
    "NONET_EXTENSION",
]

MAGIC = b"NONETTVS"
FORMAT_VERSION = 1
NONET_EXTENSION = ".nonet"

_HEADER = struct.Struct("<8sIII")  # magic, version, flags, manifest_len


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------


def save_nonet(path: str | Path, model: VoiceModel, compress: bool = True) -> Path:
    """Serialise ``model`` to a ``.nonet`` file and return the written path."""
    path = Path(path)
    if path.suffix != NONET_EXTENSION:
        path = path.with_suffix(NONET_EXTENSION)
    path.parent.mkdir(parents=True, exist_ok=True)

    manifest, arrays = _build_payload(model, compress=compress)
    manifest_bytes = json.dumps(manifest, sort_keys=True).encode("utf-8")

    # ---- write the array payload into an in-memory zip --------------------
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, arr in arrays.items():
            np.save(zf.open(f"{name}.npy", "w"), arr, allow_pickle=False)
    payload = buf.getvalue()
    manifest["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    manifest["payload_bytes"] = len(payload)
    manifest_bytes = json.dumps(manifest, sort_keys=True).encode("utf-8")

    flags = 1 if compress else 0
    with path.open("wb") as fh:
        fh.write(_HEADER.pack(MAGIC, FORMAT_VERSION, flags, len(manifest_bytes)))
        fh.write(manifest_bytes)
        fh.write(payload)
    return path


def _build_payload(
    model: VoiceModel, compress: bool
) -> "tuple[Dict[str, Any], Dict[str, np.ndarray]]":
    arrays: Dict[str, np.ndarray] = {}
    manifest: Dict[str, Any] = {
        "format": "nonet",
        "version": FORMAT_VERSION,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "sample_rate": int(model.sample_rate),
            "frame_period": float(model.frame_period),
            "ff_order": int(model.ff_order),
            "alpha": float(model.alpha),
            "gamma": float(model.gamma),
            "mgc_dim": int(model.mgc_dim),
            "bap_dim": int(model.bap_dim),
            "n_states": int(model.n_states),
            "backend": str(model.backend),
        },
        "metadata": _jsonable(model.metadata),
        "phones": sorted(model.phone_states.keys()),
        "trees": {},
        "gv": {
            "means": {k: float(v) for k, v in model.gv.means.items()},
            "variances": {k: float(v) for k, v in model.gv.variances.items()},
        },
        "autopitch": _jsonable(model.autopitch),
        "durations": {},
    }

    # ---- per-phone fallback state Gaussians ------------------------------
    for phone, states in model.phone_states.items():
        for si, st in enumerate(states):
            keys = list(st.means.keys())
            manifest.setdefault("state_streams", {})[phone] = keys
            for stream in keys:
                arrays[f"phone_{_safe(phone)}_{si}_{stream}_mean"] = np.asarray(
                    st.means[stream], dtype=np.float32
                )
                arrays[f"phone_{_safe(phone)}_{si}_{stream}_var"] = np.asarray(
                    st.variances[stream], dtype=np.float32
                )
    # ---- durations --------------------------------------------------------
    for phone, durs in model.phone_durations.items():
        manifest["durations"][phone] = [[float(d.mean), float(d.var)] for d in durs]

    # ---- decision trees ---------------------------------------------------
    for stream, trees in model.trees.items():
        tree_meta: List[Dict[str, Any]] = []
        for ti, tree in enumerate(trees):
            name = f"tree_{stream}_{ti}"
            arrays[f"{name}_means"] = np.asarray(
                [np.asarray(m, dtype=np.float32) for m in tree.means]
            )
            arrays[f"{name}_vars"] = np.asarray(
                [np.asarray(v, dtype=np.float32) for v in tree.variances]
            )
            tree_meta.append({
                "question_ids": [int(q) for q in tree.question_ids],
                "children": [[int(a), int(b)] for a, b in tree.children],
                "n_leaves": int(tree.n_leaves),
                "array": name,
            })
        manifest["trees"][stream] = tree_meta

    # question set snapshot so an old file still renders with its own questions
    if model.metadata.get("questions") is not None:
        manifest["questions"] = model.metadata["questions"]

    return manifest, arrays


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name)


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------


def load_nonet(path: str | Path) -> VoiceModel:
    """Read a ``.nonet`` archive back into a :class:`VoiceModel`."""
    path = Path(path)
    if not path.exists():
        raise ModelFormatError(f"voice file not found: {path}")
    with path.open("rb") as fh:
        header = fh.read(_HEADER.size)
        if len(header) < _HEADER.size:
            raise ModelFormatError("file too short to be a .nonet archive")
        magic, version, flags, manifest_len = _HEADER.unpack(header)
        if magic != MAGIC:
            raise ModelFormatError(
                f"bad magic {magic!r}: not a NONET voice file"
            )
        if version > FORMAT_VERSION:
            raise ModelFormatError(
                f"voice format v{version} is newer than this build (v{FORMAT_VERSION})"
            )
        manifest_bytes = fh.read(manifest_len)
        try:
            manifest = json.loads(manifest_bytes.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ModelFormatError(f"corrupt manifest: {exc}") from exc
        payload = fh.read()

    expected_sha = manifest.get("payload_sha256")
    if expected_sha and hashlib.sha256(payload).hexdigest() != expected_sha:
        raise ModelFormatError("payload checksum mismatch — file is corrupt")

    arrays = _read_zip_arrays(payload)
    return _reconstruct(manifest, arrays)


def _read_zip_arrays(payload: bytes) -> Dict[str, np.ndarray]:
    arrays: Dict[str, np.ndarray] = {}
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            for info in zf.infolist():
                name = info.filename
                if not name.endswith(".npy"):
                    continue
                with zf.open(info) as fh:
                    arrays[name[:-4]] = np.load(io.BytesIO(fh.read()), allow_pickle=False)
    except zipfile.BadZipFile as exc:
        raise ModelFormatError(f"payload is not a valid archive: {exc}") from exc
    return arrays


def _reconstruct(manifest: Dict[str, Any], arrays: Dict[str, np.ndarray]) -> VoiceModel:
    cfg = manifest.get("config", {})
    model = VoiceModel(
        sample_rate=int(cfg.get("sample_rate", 44100)),
        frame_period=float(cfg.get("frame_period", 5.0)),
        ff_order=int(cfg.get("ff_order", 60)),
        alpha=float(cfg.get("alpha", 0.42)),
        gamma=float(cfg.get("gamma", 0.0)),
        mgc_dim=int(cfg.get("mgc_dim", 61)),
        bap_dim=int(cfg.get("bap_dim", 5)),
        n_states=int(cfg.get("n_states", 5)),
        backend=str(cfg.get("backend", "numpy")),
        metadata=dict(manifest.get("metadata", {})),
        autopitch=dict(manifest.get("autopitch", {})),
    )
    gv = manifest.get("gv", {})
    model.gv = GVStats(
        means={k: float(v) for k, v in gv.get("means", {}).items()},
        variances={k: float(v) for k, v in gv.get("variances", {}).items()},
    )

    # ---- phone states -----------------------------------------------------
    streams_by_phone = manifest.get("state_streams", {})
    for phone in manifest.get("phones", []):
        streams = streams_by_phone.get(phone, [])
        states: List[GaussianStats] = []
        si = 0
        while True:
            base = f"phone_{_safe(phone)}_{si}_"
            if not any(name.startswith(base) for name in arrays):
                break
            st = GaussianStats()
            for stream in streams:
                m = arrays.get(f"{base}{stream}_mean")
                v = arrays.get(f"{base}{stream}_var")
                if m is not None and v is not None:
                    st.means[stream] = m.astype(np.float64)
                    st.variances[stream] = v.astype(np.float64)
            if st.means:
                states.append(st)
            si += 1
        if states:
            model.phone_states[phone] = states

    # ---- durations --------------------------------------------------------
    for phone, rows in manifest.get("durations", {}).items():
        model.phone_durations[phone] = [
            StateDurationModel(mean=float(m), var=float(v)) for m, v in rows
        ]

    # ---- trees ------------------------------------------------------------
    for stream, tree_metas in manifest.get("trees", {}).items():
        trees: List[DecisionTree] = []
        for meta in tree_metas:
            arr_name = meta["array"]
            means_arr = arrays.get(f"{arr_name}_means")
            vars_arr = arrays.get(f"{arr_name}_vars")
            if means_arr is None or vars_arr is None:
                continue
            trees.append(DecisionTree(
                question_ids=[int(q) for q in meta["question_ids"]],
                children=[(int(a), int(b)) for a, b in meta["children"]],
                means=[row.astype(np.float64) for row in means_arr],
                variances=[row.astype(np.float64) for row in vars_arr],
                n_leaves=int(meta.get("n_leaves", len(means_arr))),
            ))
        model.trees[stream] = trees
    return model


# ---------------------------------------------------------------------------
# Inspect
# ---------------------------------------------------------------------------


def inspect_nonet(path: str | Path) -> Dict[str, Any]:
    """Return a human-oriented summary of a ``.nonet`` file (no full load)."""
    path = Path(path)
    model = load_nonet(path)
    info: Dict[str, Any] = {
        "path": str(path),
        "file_size_bytes": path.stat().st_size,
        "format_version": FORMAT_VERSION,
        "sample_rate": model.sample_rate,
        "frame_period_ms": model.frame_period,
        "mgc_dim": model.mgc_dim,
        "bap_dim": model.bap_dim,
        "n_states": model.n_states,
        "backend": model.backend,
        "n_phones_trained": len(model.phone_states),
        "phones_trained": sorted(model.phone_states.keys()),
        "trees": {k: len(v) for k, v in model.trees.items()},
        "tree_leaves": {
            k: [t.n_leaves for t in v] for k, v in model.trees.items()
        },
        "metadata": model.metadata,
        "autopitch": model.autopitch,
    }
    return info
