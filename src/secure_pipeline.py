"""Security layer: AES-256-GCM protection of the dataset, sensitive fields and model artefact,
benchmarked against DES and 3DES (CBC).

Usage: python secure_pipeline.py <path-to-csv> <results-dir>
"""
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from Crypto.Cipher import DES, DES3
from Crypto.Util.Padding import pad, unpad
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from sklearn.ensemble import HistGradientBoostingClassifier

REPEATS = 10
SENSITIVE = ["Source IP Address", "Destination IP Address", "User Information",
             "Device Information", "Geo-location Data", "Proxy Information", "Payload Data"]


def time_it(fn, repeats=REPEATS):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return out, float(np.median(times))


def bench(data: bytes):
    rows = []
    mb = len(data) / 1e6

    key = AESGCM.generate_key(bit_length=256)
    nonce = os.urandom(12)
    aes = AESGCM(key)
    ct, enc = time_it(lambda: aes.encrypt(nonce, data, b"cybersecurity_attacks.csv"))
    pt, dec = time_it(lambda: aes.decrypt(nonce, ct, b"cybersecurity_attacks.csv"))
    assert pt == data
    tampered = bytearray(ct)
    tampered[100] ^= 1
    try:
        aes.decrypt(nonce, bytes(tampered), b"cybersecurity_attacks.csv")
        detected = False
    except InvalidTag:
        detected = True
    rows.append({"algorithm": "AES-256-GCM", "key_bits": 256, "block_bits": 128, "mode": "GCM (AEAD)",
                 "enc_s": enc, "dec_s": dec, "enc_MBps": mb / enc, "dec_MBps": mb / dec,
                 "ciphertext_overhead_bytes": len(ct) - len(data), "tamper_detected": detected})

    for name, mod, klen, kbits in [("DES", DES, 8, 56), ("3DES (EDE3)", DES3, 24, 112)]:
        k = os.urandom(klen) if mod is DES else DES3.adjust_key_parity(os.urandom(24))
        iv = os.urandom(8)
        ct, enc = time_it(lambda: mod.new(k, mod.MODE_CBC, iv).encrypt(pad(data, 8)), repeats=3)
        pt, dec = time_it(lambda: unpad(mod.new(k, mod.MODE_CBC, iv).decrypt(ct), 8), repeats=3)
        assert pt == data
        tampered = bytearray(ct)
        tampered[100] ^= 1
        try:
            unpad(mod.new(k, mod.MODE_CBC, iv).decrypt(bytes(tampered)), 8)
            detected = False  # CBC decrypts silently: modification is not detected
        except ValueError:
            detected = True
        rows.append({"algorithm": name, "key_bits": kbits, "block_bits": 64, "mode": "CBC",
                     "enc_s": enc, "dec_s": dec, "enc_MBps": mb / enc, "dec_MBps": mb / dec,
                     "ciphertext_overhead_bytes": len(ct) - len(data), "tamper_detected": detected})
    return rows


def field_level(df: pd.DataFrame):
    """Encrypt each sensitive cell with AES-256-GCM (fresh nonce per cell)."""
    aes = AESGCM(AESGCM.generate_key(bit_length=256))
    enc_df = df.copy()
    t0 = time.perf_counter()
    for col in SENSITIVE:
        enc_df[col] = [None if pd.isna(v) else (lambda n: (n + aes.encrypt(n, str(v).encode(), col.encode())).hex())(os.urandom(12))
                       for v in df[col]]
    enc_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    for col in SENSITIVE:
        dec = [None if not isinstance(v, str) else aes.decrypt(bytes.fromhex(v)[:12], bytes.fromhex(v)[12:], col.encode()).decode()
               for v in enc_df[col]]
        assert all(a == b or (a is None and pd.isna(b)) for a, b in zip(dec, df[col]))
    dec_s = time.perf_counter() - t0
    cells = int(df[SENSITIVE].notna().to_numpy().sum())
    return {"columns": len(SENSITIVE), "cells": cells, "enc_s": enc_s, "dec_s": dec_s,
            "us_per_cell_enc": enc_s / cells * 1e6}


def pipeline_overhead(csv_path: str, df: pd.DataFrame):
    """End-to-end: decrypt dataset in memory, train, then encrypt + hash the model artefact."""
    raw = Path(csv_path).read_bytes()
    aes = AESGCM(AESGCM.generate_key(bit_length=256))
    nonce = os.urandom(12)
    blob = aes.encrypt(nonce, raw, None)
    X = df[["Source Port", "Destination Port", "Packet Length"]].to_numpy()
    y = df["Attack Type"].to_numpy()

    t0 = time.perf_counter()
    HistGradientBoostingClassifier(random_state=42).fit(X, y)
    plain_train = time.perf_counter() - t0

    t0 = time.perf_counter()
    plain = aes.decrypt(nonce, blob, None)
    t_dec = time.perf_counter() - t0
    from io import BytesIO
    d2 = pd.read_csv(BytesIO(plain))
    t0 = time.perf_counter()
    model = HistGradientBoostingClassifier(random_state=42).fit(
        d2[["Source Port", "Destination Port", "Packet Length"]].to_numpy(), d2["Attack Type"].to_numpy())
    t_train = time.perf_counter() - t0
    t0 = time.perf_counter()
    mbytes = pickle.dumps(model)
    digest = hashlib.sha256(mbytes).hexdigest()
    n2 = os.urandom(12)
    sealed = aes.encrypt(n2, mbytes, digest.encode())
    t_seal = time.perf_counter() - t0
    return {"dataset_decrypt_s": t_dec, "train_s": t_train, "train_plain_s": plain_train,
            "model_seal_s": t_seal, "model_bytes": len(mbytes), "sealed_bytes": len(sealed),
            "model_sha256": digest,
            "overhead_pct": (t_dec + t_seal) / t_train * 100}


def main(csv_path, out_dir):
    out = Path(out_dir)
    data = Path(csv_path).read_bytes()
    df = pd.read_csv(csv_path)
    rows = bench(data)
    pd.DataFrame(rows).to_csv(out / "crypto_benchmark.csv", index=False)
    fl = field_level(df)
    po = pipeline_overhead(csv_path, df)
    res = {"dataset_bytes": len(data), "benchmark": rows, "field_level": fl, "pipeline": po}
    (out / "crypto_summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
