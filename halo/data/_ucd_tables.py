"""Pre-baked zlib-compressed UCD category and NFC-mutability lookup tables for fast native init."""

from __future__ import annotations

import base64
import struct
import zlib

import numpy as np

_PREBAKED_ZLIB_B64: dict[str, str] = {
    "15.0.0": (
        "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"
        "uKWD6cdT7OpsZSfav9NbTNxfVJwbd4bS9nfFOWpw8Ut3g3bp8pv5dSo/nu16TmdceYXr6NTdwdH2q3y/uHuL09C29+9m7sovx67S"
        "0UvaL27B6CYKtkT8d8L5163a47UdXrP9Pm8Nc+rYciq+fdzkJBKJRCKRSCQSiUQikUgkEolEIpFIJBKJRCKRSCQSiUQikUgkEsmw"
        "Jvah5oRPkutG/ruNRCKRSCSSt2CURCKRSCQSiUQikUgkEolEIpFIJBLJn1jk0yXR2HbOdv8pDjDX7ejAoXyS5f/nUzPJMV+jVzbI"
        "/3I8J1f8xsLSiZt/dc78hCvwQHxJa2kqfO+h5IB9YW4sQ/8K5Ia/Otl7Ozetv8fnPv7tqPFulXx7YnTSsLD9kdJF3fUVm9Hi92Oa"
        "AZnE+LdX+f7P4esV1TZ70heYlnyfti7bV5irl3q9wFLjMB7H4ji0YDbmoBWLkcd5KGAPbJaRvaWahjasxGqswZ14E39AIcMw9GAb"
        "BrADe8FE1BQcjfdiLubhNCxCHlfiWhSwFj3YgsewDb+AOoj5Rh5r0YP16MUT2I69UFnGQzMuRBeuxd/gi1iFW/El/CO+jLtwNzbi"
        "QTyMTfgO1ChLzdAsP5aiExejgBtwIzZgIzZBjbbUKIzG2zAG0zEDJ2M2PohWLMXZ6MQ1KOAO3INeDOAV/B67sAfqbZaajHdiCmah"
        "DQU8hEfwXfShHz+DGmMpCwchC41xaIKDSTgUh2E6ZqIFrWjDqfgYOrECBaxBD/rwYzyL3+B5vAY1lmmhDUtxNjqxHFejgFuwBuvQ"
        "CzWOtlDAg+jDK9gNNZ4+hOPQjFnoPNhS16GA9bgP96MXG/Em1CGWOgLH4jg0YyGWoANd+DxWoheP4icYwGtQTTwOMBOLcQa68Fks"
        "xxW4EtfhevTi+/gBtqIfz2EQu6EmMD0ci5MwHfOxAO04BXksx5W4CgVcjwexGT/GVvTjSTyFAezAq1ATLTUROZyAOWjFXMxDATfi"
        "JtyMlfgHrMZa3IH16MWv8TwGsRsqRz9CFuNxCCYgh+Px5/gA/gLTcBJmoQUfxBwsQDtOxSIsRh5LcBbOxrm4ABfiIixDF66Acpgu"
        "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"
    ),
    "15.1.0": (
        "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"
    ),
}


def load_prebaked_unicode_tables(ucd_ver: str) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray] | None:
    """Return pre-baked ``(bmp_64k, supp_starts, supp_ends, supp_vals)`` for ``ucd_ver``, or ``None``."""
    blob = _PREBAKED_ZLIB_B64.get(ucd_ver)
    if blob is None:
        return None
    raw = zlib.decompress(base64.b64decode(blob))
    bmp_raw = raw[:65536]
    (n_ranges,) = struct.unpack_from("<I", raw, 65536)
    off = 65540
    starts = np.frombuffer(raw, dtype="<u4", count=n_ranges, offset=off).copy()
    off += n_ranges * 4
    ends = np.frombuffer(raw, dtype="<u4", count=n_ranges, offset=off).copy()
    off += n_ranges * 4
    vals = np.frombuffer(raw, dtype=np.uint8, count=n_ranges, offset=off).copy()
    return bmp_raw, starts, ends, vals
