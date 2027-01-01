"""Chronos-3 in numpy: Amazon's model of time series, with nothing to install and no torch.

It has what one use needs: the forecast of one series that has other series known ahead beside it, in one pass. It was
ported from the package chronos-forecasting 3.0.0, and its forecasts are the same but for rounding: see README.md.
Both that and the weights are under the Apache License 2.0, and chronos_LICENSE.txt has what goes with it.

The weights are not in the code. They are `model.safetensors` of https://huggingface.co/amazon/chronos-3-tiny or
https://huggingface.co/amazon/chronos-3-small, at the revisions of SIZES: numbers with a list of names, which run nothing when
they are read. How large each part is, the shapes of the weights tell. Names here follow the package's.
"""

import hashlib
import json
import math
import mmap
import struct

import numpy as np
from scipy.special import ndtri

# The files that were tested, by their SHA-256.
SIZES = {
    "cb2bcc4c3fdd82bf1a76c19f1265c2eea42eb0639f010239e5f35bd9417ed582": "tiny",  # revision 54f1ce6f9b179e4d276c025ba91ccb17c93df235
    "db823149c223b1c164acac77a93ad1878589a5ba95d89d74ca56c6f2e97dd6d4": "small",  # revision 970fce788f2d59b637d65c748afc6e6ee580a14c
}
# Of the model's config.json, the same for both sizes.
LEVELS = np.r_[0.001, 0.005, np.arange(1, 100) / 100, 0.995, 0.999]
PATCH, MOST_PATCHES, LONGEST = 16, 64, 32768
TIME_SCALE, ROPE_THETA, EPSILON = 8192, 10000.0, 1e-6
TIME_REF, SERIES_REF = 129, 16
# The parts of the past that the frame token tells the spread of.
FRACTIONS = (1.0, 0.5, 0.25, 0.125)
# The tokens before those of the past: two for text, which there is none of, and the frame token.
PREFIX = 3
LOWEST = np.finfo(np.float32).min


class WeightsError(Exception):
    """The file is not one that was tested."""


def read_weights(path, sizes=SIZES):
    """Which of `sizes` a .safetensors file is by its checksum, and its tensors by name. They stay in the file, in half precision, until they are used."""
    with open(path, "rb") as file:
        data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
    size_name = sizes.get(hashlib.sha256(data).hexdigest())
    if size_name is None:
        raise WeightsError(f"{path} does not match the checksum of any file that was tested")
    (size,) = struct.unpack("<Q", data[:8])
    found = {}
    for name, about in json.loads(data[8 : 8 + size]).items():
        # The heads for sums and for text are not used.
        if name == "__metadata__" or name.startswith(("aggregation_head.", "text.projector.", "text.tags.")):
            continue
        first, _ = about["data_offsets"]
        kind = {"F16": "<f2", "F32": "<f4"}[about["dtype"]]
        shape = about["shape"]
        found[name] = np.frombuffer(data, kind, math.prod(shape), 8 + size + first).reshape(shape)
    return size_name, found


def silu(x):
    return x / (1 + np.exp(-x))


def turn(x, cos, sin):
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    c, s = cos[..., :half], sin[..., :half]
    return np.concatenate((a * c - b * s, b * c + a * s), -1)


def times(x, weight):
    """`x @ weight.T`. As one product and not one for each matrix of a stack, which reads the weight anew for each and takes far longer."""
    return (x.reshape(-1, x.shape[-1]) @ weight.T).reshape(*x.shape[:-1], -1)


def softmax(x):
    x -= x.max(-1, keepdims=True)
    np.exp(x, out=x)
    x /= x.sum(-1, keepdims=True)
    return x


class Chronos:
    """`size` and `weights` as `read_weights` gives them."""

    def __init__(self, size, weights):
        self.size, self.weights = size, weights
        self.w = self.outside = self.widened(lambda name: not name.startswith("encoder.block."))
        attention = "encoder.block.0.layer.0.self_attention."
        self.heads, self.width = len(weights[attention + "logn_gain"]), len(weights[attention + "q_norm.weight"])
        self.layers = sum(name.endswith(".layer.0.layer_norm.weight") for name in weights)
        self.speeds = (1 / ROPE_THETA ** (np.arange(0, self.width, 2, dtype=np.float32) / self.width)).astype(np.float32)
        self.middle = int(np.flatnonzero(LEVELS == 0.5)[0])
        self.gaps = np.insert(np.diff(ndtri(LEVELS)) / math.log(2), self.middle, 0).astype(np.float32)[:, None]

    def widened(self, wanted):
        return {name: weight.astype(np.float32) for name, weight in self.weights.items() if wanted(name)}

    # The parts of a layer. x: rows (the series), places in time, features.
    def norm(self, x, name):
        scale = 1 / np.sqrt((x * x).mean(-1, keepdims=True) + EPSILON)
        return x * scale * self.w[name + ".weight"]

    def block(self, x, name):
        """The makers' ResidualBlock, a row at a time to save memory."""
        if x.ndim > 2:
            return np.stack([self.block(row, name) for row in x])
        w = self.w
        hidden = silu(x @ w[name + ".hidden_layer.weight"].T + w[name + ".hidden_layer.bias"])
        out = hidden @ w[name + ".output_layer.weight"].T + w[name + ".output_layer.bias"]
        return out + x @ w[name + ".residual_layer.weight"].T + w[name + ".residual_layer.bias"]

    def split(self, x, name):
        y = times(x, self.w[name + ".weight"])
        return y.reshape(*y.shape[:-1], self.heads, self.width)

    def queries_keys(self, x, asked, logn, name):
        """Normed queries (at x[..., -asked:, :], or all) and keys, and the values, each (.., heads, d_kv)."""
        last = x if asked is None else x[..., -asked:, :]
        gain = (logn if asked is None else logn[..., -asked:])[..., None, None]
        q = self.norm(self.split(last, name + ".q"), name + ".q_norm")
        q = q * (gain * self.w[name + ".logn_gain"][:, None])
        return q, self.norm(self.split(x, name + ".k"), name + ".k_norm"), self.split(x, name + ".v")

    def attention(self, q, k, v, hidden, name):
        """hidden: the keys not to read, broadcast to (.., heads, queries, keys)."""
        q, k, v = q.swapaxes(-2, -3), k.swapaxes(-2, -3), v.swapaxes(-2, -3)
        scores = q @ k.swapaxes(-1, -2)
        np.putmask(scores, np.broadcast_to(hidden, scores.shape), LOWEST)
        y = (softmax(scores) @ v).swapaxes(-2, -3)
        return times(y.reshape(*y.shape[:-2], -1), self.w[name + ".o.weight"])

    def over_time(self, x, seen, places, logn, asked, name):
        n = name + ".self_attention"
        speeds = self.speeds.copy()
        speeds[1::2] = 0  # the odd pairs are for the angle of the series
        angle = places[:, None].astype(np.float32) * speeds
        cos, sin = (np.tile(f(angle), 2)[:, None] for f in (np.cos, np.sin))
        out = np.empty((len(x), asked or x.shape[1], x.shape[2]), np.float32)
        for i, row in enumerate(x):  # a row at a time: the scores of all at once take 0.5 GB
            row = self.norm(row, name + ".layer_norm")
            q, k, v = self.queries_keys(row, asked, np.full(len(row), logn[i], np.float32), n)
            q = turn(q, cos[-len(q) :], sin[-len(q) :])
            out[i] = self.attention(q, turn(k, cos, sin), v, ~seen[i], n)
        return (x if asked is None else x[:, -asked:]) + out

    def angles(self, x, seen, name):
        """The angle of each series, by its states at the patches of the past: cos and sin, (rows, heads, d_kv)."""
        n = x.shape[1]
        u = times(x, self.w[name + ".series_rope.signal"]) / np.sqrt((x * x).mean(-1, keepdims=True) + EPSILON)
        u = (u * seen[..., None]).swapaxes(1, 2)
        count = np.maximum(seen.sum(1), 1)[:, None, None].astype(np.float32)
        clock = (np.arange(n, dtype=np.float32) - n)[:, None] * self.speeds
        re, im = 1 + u @ np.cos(clock) / count, -(u @ np.sin(clock)) / count
        size = np.sqrt(np.maximum(re * re + im * im, np.finfo(np.float32).tiny))
        cos, sin = re / size, im / size
        cos[..., 0::2], sin[..., 0::2] = 1, 0
        return np.tile(cos, 2), np.tile(sin, 2)

    def over_series(self, x, seen, logn, turned_from, angles, name):
        n = name + ".self_attention"
        x = x.swapaxes(0, 1)
        gain = np.repeat(logn[:, None], x.shape[1], 1)
        q, k, v = self.queries_keys(self.norm(x, name + ".layer_norm"), None, gain, n)
        for y in (q, k):
            y[turned_from:] = turn(y[turned_from:], *angles)
        out = self.attention(q, k, v, ~seen.T[:, None, None], n)
        return (x + out).swapaxes(0, 1)

    def frame(self, context, loc, scale):
        """One token a row that tells its level, its scale and the spread of its last parts."""
        low = np.maximum(scale, 1e-3)
        found = [np.arcsinh(loc / low), np.sign(loc) * np.log1p(abs(loc)), np.log(low), scale < 1e-3]
        spread = []
        for f in FRACTIONS:
            row = []
            for x in context:
                seen = np.flatnonzero(np.isfinite(x))
                k = math.floor((len(x) - seen[0]) * f) if len(seen) else 0
                x = x[len(x) - k :]
                x = x[np.isfinite(x)]
                std, iqr = (x.std(), np.subtract(*np.quantile(x, [0.75, 0.25]))) if len(x) > 1 else (0, 0)
                row.append((std, iqr))
            std, iqr = np.array(row, np.float32).T
            spread += [std, iqr] if f < 1 else [iqr]
        spread = [np.log(np.maximum(s / low, 1e-3)) for s in spread]
        return self.block(np.stack(found + spread, -1).astype(np.float32)[:, None], "frame.mlp")

    def patches(self, x, first):
        """x (rows, steps), normed, NaN where missing: the tokens, and which hold a value."""
        seen = ~np.isnan(x)
        time = np.broadcast_to(np.arange(first, first + x.shape[1], dtype=np.float32) / TIME_SCALE, x.shape)
        parts = [p.reshape(len(x), -1, PATCH) for p in (time, np.where(seen, x, 0), seen)]
        return self.block(np.concatenate(parts, -1).astype(np.float32), "input_patch_embedding"), parts[2].any(-1)

    def quantiles(self, past, future):
        """The forecast of past[0], (LEVELS, steps), for as many steps as `future` has.

        `past` has a row for the series and one for each input, NaN where one is missing, and `future` the same rows for the
        steps ahead, all NaN for the series itself. The package treats a past of up to 1024 steps in another way, so this wants more.
        """
        if past.shape[1] <= 1024:
            raise ValueError(f"the past has {past.shape[1]} steps, and it needs more than 1024")
        steps, rows = future.shape[1], len(past)
        ahead = math.ceil(steps / PATCH)
        if ahead > MOST_PATCHES:
            raise ValueError(f"at most {MOST_PATCHES * PATCH} steps ahead, not {steps}")
        past = np.asarray(past, np.float32)[:, -LONGEST :]
        with np.errstate(invalid="ignore"):
            seen = ~np.isnan(past)
            count = np.maximum(seen.sum(1), 1)
            loc = np.where(seen, past, 0).sum(1, dtype=np.float64) / count
            scale = np.sqrt((np.where(seen, past - loc[:, None], 0) ** 2).sum(1) / count)
        for i in range(rows):
            values = past[i, seen[i]]
            if not len(values):
                scale[i] = 1
            elif values.min() == values.max():
                loc[i], scale[i] = values[0], 1e-5
        loc, scale = loc.astype(np.float32), scale.astype(np.float32)

        def normed(x):
            return np.arcsinh((x - loc[:, None]) / scale[:, None]).astype(np.float32)

        def padded(x, left, right):
            return np.pad(x, ((0, 0), (left, right)), constant_values=np.nan)

        old = padded(normed(past), -past.shape[1] % PATCH, 0)
        new = padded(normed(np.asarray(future, np.float32)), 0, ahead * PATCH - steps)
        tokens, observed = self.patches(old, -old.shape[1])
        coming, _ = self.patches(new, 0)
        no_text = np.broadcast_to(self.w["text.sentinel.weight"], (rows, 2, tokens.shape[-1]))
        end = np.broadcast_to(self.w["shared.weight"][1], (rows, 1, tokens.shape[-1]))
        x = np.concatenate((no_text, self.frame(past, loc, scale), tokens, end, coming), 1)
        before = tokens.shape[1]
        seen = np.concatenate((np.ones((rows, PREFIX), bool), observed, np.ones((rows, 1 + ahead), bool)), 1)
        starts = [row.argmax() for row in observed if row.any()]
        anchor = (min(starts) if starts else before - 1) - 1
        places = np.r_[np.full(PREFIX, anchor), np.arange(x.shape[1] - PREFIX)]

        def logn(n, ref):
            return (1 + np.log(np.maximum(n, 1) / ref) / math.log(ref)).astype(np.float32)

        time_logn = logn(seen[:, : x.shape[1] - ahead].sum(1), TIME_REF)
        series_logn = logn(seen.sum(0), SERIES_REF)
        for i in range(self.layers):
            n, last = f"encoder.block.{i}.layer.", i == self.layers - 1
            # One layer at a time, as all of small's would take 0.6 GB.
            self.w = self.widened(lambda name: name.startswith(n))
            asked = ahead if last else None
            y = self.over_time(x, seen, places, time_logn, asked, n + "0")
            angles = self.angles((x if last else y)[:, PREFIX : PREFIX + before], observed, n + "1")
            if last:
                y = self.over_series(y, seen[:, -ahead:], series_logn[-ahead:], 0, angles, n + "1")
            else:
                y = self.over_series(y, seen, series_logn, PREFIX, angles, n + "1")
            for row in y:
                hidden = silu(self.norm(row, n + "2.layer_norm") @ self.w[n + "2.mlp.wi.weight"].T)
                row += hidden @ self.w[n + "2.mlp.wo.weight"].T
            x = y
        self.w = self.outside
        out = self.block(self.norm(x[:1], "encoder.final_layer_norm"), "output_patch_embedding")[0]
        out = out.reshape(ahead, len(LEVELS), PATCH).swapaxes(0, 1).reshape(len(LEVELS), -1)
        m = self.middle
        more = np.logaddexp(0, out) * self.gaps
        out = np.concatenate((out[m] - more[:m][::-1].cumsum(0)[::-1], out[m : m + 1], out[m] + more[m + 1 :].cumsum(0)))
        out = np.maximum.accumulate(np.sinh(out) * scale[0] + loc[0], 0)[:, :steps]
        # As the makers do: never below zero for a series that never was.
        return np.maximum(out, 0) if np.nanmin(past[0]) >= 0 else out
