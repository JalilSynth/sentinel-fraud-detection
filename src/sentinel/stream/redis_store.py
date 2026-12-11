"""Online graph features in Redis, same semantics as :class:`GraphFeatureStore`.

Per account Redis holds what the batch features need, so a scorer process can restart, scale
out or run next to the API without losing history:

==========================  ===============================================================
``{p}:out:{acct}``          sorted set of sent transfers, member ``edge_id:amount``, score ts
``{p}:in:{acct}``           same for received transfers
``{p}:acct:{acct}``         hash: ``out_n``, ``in_n``, ``out_total``, ``out_last_t``
``{p}:outp:{acct}``         set of distinct receivers; ``{p}:inp:{acct}`` distinct senders
``{p}:pairs``               hash ``src>dst`` -> number of transfers
==========================  ===============================================================

Sorted sets are trimmed to the largest window (7 days). Reading all features for one
transfer is a single pipelined round trip.
"""

from __future__ import annotations

import numpy as np

from sentinel.graph.features import GRAPH_FEATURES, MAX_WINDOW, WINDOWS


class RedisGraphFeatureStore:
    def __init__(self, client, prefix: str = "sentinel", ttl_seconds: int | None = None):
        self.r = client
        self.p = prefix
        self.ttl = ttl_seconds
        self._seq = 0

    @classmethod
    def from_url(cls, url: str = "redis://localhost:6379/0", **kwargs) -> RedisGraphFeatureStore:
        import redis

        return cls(redis.Redis.from_url(url, decode_responses=True), **kwargs)

    def _k(self, *parts: str) -> str:
        return ":".join((self.p, *parts))

    @staticmethod
    def _windows(members: list[tuple[str, float]], t: int) -> dict[str, tuple[int, float]]:
        res = {}
        for name, w in WINDOWS.items():
            vals = [float(m.rsplit(":", 1)[1]) for m, score in members if score >= t - w]
            res[name] = (len(vals), float(sum(vals)))
        return res

    def features(self, tx: dict) -> dict[str, float]:
        t, amt = int(tx["ts"]), float(tx["amount_usd"])
        s, d = str(tx["src"]), str(tx["dst"])
        lo = t - MAX_WINDOW
        pipe = self.r.pipeline(transaction=False)
        for kind, acct in (("out", s), ("in", s), ("in", d), ("out", d)):
            pipe.zrangebyscore(self._k(kind, acct), lo, "+inf", withscores=True)
        pipe.hgetall(self._k("acct", s))
        pipe.hgetall(self._k("acct", d))
        pipe.scard(self._k("outp", s))
        pipe.scard(self._k("inp", d))
        pipe.hmget(self._k("pairs"), f"{s}>{d}", f"{d}>{s}")
        s_out, s_in, d_in, d_out, s_acc, d_acc, s_dist, d_dist, pairs = pipe.execute()

        f: dict[str, float] = {}
        s_out_n, s_in_n = int(s_acc.get("out_n", 0)), int(s_acc.get("in_n", 0))
        d_in_n, d_out_n = int(d_acc.get("in_n", 0)), int(d_acc.get("out_n", 0))
        for prefix, members, n_prev, with_amount in (
            ("src_out", s_out, s_out_n, True),
            ("src_in", s_in, s_in_n, True),
            ("dst_in", d_in, d_in_n, True),
            ("dst_out", d_out, d_out_n, False),
        ):
            for w, (cnt, total) in self._windows(members, t).items():
                f[f"{prefix}_cnt_{w}"] = float(cnt)
                if with_amount:
                    f[f"{prefix}_amt_{w}"] = total
            f[f"{prefix}_n_prev"] = float(n_prev)
        if s_out_n:
            f["src_out_secs_since_prev"] = float(t - int(s_acc["out_last_t"]))
            f["src_out_amt_to_mean"] = amt / (float(s_acc["out_total"]) / s_out_n)
        else:
            f["src_out_secs_since_prev"] = np.nan
            f["src_out_amt_to_mean"] = np.nan
        f["src_out_distinct"] = float(s_dist)
        f["dst_in_distinct"] = float(d_dist)
        f["pair_n_prev"] = float(pairs[0] or 0)
        f["reverse_n_prev"] = float(pairs[1] or 0)
        f["src_passthrough_24h"] = f["src_in_amt_24h"] / (f["src_out_amt_24h"] + amt)
        return {k: f[k] for k in GRAPH_FEATURES}

    def update(self, tx: dict) -> None:
        t, amt = int(tx["ts"]), float(tx["amount_usd"])
        s, d = str(tx["src"]), str(tx["dst"])
        eid = tx.get("edge_id")
        if eid is None:
            self._seq += 1
            eid = f"x{self._seq}"
        member = f"{eid}:{amt!r}"
        pipe = self.r.pipeline(transaction=True)
        pipe.zadd(self._k("out", s), {member: t})
        pipe.zadd(self._k("in", d), {member: t})
        pipe.zremrangebyscore(self._k("out", s), "-inf", f"({t - MAX_WINDOW}")
        pipe.zremrangebyscore(self._k("in", d), "-inf", f"({t - MAX_WINDOW}")
        pipe.hincrby(self._k("acct", s), "out_n", 1)
        pipe.hincrbyfloat(self._k("acct", s), "out_total", amt)
        pipe.hset(self._k("acct", s), "out_last_t", t)
        pipe.hincrby(self._k("acct", d), "in_n", 1)
        pipe.sadd(self._k("outp", s), d)
        pipe.sadd(self._k("inp", d), s)
        pipe.hincrby(self._k("pairs"), f"{s}>{d}", 1)
        if self.ttl:
            for key in (
                self._k("out", s),
                self._k("in", d),
                self._k("acct", s),
                self._k("acct", d),
                self._k("outp", s),
                self._k("inp", d),
            ):
                pipe.expire(key, self.ttl)
        pipe.execute()

    def score_and_update(self, tx: dict) -> dict[str, float]:
        f = self.features(tx)
        self.update(tx)
        return f

    def clear(self) -> int:
        """Delete every key under the prefix (handy between demo runs)."""
        n = 0
        for key in self.r.scan_iter(match=f"{self.p}:*", count=1_000):
            n += self.r.delete(key)
        return n
