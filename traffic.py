#!/usr/bin/env python3
# Copyright (c) 2026 the partners of the ANR SAFE project
# SPDX-License-Identifier: CECILL-B
"""Traffic tools that run *inside* Mininet hosts (one asyncio process each).

  sender : generates many elastic TCP ON/OFF flows (fixed bit-rate while alive,
           exponential lifetime, Poisson arrivals following a sine demand profile).
           With two destinations (MPLS IP, Internet IP) it places every new flow so
           that the capacity-normalised flow ratio  a = 2*x_m/(x_m+x_i) - 1,
           x_p = n_p / C_p, is steered towards the target set by the DRL agent.
  sink   : accepts the flows and counts received bytes per flow id.

Both expose a JSON-lines control protocol on a UNIX socket.
"""
import argparse
import asyncio
import json
import math
import os
import random
import socket
import struct
import time

HDR = struct.Struct("!Q")   # flow id, first 8 bytes of each connection
CHUNK = 500                 # payload bytes per packet (NS-3 OnOff PacketSize = 500)
MSS = 512                   # 500 B payload + 12 B TCP timestamp option
# Linux struct tcp_info: tcpi_total_retrans (u32 at byte 100) and tcpi_data_segs_out (u32 at byte 156,
# data segments sent, retransmissions included; kernel >= 4.6)
TCPI = struct.Struct("=100xI52xI")


def tcp_counts(sock):
    """(data segments sent, segments retransmitted) of a TCP socket, or None if unavailable."""
    try:
        b = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, TCPI.size)
    except OSError:
        return None
    if len(b) < TCPI.size:
        return None
    rtx, segs = TCPI.unpack_from(b)
    return segs, rtx


async def serve_control(path, handler):
    async def client(reader, writer):
        while True:
            line = await reader.readline()
            if not line:
                break
            try:
                resp = handler(json.loads(line))
            except Exception as e:  # noqa: BLE001
                resp = {"error": repr(e)}
            writer.write((json.dumps(resp) + "\n").encode())
            await writer.drain()
        writer.close()

    if os.path.exists(path):
        os.unlink(path)
    return await asyncio.start_unix_server(client, path)


# ------------------------------------------------------------------ sink
class Sink:
    def __init__(self):
        self.win = {}

    async def conn(self, reader, writer):
        try:
            fid = HDR.unpack(await reader.readexactly(HDR.size))[0]
            while True:
                data = await reader.read(65536)
                if not data:
                    break
                self.win[fid] = self.win.get(fid, 0) + len(data)
        except Exception:  # noqa: BLE001
            pass
        finally:
            writer.close()

    def handle(self, req):
        if req["cmd"] == "collect":
            out, self.win = self.win, {}
            return {"bytes": out}
        if req["cmd"] == "reset":
            self.win = {}
            return {"ok": 1}
        raise ValueError(req)


async def run_sink(a):
    s = Sink()
    await asyncio.start_server(s.conn, "0.0.0.0", a.port, backlog=1024)
    await serve_control(a.sock, s.handle)
    await asyncio.Event().wait()


# ---------------------------------------------------------------- sender
class Sender:
    TICK = 0.02

    def __init__(self, a):
        self.dsts = a.dsts.split(",")
        self.caps = [float(c) for c in a.caps.split(",")] if len(self.dsts) > 1 else [1.0]
        self.port = a.port
        self.rate = a.brate_kbps * 1000 / 8.0          # bytes / s per flow
        self.dur_mean = a.dur_mean
        self.cap_bytes = a.backlog_bytes
        self.rng = random.Random(a.seed)
        self.flows, self.done = {}, []
        self.next_id = 1
        self.target = 0.0
        self.prof, self.next_arr = None, 0.0
        self.arr = self.dep = 0
        self.counts = [0] * len(self.dsts)
        self.win_start = time.monotonic()

    # -- traffic model (as in sdwan.cc): exponential inter-arrivals whose *mean* is
    #    m0 + amp*sin(2*pi*t/period + phase); exponential flow durations
    def interarrival_mean(self, t):
        p = self.prof
        return p["m0"] + p["amp"] * math.sin(2 * math.pi * t / p["period"] + p["phase"])

    # -- controller (as in controller.cc): steer the capacity-normalised ratio towards the target;
    #    place on Internet if the actual ratio is above the target, otherwise on MPLS
    def place(self):
        if len(self.dsts) == 1:
            return 0
        xm, xi = self.counts[0] / self.caps[0], self.counts[1] / self.caps[1]
        cur = 0.0 if xm + xi == 0 else 2 * xm / (xm + xi) - 1
        return 1 if cur > self.target else 0

    def spawn(self, now):
        path = self.place()
        fid = self.next_id
        self.next_id += 1
        fl = {"id": fid, "path": path, "end": now + max(0.5, self.rng.expovariate(1 / self.dur_mean)),
              "credit": 0.0, "wa": 0.0, "wd": 0.0, "w": None, "s": None, "closed": False,
              "tcp": (0, 0), "dsegs": 0, "drtx": 0}
        self.flows[fid] = fl
        self.counts[path] += 1
        asyncio.ensure_future(self.connect(fl))

    async def connect(self, fl):
        loop = asyncio.get_running_loop()
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 32768)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG, MSS)
        s.setblocking(False)
        try:
            await asyncio.wait_for(loop.sock_connect(s, (self.dsts[fl["path"]], self.port)), 10)
            _, w = await asyncio.open_connection(sock=s)
        except Exception:  # noqa: BLE001
            s.close()
            return
        if fl["closed"]:
            w.transport.abort()
            return
        w.write(HDR.pack(fl["id"]))
        fl["w"], fl["s"] = w, s

    def poll_tcp(self, fl):
        """Add the flow's TCP segment/retransmission increments since the last poll to its window counters."""
        if fl["s"] is None:
            return
        cur = tcp_counts(fl["s"])
        if cur is not None:
            fl["dsegs"] += cur[0] - fl["tcp"][0]
            fl["drtx"] += cur[1] - fl["tcp"][1]
            fl["tcp"] = cur

    @staticmethod
    def record(fl):
        return {"id": fl["id"], "path": fl["path"], "active": fl["wa"], "desired": fl["wd"],
                "segs": fl["dsegs"], "retrans": fl["drtx"]}

    def finish(self, fl, abort=False):
        fl["closed"] = True
        if self.flows.pop(fl["id"], None) is None:
            return
        self.counts[fl["path"]] -= 1
        if not abort:
            self.dep += 1
            self.poll_tcp(fl)                    # last reading, before the socket is closed
            if fl["wa"] > 0:
                self.done.append(self.record(fl))
        if fl["w"] is not None:
            fl["w"].transport.abort() if abort else fl["w"].close()

    async def ticker(self):
        last = time.monotonic()
        while True:
            await asyncio.sleep(self.TICK)
            now = time.monotonic()
            dt, last = now - last, now
            while self.prof and now >= self.next_arr:
                self.arr += 1
                self.spawn(now)
                gap = self.rng.expovariate(1.0 / max(self.interarrival_mean(self.next_arr - self.prof["t0"]), 1e-3))
                self.next_arr += gap
            for fl in list(self.flows.values()):
                fl["wa"] += dt
                fl["wd"] += self.rate * dt
                w = fl["w"]
                if now >= fl["end"] or (w is not None and w.transport.is_closing()):
                    self.finish(fl)
                    continue
                if w is None:
                    continue
                fl["credit"] += self.rate * dt
                if fl["credit"] >= CHUNK:
                    n = int(fl["credit"] // CHUNK) * CHUNK
                    fl["credit"] -= n
                    if w.transport.get_write_buffer_size() < self.cap_bytes:  # else: app drops (backlog cap)
                        w.write(b"x" * n)

    # -- control protocol
    def handle(self, req):
        c = req["cmd"]
        if c == "target":
            self.target = float(req["a"])
        elif c == "reset":
            for fl in list(self.flows.values()):
                self.finish(fl, abort=True)
            self.done, self.prof, self.arr, self.dep = [], None, 0, 0
        elif c == "start":
            now = time.monotonic()
            if "seed" in req:                   # per-episode seed of the flow-level randomness
                self.rng = random.Random(req["seed"])
            m0, amp = req["m0"], req["amp"]
            if amp >= m0:                       # same safeguard as sdwan.cc
                amp = 0.9 * m0
            self.prof = {"m0": m0, "amp": amp, "period": req["period"], "phase": req["phase"], "t0": now}
            self.next_arr = now + 0.1 + self.rng.expovariate(1.0 / self.interarrival_mean(0.1))
            self.arr = self.dep = 0
            self.win_start = now
        elif c == "collect":
            now = time.monotonic()
            flows, self.done = self.done, []
            for fl in self.flows.values():
                if fl["wa"] > 0:
                    self.poll_tcp(fl)
                    flows.append(self.record(fl))
                    fl["wa"] = fl["wd"] = 0.0
                    fl["dsegs"] = fl["drtx"] = 0
            out = {"window": now - self.win_start, "flows": flows, "arrivals": self.arr,
                   "departures": self.dep, "counts": list(self.counts)}
            self.arr = self.dep = 0
            self.win_start = now
            return out
        else:
            raise ValueError(req)
        return {"ok": 1}


async def run_sender(a):
    s = Sender(a)
    await serve_control(a.sock, s.handle)
    asyncio.ensure_future(s.ticker())
    await asyncio.Event().wait()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["sender", "sink"])
    ap.add_argument("--sock", required=True)
    ap.add_argument("--port", type=int, default=5001)
    ap.add_argument("--dsts", default="")
    ap.add_argument("--caps", default="6,15", help="Mbps of the two paths (placement normalisation)")
    ap.add_argument("--brate-kbps", type=float, default=150.0)
    ap.add_argument("--dur-mean", type=float, default=15.0)
    ap.add_argument("--backlog-bytes", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    asyncio.run(run_sender(args) if args.role == "sender" else run_sink(args))
