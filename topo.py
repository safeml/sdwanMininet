# Copyright (c) 2026 the partners of the ANR SAFE project
# SPDX-License-Identifier: CECILL-B
"""Mininet realisation of the topology of sdwan.cc (NS-3 code of the paper).

                      MPLS 6 Mbps
              r0 ---------- r3 ---------- r1
    h1 ------/ |                          | \------ h2     main traffic h1 -> h2
              | Internet 15 Mbps           |
              r2 ---------- r4 ----------/
              |   (shared)  |
    hb1 ------/             \------ hb2                  background TCP flows hb1 -> hb2

r0..r4 are S0..S4 of the NS-3 script.  Every link has 2 ms one-way delay.  Main Internet path:
h1-r0-r2-r4-r1-h2 (5 hops, 10 ms), MPLS path h1-r0-r3-r1-h2 (4 hops, 8 ms).  The background
flows only cross the r2-r4 link, where they meet the main flows (access links hb1-r2 and
r4-hb2 are 15 Mbps as in the script).  The path of a main flow is chosen with the destination
IP of h2 (10.0.1.2 = MPLS, 10.0.2.2 = Internet); r0 routes on it and r1 sends the replies back
over the same path (source routing).  Shaped interfaces use HTB (rate) + pfifo (100 packets);
the NS-3 access links (100 Mbps) are left unshaped.  The routers are Linux namespaces with
static routes (the NS-3 OpenFlow switches close a loop, which an L2 bridge cannot handle).
Needs root and Mininet.
"""
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from collections import deque

TRAFFIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "traffic.py")
PORT = 5001


class Ctl:
    """JSON-lines client for the UNIX control socket of a traffic process."""

    def __init__(self, path, timeout=20.0):
        t0 = time.time()
        while True:                      # socket file appears once the process listens
            try:
                self.s = socket.socket(socket.AF_UNIX)
                self.s.connect(path)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                self.s.close()
                if time.time() - t0 > timeout:
                    raise RuntimeError(f"control socket {path} did not appear")
                time.sleep(0.1)
        self.f = self.s.makefile("rw")

    def call(self, **req):
        self.f.write(json.dumps(req) + "\n")
        self.f.flush()
        resp = json.loads(self.f.readline())
        if "error" in resp:
            raise RuntimeError(resp["error"])
        return resp


class PingMon(threading.Thread):
    """Continuous ping (5/s) whose RTT samples give the per-path delay seen by the queue."""

    def __init__(self, host, dst):
        super().__init__(daemon=True)
        self.p = host.popen(["ping", "-n", "-i", "0.2", dst], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
        self.samples, self.last = deque(maxlen=200), None
        self.start()

    def run(self):
        for line in self.p.stdout:
            m = re.search(r"time=([\d.]+) ms", line)
            if m:
                self.last = float(m.group(1)) / 1e3
                self.samples.append((time.time(), self.last))

    def mean_rtt(self, t0, t1):
        v = [d for t, d in list(self.samples) if t0 <= t < t1]
        return sum(v) / len(v) if v else self.last

    def stop(self):
        self.p.terminate()


_QSTAT = re.compile(r"qdisc pfifo [^\n]*\n\s*Sent (\d+) bytes (\d+) pkt \(dropped (\d+)")


class LBNetwork:
    def __init__(self, cfg, uid=0, workdir="/tmp/mnlb"):
        # uid makes node/interface names and socket paths unique so several networks can coexist
        self.cfg, self.uid, self.pre = cfg, uid, f"e{uid}"
        self.dir = os.path.join(workdir, self.pre)
        self.net = None
        self.procs, self.pings = [], []
        os.makedirs(self.dir, exist_ok=True)

    # ------------------------------------------------------------ setup
    def start(self):
        from mininet.link import Link
        from mininet.net import Mininet
        from mininet.node import Node

        class Router(Node):
            def config(self, **params):
                r = super().config(**params)
                self.cmd("sysctl -w net.ipv4.ip_forward=1 >/dev/null")
                return r

        c = self.cfg
        net = self.net = Mininet(controller=None, link=Link, build=False, autoSetMacs=True)
        p = self.pre
        h1, h2, hb1, hb2 = (net.addHost(p + n, ip=None) for n in ("h1", "h2", "hb1", "hb2"))
        r0, r1, r2, r3, r4 = (net.addHost(p + f"r{i}", cls=Router, ip=None) for i in range(5))
        # (upstream node, downstream node, subnet, rate Mbps or None=unshaped); address .1 = upstream
        spec = [
            (h1, r0, "10.10.1", None), (r1, h2, "10.10.2", None),     # access links (100 Mbps in NS-3)
            (r0, r2, "10.10.3", c.cap_inet), (r0, r3, "10.10.4", c.cap_mpls),
            (r2, r4, "10.10.5", c.cap_inet), (r4, r1, "10.10.6", c.cap_inet),
            (r3, r1, "10.10.7", c.cap_mpls),
            (hb1, r2, "10.10.8", c.cap_inet), (r4, hb2, "10.10.9", c.cap_inet),   # background hosts
        ]
        L = {}
        for i, (a, b, net_, rate) in enumerate(spec):
            L[i] = net.addLink(a, b)
        net.build()
        net.start()
        for i, (a, b, net_, rate) in enumerate(spec):
            L[i].intf1.setIP(f"{net_}.1/24")
            L[i].intf2.setIP(f"{net_}.2/24")
            for intf in (L[i].intf1, L[i].intf2):
                self._shape(intf, rate, c.queue_pkts, c.link_delay_ms)
        for node in net.hosts:
            for intf in node.intfList():
                node.cmd(f"ethtool -K {intf.name} tso off gso off gro off lro off 2>/dev/null")
            node.cmd("sysctl -w net.ipv4.tcp_no_metrics_save=1 net.ipv4.conf.all.rp_filter=0 "
                     "net.ipv4.conf.default.rp_filter=0 >/dev/null")
        for r in (r0, r1, r2, r3, r4):
            for intf in r.intfList():
                r.cmd(f"sysctl -w net.ipv4.conf.{intf.name}.rp_filter=0 >/dev/null")
        # addresses of h2 (one per path) and routes
        h2.cmd(f"ip addr add 10.0.1.2/32 dev {L[1].intf2.name}")
        h2.cmd(f"ip addr add 10.0.2.2/32 dev {L[1].intf2.name}")
        h1.cmd("ip route add default via 10.10.1.2")
        h2.cmd("ip route add default via 10.10.2.1")
        hb1.cmd("ip route add default via 10.10.8.2")
        hb2.cmd("ip route add default via 10.10.9.1")
        r0.cmd("ip route add 10.0.1.2/32 via 10.10.4.2; ip route add 10.0.2.2/32 via 10.10.3.2")
        r3.cmd("ip route add 10.0.1.2/32 via 10.10.7.2; ip route add 10.10.1.0/24 via 10.10.4.1")
        r2.cmd("ip route add 10.0.2.2/32 via 10.10.5.2; ip route add 10.10.9.0/24 via 10.10.5.2; "
               "ip route add 10.10.1.0/24 via 10.10.3.1")
        r4.cmd("ip route add 10.0.2.2/32 via 10.10.6.2; ip route add 10.10.1.0/24 via 10.10.5.1; "
               "ip route add 10.10.8.0/24 via 10.10.5.1")
        # r1: replies from h2 leave over the path of the address they were sent from
        r1.cmd("ip route add 10.0.1.2/32 via 10.10.2.2; ip route add 10.0.2.2/32 via 10.10.2.2")
        r1.cmd("ip rule add from 10.0.1.2 lookup 101; ip route add 10.10.1.0/24 via 10.10.7.1 table 101")
        r1.cmd("ip rule add from 10.0.2.2 lookup 102; ip route add 10.10.1.0/24 via 10.10.6.1 table 102")
        # shaped forward egress interfaces whose drops count as path loss
        self.q_mpls = [L[3].intf1, L[6].intf1]          # r0->r3, r3->r1
        self.q_inet = [L[2].intf1, L[4].intf1, L[5].intf1]   # r0->r2, r2->r4 (shared), r4->r1
        self.h1, self.h2, self.hb1, self.hb2 = h1, h2, hb1, hb2

        # traffic processes
        py = sys.executable
        sock = lambda n: os.path.join(self.dir, n + ".sock")
        for n in ("sink_main", "sink_bg", "send_main", "send_bg"):
            if os.path.exists(sock(n)):
                os.unlink(sock(n))

        def launch(host, name, *args):
            log = open(os.path.join(self.dir, name + ".log"), "w")
            self.procs.append(host.popen([py, TRAFFIC, *args, "--sock", sock(name), "--port", str(PORT)],
                                         stdout=log, stderr=log))
        common = ["--brate-kbps", str(c.brate_kbps), "--dur-mean", str(c.flow_dur_mean)]
        launch(h2, "sink_main", "sink")
        launch(hb2, "sink_bg", "sink")
        launch(h1, "send_main", "sender", "--dsts", "10.0.1.2,10.0.2.2",
               "--caps", f"{c.cap_mpls},{c.cap_inet}", "--seed", "1", *common)
        launch(hb1, "send_bg", "sender", "--dsts", "10.10.9.2", "--seed", "2", *common)
        self.sink, self.sink_bg = Ctl(sock("sink_main")), Ctl(sock("sink_bg"))
        self.snd, self.snd_bg = Ctl(sock("send_main")), Ctl(sock("send_bg"))
        self.pings = [PingMon(h1, "10.0.1.2"), PingMon(h1, "10.0.2.2")]
        self.base_rtt = [2 * 4 * c.link_delay_ms / 1e3, 2 * 5 * c.link_delay_ms / 1e3]
        time.sleep(1.0)

    @staticmethod
    def _shape(intf, rate_mbps, qpkts, delay_ms):
        """netem (propagation delay) as root, then HTB rate + pfifo when the link is shaped."""
        n, node = intf.name, intf.node
        cmds = [f"tc qdisc del dev {n} root 2>/dev/null; true",
                f"tc qdisc add dev {n} root handle 1: netem delay {delay_ms:g}ms limit 1000"]
        if rate_mbps:
            cmds += [f"tc qdisc add dev {n} parent 1: handle 2: htb default 1",
                     f"tc class add dev {n} parent 2: classid 2:1 htb rate {rate_mbps}mbit "
                     f"ceil {rate_mbps}mbit burst 15k cburst 15k",
                     f"tc qdisc add dev {n} parent 2:1 handle 10: pfifo limit {qpkts}"]
        for cmd in cmds:
            node.cmd(cmd)

    def stop(self):
        for p in self.pings:
            p.stop()
        for p in self.procs:
            p.terminate()
        if self.net:
            self.net.stop()
            self.net = None

    # ------------------------------------------------------- episode control
    def reset_episode(self, m0, amp, period, phase, bg_m0, seeds=None):
        """m0/amp: mean and amplitude (s) of the main-flow inter-arrival time; bg_m0: mean
        inter-arrival time of the (stationary) background flows; seeds: (main, background) seeds of the
        generators' flow-level randomness for this episode (None: keep their running streams)."""
        extra = [{}, {}] if seeds is None else [{"seed": int(s)} for s in seeds]
        for ctl in (self.snd, self.snd_bg):
            ctl.call(cmd="reset")
        for ctl in (self.sink, self.sink_bg):
            ctl.call(cmd="reset")
        self.snd.call(cmd="target", a=0.0)
        time.sleep(self.cfg.drain)                      # let queues empty
        self.snd_bg.call(cmd="start", m0=bg_m0, amp=0.0, period=1.0, phase=0.0, **extra[1])
        self.snd.call(cmd="start", m0=m0, amp=amp, period=period, phase=phase, **extra[0])
        self._prime()

    def _qstat(self, intfs):
        """(sent bytes, sent pkts, drops) per egress interface of a path."""
        res = []
        for intf in intfs:
            out = intf.node.cmd(f"tc -s qdisc show dev {intf.name}")
            m = _QSTAT.search(out)
            res.append(tuple(int(x) for x in m.groups()) if m else (0, 0, 0))
        return res

    def _prime(self):
        self.snd.call(cmd="collect")
        self.sink.call(cmd="collect")
        self.q_prev = [self._qstat(self.q_mpls), self._qstat(self.q_inet)]
        self.t_last = time.time()

    # -------------------------------------------------------------- stepping
    def step(self, a):
        """Apply target ratio `a`, run one step, return the measurements of that step."""
        c = self.cfg
        self.snd.call(cmd="target", a=float(a))
        delay = self.t_last + c.step_time - time.time()
        if delay > 0:
            time.sleep(delay)
        return self._measure()

    def _measure(self):
        c = self.cfg
        t0, t1 = self.t_last, time.time()
        dt = t1 - t0
        self.t_last = t1
        sd, sk = self.snd.call(cmd="collect"), self.sink.call(cmd="collect")["bytes"]
        q = [self._qstat(self.q_mpls), self._qstat(self.q_inet)]
        dq = [[tuple(n - o for n, o in zip(qn, qo)) for qn, qo in zip(path_n, path_o)]
              for path_n, path_o in zip(q, self.q_prev)]
        self.q_prev = q
        caps = (c.cap_mpls, c.cap_inet)

        # main-flow throughput per path (bytes seen by the sink, IP headers included) -- the
        # background traffic is deliberately not part of the observation, as in the paper
        path_of = {str(f["id"]): f["path"] for f in sd["flows"]}
        rx = [0.0, 0.0]
        for fid, n in sk.items():
            if fid in path_of:
                rx[path_of[fid]] += n * c.hdr_factor
        util = [r * 8 / dt / 1e6 / cap for r, cap in zip(rx, caps)]
        # link: drop ratio dropped/sent of the path queues (main + background packets on the shared r2-r4
        # queue), weighted by the main flows' share on each path
        loss_link = []
        for path in dq:                      # drop probability over the queues of the path
            ok = 1.0
            for d in path:
                ok *= 1.0 - (d[2] / d[1] if d[1] > 0 else 0.0)
            loss_link.append(1.0 - ok)
        loss_all_link = sum(r * l for r, l in zip(rx, loss_link)) / sum(rx) if sum(rx) > 0 else 0.0
        # flows: lost/received data segments of the main flows only, as FlowMonitor in mygym.cc
        # (retransmitted ~ lost); like mygym.cc, only flows that got something through in this step count
        segs, rtx = [0, 0], [0, 0]
        for f in sd["flows"]:
            if f.get("segs", 0) - f.get("retrans", 0) > 0:
                segs[f["path"]] += f["segs"]
                rtx[f["path"]] += f["retrans"]
        loss_flow = [r / (s - r) if s > r else 0.0 for s, r in zip(segs, rtx)]
        loss_all_flow = sum(rtx) / (sum(segs) - sum(rtx)) if sum(segs) > sum(rtx) else 0.0
        loss, loss_all = (loss_flow, loss_all_flow) if c.loss_source == "flows" else (loss_link, loss_all_link)
        # one-way delay: forward path carries the queue, the reverse (ACK/echo-reply) path is idle
        delay = [max((p.mean_rtt(t0, t1) or b) - b / 2, b / 2) for p, b in zip(self.pings, self.base_rtt)]

        demand = [n * self.cfg.brate_kbps / 1e3 * c.hdr_factor for n in sd["counts"]]   # Mbps of alive flows
        sat = []
        for f in sd["flows"]:
            if f["active"] >= 0.25 * dt:
                sat.append(min(1.0, sk.get(str(f["id"]), 0) / f["desired"]))
        return {
            "dt": dt, "demand": demand, "arrivals": sd["arrivals"], "departures": sd["departures"],
            "counts": sd["counts"], "delay": delay, "loss": loss, "util": util,
            "loss_all": loss_all, "loss_flow": loss_flow, "loss_link": loss_link,
            "loss_all_flow": loss_all_flow, "loss_all_link": loss_all_link,
            "satisfaction": sum(sat) / len(sat) if sat else 1.0,
        }
