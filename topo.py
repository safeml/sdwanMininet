"""Mininet realisation of the paper's load-balancing topology (Fig. 1).

        MPLS  (6 Mbps)   sm1 ======== sm2
    h1 <                                    > h2      (main traffic h1 -> h2, two IPs on each host)
        Internet (15 Mbps) si1 ======== si2
                          hb1 -'          '- hb2      (background TCP flows on the Internet path)

A path is chosen by picking the destination IP of h2 (10.0.1.2 = MPLS, 10.0.2.2 = Internet).
Bottleneck interfaces (sm1<->sm2, si1<->si2) use HTB (rate) + pfifo (100 packets); propagation
delay sits on the host access links.  Needs root, Mininet and (for --switch ovsbr) Open vSwitch.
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
        from mininet.link import Link, TCLink
        from mininet.net import Mininet
        from mininet.node import OVSBridge
        from mininet.nodelib import LinuxBridge

        c = self.cfg
        sw = OVSBridge if c.switch == "ovsbr" else LinuxBridge
        net = self.net = Mininet(controller=None, switch=sw, link=TCLink, build=False, autoSetMacs=True)
        p = self.pre
        h1, h2, hb1, hb2 = (net.addHost(p + n, ip=None) for n in ("h1", "h2", "hb1", "hb2"))
        sm1, sm2, si1, si2 = (net.addSwitch(p + n) for n in ("sm1", "sm2", "si1", "si2"))
        dly = lambda ms: {"delay": f"{ms / 2:g}ms"} if ms > 0 else {}
        links = [
            (net.addLink(h1, sm1, **dly(c.delay_mpls_ms)), "10.0.1.1/24"),
            (net.addLink(h2, sm2, **dly(c.delay_mpls_ms)), "10.0.1.2/24"),
            (net.addLink(h1, si1, **dly(c.delay_inet_ms)), "10.0.2.1/24"),
            (net.addLink(h2, si2, **dly(c.delay_inet_ms)), "10.0.2.2/24"),
            (net.addLink(hb1, si1, **dly(c.delay_inet_ms)), "10.0.2.3/24"),
            (net.addLink(hb2, si2, **dly(c.delay_inet_ms)), "10.0.2.4/24"),
        ]
        self.bn_m = net.addLink(sm1, sm2, cls=Link)
        self.bn_i = net.addLink(si1, si2, cls=Link)
        net.build()
        net.start()
        for link, ip in links:
            link.intf1.setIP(ip)
        for link, cap in ((self.bn_m, c.cap_mpls), (self.bn_i, c.cap_inet)):
            for intf in (link.intf1, link.intf2):
                self._shape(intf, cap, c.queue_pkts)
        for node in net.hosts + net.switches:
            for intf in node.intfList():
                node.cmd(f"ethtool -K {intf.name} tso off gso off gro off lro off 2>/dev/null")
            node.cmd("sysctl -w net.ipv4.tcp_no_metrics_save=1 >/dev/null")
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
        launch(hb1, "send_bg", "sender", "--dsts", "10.0.2.4", "--seed", "2", *common)
        self.sink, self.sink_bg = Ctl(sock("sink_main")), Ctl(sock("sink_bg"))
        self.snd, self.snd_bg = Ctl(sock("send_main")), Ctl(sock("send_bg"))
        self.pings = [PingMon(h1, "10.0.1.2"), PingMon(h1, "10.0.2.2")]
        self.base_rtt = [2 * c.delay_mpls_ms / 1e3, 2 * c.delay_inet_ms / 1e3]
        time.sleep(1.0)

    @staticmethod
    def _shape(intf, rate_mbps, qpkts):
        n, node = intf.name, intf.node
        for cmd in (f"tc qdisc del dev {n} root 2>/dev/null; true",
                    f"tc qdisc add dev {n} root handle 1: htb default 1",
                    f"tc class add dev {n} parent 1: classid 1:1 htb rate {rate_mbps}mbit "
                    f"ceil {rate_mbps}mbit burst 15k cburst 15k",
                    f"tc qdisc add dev {n} parent 1:1 handle 10: pfifo limit {qpkts}"):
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
    def reset_episode(self, m0, amp, period, phase, bg_m0):
        """m0/amp: mean and amplitude (s) of the main-flow inter-arrival time; bg_m0: mean
        inter-arrival time of the (stationary) background flows."""
        for ctl in (self.snd, self.snd_bg):
            ctl.call(cmd="reset")
        for ctl in (self.sink, self.sink_bg):
            ctl.call(cmd="reset")
        self.snd.call(cmd="target", a=0.0)
        time.sleep(self.cfg.drain)                      # let queues empty
        self.snd_bg.call(cmd="start", m0=bg_m0, amp=0.0, period=1.0, phase=0.0)
        self.snd.call(cmd="start", m0=m0, amp=amp, period=period, phase=phase)
        self._prime()

    def _qstat(self, link):
        out = subprocess.run(["tc", "-s", "qdisc", "show", "dev", link.intf1.name],
                             capture_output=True, text=True).stdout
        m = _QSTAT.search(out)
        return tuple(int(x) for x in m.groups()) if m else (0, 0, 0)   # bytes, pkts, drops

    def _prime(self):
        self.snd.call(cmd="collect")
        self.sink.call(cmd="collect")
        self.q_prev = [self._qstat(self.bn_m), self._qstat(self.bn_i)]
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
        q = [self._qstat(self.bn_m), self._qstat(self.bn_i)]
        dq = [tuple(n - o for n, o in zip(qn, qo)) for qn, qo in zip(q, self.q_prev)]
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
        # link-level loss ratio lost/received, weighted by the main flows' share on each path
        loss = [d[2] / d[1] if d[1] > 0 else 0.0 for d in dq]
        loss_all = sum(r * l for r, l in zip(rx, loss)) / sum(rx) if sum(rx) > 0 else 0.0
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
            "loss_all": loss_all,
            "satisfaction": sum(sat) / len(sat) if sat else 1.0,
        }
