#!/usr/bin/env python3
"""Rule-based SuperTux bot.

Listens on a UDP port for state packets from the instrumented game and replies
with an action mask each tick. Deliberately heuristic (no ML): gap/wall/enemy
lookahead over the solidity map, plus stuck recovery.
"""

import argparse
import math
import random
import re
import socket
import time

MASK_LEFT = 1
MASK_RIGHT = 2
MASK_JUMP = 4
MASK_ACTION = 8
MASK_DOWN = 16
MASK_UP = 32

HAZARD_RE = re.compile(
    r"snowball|iceblock|mrice|flame|candle|spiky|skull|bomb|fuse|haywire|dart|fish|"
    r"yeti|stalactite|stump|tree|spider|snail|owl|jumpy|bounce|zeek|crystallo|toad|"
    r"mole|plant|totem|dispenser|badguy|walking|smartball|kugel|igel|poison|leaf"
)

COIN_CLASSES = {"coin", "heavy-coin"}
BLOCK_CLASSES = {"bonusblock", "brick", "infoblock"}
POWERUP_CLASSES = {"powerup", "flower", "fireflower", "iceflower", "egg",
                   "oneup", "1up", "growup", "special-riser", "moving-sprite"}


class Map:
    def __init__(self):
        self.gw = 0
        self.gh = 0
        self.tile_w = 32.0
        self.tile_h = 32.0
        self.min_x = 0.0
        self.min_y = 0.0
        self.grid = bytearray()
        self.chunks = {}
        self.total = 0

    def feed(self, header, payload):
        parts = header.split()
        # M <offset> <total> <gw> <gh> <tw> <th> <minx> <miny>
        offset, total = int(parts[1]), int(parts[2])
        if offset == 0:
            self.gw, self.gh = int(parts[3]), int(parts[4])
            self.tile_w, self.tile_h = float(parts[5]), float(parts[6])
            self.min_x, self.min_y = float(parts[7]), float(parts[8])
            self.total = total
            self.chunks = {}
        self.chunks[offset] = payload
        if sum(len(v) for v in self.chunks.values()) >= self.total:
            buf = bytearray(self.total)
            for off, data in self.chunks.items():
                buf[off : off + len(data)] = data
            self.grid = buf
            self.chunks = {}

    def ready(self):
        return len(self.grid) == self.total > 0

    def flags(self, tx, ty):
        if tx < 0 or ty < 0 or tx >= self.gw or ty >= self.gh:
            return 0
        return self.grid[ty * self.gw + tx]

    def solid(self, tx, ty):
        return (self.flags(tx, ty) & 1) != 0

    def unisolid(self, tx, ty):
        return (self.flags(tx, ty) & 2) != 0

    def hazard(self, tx, ty):
        return (self.flags(tx, ty) & 4) != 0

    def tile_x(self, x):
        return int(math.floor((x - self.min_x) / self.tile_w))

    def tile_y(self, y):
        return int(math.floor((y - self.min_y) / self.tile_h))


class Bot:
    def __init__(self, verbose=False):
        self.map = Map()
        self.verbose = verbose
        self.noop = False
        self.frame = -1
        self.x = 0.0
        self.y = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.on_ground = False
        self.big = False
        self.objects = []
        self.jump_ticks = 0
        self.last_x = 0.0
        self.stuck = 0
        self.deaths = 0
        self.last_frame = -1
        self.ground_streak = 0
        self.ready = False
        self.ready_reported = False
        self.explore = 0.0
        self.random_ticks = 0
        self.random_mask = 0
        self.rng = random.Random(0)
        self.goal = "none"
        self.target = None
        self.pattern = ""
        self.pattern_period = 30
        self.pattern_frames = 600
        self.pattern_seq = []
        self.ticks_ready = 0
        self.bonus = 0
        self.prev_bonus = 0
        self.passive = False
        self.script = []
        self.script_t0 = None
        self.prev_x = 0.0
        self.prev_vy = 0.0
        self.prev_big = False
        self.block_hit_done = set()
        self.seen_classes = set()
        self.probe = ""
        self.probe_period = 90
        self.probe_hold = 24
        self.probe_mask = 0

    def is_goal_class(self, cls):
        if self.goal == "fire":
            return cls in {"bonusblock", "brick"} or cls in POWERUP_CLASSES
        if self.goal == "coins":
            return cls in COIN_CLASSES
        if self.goal == "blocks":
            return cls in BLOCK_CLASSES
        if self.goal == "powerups":
            return cls in POWERUP_CLASSES
        if self.goal == "enemies":
            return bool(HAZARD_RE.search(cls))
        return (cls in COIN_CLASSES or cls in BLOCK_CLASSES or
                cls in POWERUP_CLASSES or bool(HAZARD_RE.search(cls)))

    def pick_target(self):
        if self.goal in ("", "none"):
            self.target = None
            return None
        best = None
        best_d = 1e9
        for cls, ox, oy, ow, oh, mvx, mvy in self.objects:
            if cls == "moving-object" or not self.is_goal_class(cls):
                continue
            dx = ox - self.x
            dy = oy - self.y
            if abs(dx) > 420 or abs(dy) > 220:
                continue
            # prefer targets ahead of Tux
            d = abs(dx) + (0.0 if dx > 0 else 60.0)
            if d < best_d:
                best_d = d
                best = (cls, ox, oy)
        self.target = best
        return best

    def check_target_event(self):
        if self.target is None:
            return
        tcls, tx, ty = self.target
        alive = any(
            o[0] == tcls and abs(o[1] - tx) < 40 and abs(o[2] - ty) < 40
            for o in self.objects
        )
        if not alive:
            # Only count it if Tux is actually next to where the target was;
            # otherwise it's just camera culling, not a collected/killed item.
            if abs(tx - self.x) < 80 and abs(ty - self.y) < 80:
                if tcls in COIN_CLASSES:
                    print(f"EVENT coin {self.frame} {int(self.x)} {int(self.y)}", flush=True)
                elif tcls in POWERUP_CLASSES:
                    print(f"EVENT powerup {self.frame} {int(self.x)} {int(self.y)}", flush=True)
                elif HAZARD_RE.search(tcls):
                    print(f"EVENT stomp {tcls} {self.frame} {int(self.x)} {int(self.y)}", flush=True)
                else:
                    print(f"EVENT block {tcls} {self.frame} {int(self.x)} {int(self.y)}", flush=True)
            self.target = None

    def parse(self, data):
        msg = data.decode("latin-1")
        parts = msg.split(";")
        head = parts[0].split()
        if head[0] != "S":
            return False
        vals = head[1:]
        (frame, x, y, vx, vy, on_ground, big, bonus, camx, camy) = vals[:10]
        self.prev_x = self.x
        self.prev_vy = self.vy
        self.prev_big = self.big
        self.frame = int(frame)
        self.x, self.y, self.vx, self.vy = map(float, (x, y, vx, vy))
        self.on_ground = on_ground == "1"
        self.big = big == "1"
        self.prev_bonus = self.bonus
        self.bonus = int(bonus)
        if self.ready:
            if self.x < self.prev_x - 200:
                print(f"EVENT death {self.frame} {int(self.x)} {int(self.y)} {int(self.prev_x)} {int(self.prev_vy)}", flush=True)
                self.target = None
            if self.prev_big and not self.big:
                print(f"EVENT damage {self.frame} {int(self.x)} {int(self.y)}", flush=True)
            if self.prev_bonus != self.bonus:
                print(f"EVENT transform {self.frame} {self.prev_bonus}->{self.bonus} {int(self.x)} {int(self.y)}", flush=True)
        self.objects = []
        for p in parts[1:]:
            f = p.split()
            if len(f) != 7:
                continue
            try:
                self.objects.append(
                    (f[0], float(f[1]), float(f[2]), float(f[3]), float(f[4]),
                     float(f[5]), float(f[6]))
                )
            except ValueError:
                pass
        for o in self.objects:
            if o[0] not in self.seen_classes:
                self.seen_classes.add(o[0])
                print(f"CLASS {o[0]}", flush=True)
            if o[0] == "moving-sprite" and self.frame % 6 == 0:
                print(f"EGG {self.frame} {int(o[1])} {int(o[2])}", flush=True)
        return True

    def hazard_ahead(self, feet_y, body_top):
        for cls, ox, oy, ow, oh, _, _ in self.objects:
            if not HAZARD_RE.search(cls):
                continue
            ocy = oy + oh / 2.0
            if not (feet_y - 90 < ocy < feet_y + 20):
                continue
            dx = ox - self.x
            if 0 <= dx < 150:
                return True
            if -40 < dx < 0 and abs(ocy - body_top) < 40:
                return True
        return False

    def surface(self, tx, ty, max_drop=6):
        for t in range(ty, ty + max_drop):
            if self.map.hazard(tx, t):
                return None  # spikes/lava are not landable ground
            if self.map.solid(tx, t) or self.map.unisolid(tx, t):
                return t
        return None

    def decide(self):
        mask = MASK_RIGHT | MASK_ACTION
        self.dbg = {}
        if self.noop:
            return 0
        # Wait for gameplay to actually start: during the intro Tux is in a
        # scripted airborne state, and acting then drags it off the spawn.
        if self.on_ground:
            self.ground_streak += 1
        else:
            self.ground_streak = 0
        if self.ground_streak >= 3:
            self.ready = True
            if not self.ready_reported:
                self.ready_reported = True
                print(f"READY {self.frame}", flush=True)
        if not self.ready:
            return 0

        # Controlled probes: hold one key alone for a few ticks periodically.
        if self.probe:
            if self.frame % self.probe_period < self.probe_hold:
                return self.probe_mask

        # Scripted locomotion patterns: walk/run switching, direction changes,
        # stop-go, duck, jump length variation. Safety still applies below.
        self.ticks_ready += 1
        if self.script:
            # entries may be in ticks (int) or in seconds ("0.6s"); seconds are resolved against
            # wall-clock time since the first ready tick, which is stable across turbo rates
            if self.script_t0 is None:
                self.script_t0 = time.monotonic()
            now = time.monotonic() - self.script_t0
            m = 0
            for t, mm, is_sec in self.script:
                v = now if is_sec else self.ticks_ready
                if t <= v:
                    m = mm
            return m
        if self.passive:
            return 0
        if (self.pattern and self.pattern_seq
                and self.ticks_ready < self.pattern_frames):
            step = (self.frame // self.pattern_period) % len(self.pattern_seq)
            mask = self.pattern_seq[step]

        # Exploration: random action bursts so the action space is covered
        # (needed later for action-conditioned / keyboard-controllable models).
        if self.explore > 0.0:
            if self.random_ticks > 0:
                self.random_ticks -= 1
                return self.random_mask
            if self.rng.random() < self.explore:
                mask = 0
                for bit, weight in ((MASK_RIGHT, 0.7), (MASK_LEFT, 0.25),
                                    (MASK_JUMP, 0.55), (MASK_ACTION, 0.6),
                                    (MASK_DOWN, 0.15), (MASK_UP, 0.15)):
                    if self.rng.random() < weight:
                        mask |= bit
                self.random_mask = mask
                self.random_ticks = self.rng.randint(6, 24)
                return mask
        if not self.map.ready():
            return MASK_RIGHT

        w = 32.0
        feet_y = self.y + (62.0 if self.big else 30.0)
        tx = self.map.tile_x(self.x)
        ty_feet = self.map.tile_y(feet_y)
        body_top = self.y
        self.dbg = dict(tx=tx, ty=ty_feet)

        # Curiosity policy: steer toward the selected interaction target
        # (coin / block / powerup / enemy). Terrain safety below still wins.
        self.check_target_event()
        target = self.pick_target()
        if target is not None:
            tcls, ox, oy = target
            dx = ox - self.x
            dy = oy - self.y
            if (tcls in BLOCK_CLASSES or tcls in POWERUP_CLASSES) and dy < -8:
                # hit blocks from below / land on the block row with a running
                # jump; once airborne keep horizontal momentum so the arc
                # actually carries Tux onto the row instead of reversing
                if not self.on_ground and abs(self.vx) > 40:
                    mask = (MASK_RIGHT if self.vx > 0 else MASK_LEFT) | MASK_ACTION
                else:
                    mask = (MASK_LEFT if dx < -8 else MASK_RIGHT) | MASK_ACTION
                if self.on_ground and -12 <= dx <= 60:
                    mask |= MASK_JUMP
                    self.jump_ticks = 30
            else:
                align = 24
                if dx < -align:
                    mask = MASK_LEFT | MASK_ACTION
                elif dx > align:
                    mask = MASK_RIGHT | MASK_ACTION
                else:
                    mask = MASK_ACTION
        self.dbg["target"] = None if target is None else f"{target[0]}@{int(target[1]-self.x):+d}"

        # stuck recovery
        if abs(self.x - self.last_x) < 1.0:
            self.stuck += 1
        else:
            self.stuck = 0
            self.last_x = self.x

        if self.on_ground:
            # wall ahead: check up to 3 tiles out and 4 tiles tall, so we jump
            # early enough to clear a full-height pillar at run speed
            wall = any(
                self.map.solid(tx + dx, ty_feet - k)
                for dx in (1, 2, 3, 4)
                for k in (1, 2, 3, 4)
            )
            # gap within the next 3 tiles (jump closer to the edge)
            gap = False
            for dx in range(1, 4):
                if self.surface(tx + dx, ty_feet, max_drop=5) is None:
                    gap = True
                    break
            enemy = self.hazard_ahead(feet_y, body_top)
            slow = abs(self.vx) < 40 and self.stuck > 10
            hurt_here = any(
                self.map.hazard(tx + dx, ty_feet + dy)
                for dx in (-1, 0, 1)
                for dy in (0, 1)
            )
            self.dbg = dict(tx=tx, ty=ty_feet, wall=wall, gap=gap, enemy=enemy, big=int(self.big),
                            stuck=self.stuck, hurt=hurt_here)
            if wall or gap or enemy or slow or hurt_here or self.stuck > 20:
                mask |= MASK_JUMP
                self.jump_ticks = 30
                self.stuck = 0
            if target is not None:
                tcls, ox, oy = target
                dx = ox - self.x
                dy = oy - self.y
                if abs(dx) <= 12 and dy < -8:
                    # target above: jump to hit the block / grab the item
                    mask |= MASK_JUMP
                    self.jump_ticks = 30
                if HAZARD_RE.search(tcls) and abs(dx) < 90 and abs(dy) < 70:
                    # jump on the enemy to stomp it
                    mask |= MASK_JUMP
                    self.jump_ticks = 30
        else:
            if self.stuck > 40:
                # pinned mid-air against geometry: stop pushing and fall back
                mask = 0
                self.jump_ticks = 0
                self.stuck = 0
            elif self.vy < 0:
                # hold jump while rising: SuperTux's early-apex gravity makes
                # an early release cut the jump short
                mask |= MASK_JUMP

        # ceiling bump under a targeted block => a real block hit
        if (target is not None and target[0] in BLOCK_CLASSES
                and not self.on_ground and self.prev_vy < 0.0 <= self.vy):
            tcls, ox, oy = target
            if abs(ox - self.x) < 56 and (oy - self.y) < -8:
                key = (round(ox), round(oy))
                if key not in self.block_hit_done:
                    self.block_hit_done.add(key)
                    print(f"EVENT block_hit {tcls} {self.frame} {int(self.x)} {int(self.y)}", flush=True)

        return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7777)
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--dump", default=None, help="write map ascii dump here")
    ap.add_argument("--noop", action="store_true")
    ap.add_argument("--csv", default=None, help="write per-tick action log here")
    ap.add_argument("--explore", type=float, default=0.0,
                    help="probability of starting a random action burst (0..1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--goal", default="none",
                    help="curiosity target: coins|blocks|enemies|powerups|mixed|none")
    ap.add_argument("--probe", default="",
                    help="hold a single key periodically: left|right|jump|action|down|up")
    ap.add_argument("--probe-period", type=int, default=90)
    ap.add_argument("--pattern", default="",
                    help="walkrun|zigzag|stopgo|duck|jumpmix|dirjump|walkjump")
    ap.add_argument("--pattern-period", type=int, default=30)
    ap.add_argument("--pattern-frames", type=int, default=600)
    ap.add_argument("--passive", action="store_true")
    ap.add_argument("--script-file", default="")
    ap.add_argument("--probe-hold", type=int, default=24)
    args = ap.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", args.port))
    sock.settimeout(0.5)
    bot = Bot(args.verbose)
    bot.noop = args.noop
    bot.explore = args.explore
    bot.rng = random.Random(args.seed)
    bot.goal = args.goal
    probe_map = {
        "left": MASK_LEFT, "right": MASK_RIGHT, "jump": MASK_JUMP,
        "action": MASK_ACTION, "down": MASK_DOWN, "up": MASK_UP,
    }
    bot.probe = args.probe
    bot.probe_period = args.probe_period
    bot.probe_hold = args.probe_hold
    bot.probe_mask = probe_map.get(args.probe, 0)
    R, A, L, J, D = MASK_RIGHT, MASK_ACTION, MASK_LEFT, MASK_JUMP, MASK_DOWN
    patterns = {
        "walkrun": [R, R | A],
        "zigzag": [R | A, L | A],
        "stopgo": [R | A, 0],
        "duck": [R | A, R | A | D],
        "jumpmix": [R | A | J, R | A, R, R | A | J],
        "dirjump": [R | A | J, R | A, L | A | J, L | A],
        "walkjump": [R | J, R],
        "jumpleft": [L | J, L, L | A | J, L],
        "walkleft": [L, L | A],
        "walkonly": [R | J, R],
        "duckmove": [R | A | D, R | A],
        "airupdown": [R | A | J | MASK_UP, R | A | MASK_UP, R | A | J | MASK_DOWN, R | A | MASK_DOWN],
        "jumponly": [J, 0, J, 0],
    }
    bot.pattern = args.pattern
    bot.pattern_period = max(4, args.pattern_period)
    bot.pattern_seq = patterns.get(args.pattern, [])
    bot.pattern_frames = max(60, args.pattern_frames)
    bot.passive = args.passive
    if args.script_file:
        seq=[]
        for ln in open(args.script_file):
            ln=ln.strip()
            if not ln or ln.startswith("#"): continue
            parts = ln.split()
            if len(parts) != 2:
                continue
            t, m = parts
            if t.endswith("s"):
                seq.append((float(t[:-1]), int(m), True))
            else:
                seq.append((int(t), int(m), False))
        bot.script=sorted(seq)
    csvf = open(args.csv, "w", buffering=1) if args.csv else None
    if csvf:
        csvf.write("frame,mask,x,y,vx,vy,on_ground,t\n")

    start = time.time()
    map_printed = False
    capture_sent = False
    while True:
        if args.duration and time.time() - start > args.duration:
            break
        try:
            data, addr = sock.recvfrom(70000)
        except socket.timeout:
            continue
        if not data:
            continue
        if data[:2] == b"S ":
            bot.parse(data)
        elif data[:2] == b"M ":
            nl = data.find(b"\n")
            if nl > 0:
                bot.map.feed(data[:nl].decode("latin-1"), data[nl + 1 :])
        elif data[:2] == b"F ":
            print(f"FINISHED win={data[2:3].decode(errors='ignore')}", flush=True)
        if bot.map.ready() and not map_printed:
            print(f"map {bot.map.gw}x{bot.map.gh} tile={bot.map.tile_w:.0f} "
                  f"min=({bot.map.min_x:.0f},{bot.map.min_y:.0f})", flush=True)
            map_printed = True
            if args.dump:
                with open(args.dump, "w") as f:
                    for ty in range(bot.map.gh):
                        row = []
                        for tx in range(bot.map.gw):
                            fl = bot.map.flags(tx, ty)
                            row.append("#" if fl & 1 else ("=" if fl & 2 else "."))
                        f.write("".join(row) + "\n")
                print(f"dumped map to {args.dump}", flush=True)
        if bot.frame == bot.last_frame:
            continue
        bot.last_frame = bot.frame
        mask = bot.decide()
        sock.sendto(f"A {mask}".encode(), addr)
        if bot.ready and not capture_sent:
            sock.sendto(b"C 1", addr)
            capture_sent = True
        if csvf:
            csvf.write(f"{bot.frame},{mask},{bot.x:.2f},{bot.y:.2f},"
                        f"{bot.vx:.2f},{bot.vy:.2f},{int(bot.on_ground)},"
                        f"{time.monotonic():.6f}\n")
        if bot.frame % 120 == 0:
            near = [
                (o[0], int(o[1] - bot.x), int(o[2] - bot.y))
                for o in bot.objects
                if abs(o[1] - bot.x) < 240 and abs(o[2] - bot.y) < 160
            ]
            print(f"f{bot.frame} x={bot.x:.0f} y={bot.y:.0f} vx={bot.vx:.0f} "
                  f"g={int(bot.on_ground)} m={mask} {getattr(bot, 'dbg', {})} "
                  f"near={near[:5]}", flush=True)

    print("bot stopped")


if __name__ == "__main__":
    main()
