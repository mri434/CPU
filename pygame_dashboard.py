"""
Adaptive CPU Scheduler — Pygame Dashboard
==========================================
Uses the REAL trained PPO model and ML burst-predictor.

Controls:
  SPACE  — pause / resume
  S      — single step  (while paused)
  R      — reset simulation
  UP     — speed up
  DOWN   — slow down
  ESC    — quit
"""

import pygame
import sys
import math
import numpy as np
from collections import deque

# ── project imports ──────────────────────────────────────────
from env.workload_gen import WorkloadGenerator
from env.cpu_env import CPUSchedulerEnv
from models.ppo_agent import PPOAgent

# ─────────────────────────────────────────────────────────────
#  PYGAME  INIT
# ─────────────────────────────────────────────────────────────
pygame.init()

WIDTH, HEIGHT = 1280, 780
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Adaptive CPU Scheduler  ·  ML + RL")
clock = pygame.time.Clock()

# ─────────────────────────────────────────────────────────────
#  COLORS
# ─────────────────────────────────────────────────────────────
BG            = (18, 18, 24)
PANEL_BG      = (28, 28, 38)
WHITE         = (240, 240, 245)
DIM           = (120, 120, 140)
ACCENT        = (100, 120, 255)
GREEN         = (72, 199, 142)
RED           = (255, 95, 95)
ORANGE        = (255, 183, 77)

QUEUE_COLORS  = [
    (33, 150, 243),   # Q0  blue
    (255, 152, 0),    # Q1  orange
    (156, 39, 176),   # Q2  purple
    (76, 175, 80),    # Q3  green
]
QUEUE_DARK = [
    (20, 90, 150),
    (160, 95, 0),
    (95, 22, 110),
    (42, 110, 46),
]

# ─────────────────────────────────────────────────────────────
#  FONTS
# ─────────────────────────────────────────────────────────────
FONT_L  = pygame.font.SysFont("Segoe UI", 22, bold=True)
FONT_M  = pygame.font.SysFont("Segoe UI", 16)
FONT_S  = pygame.font.SysFont("Segoe UI", 13)
FONT_XS = pygame.font.SysFont("Segoe UI", 11)
FONT_TITLE = pygame.font.SysFont("Segoe UI", 26, bold=True)

# ─────────────────────────────────────────────────────────────
#  SIMULATION STATE
# ─────────────────────────────────────────────────────────────
NUM_PROC  = 8
SEED      = 42

def build_sim(seed=SEED, n=NUM_PROC):
    gen = WorkloadGenerator(seed=seed)
    procs = gen.generate(n=n)
    env = CPUSchedulerEnv(procs)
    agent = PPOAgent(env)
    agent.load()
    state, _ = env.reset()
    return env, agent, state

env, agent, state = build_sim()

# history buffers
hist_queue     = deque(maxlen=120)
hist_remaining = deque(maxlen=120)
hist_conf      = deque(maxlen=120)
logs           = deque(maxlen=8)

done      = False
paused    = False
tick_rate  = 4        # steps per second
step_count = 0

# latest info for the HUD
last_action = None
last_pred   = None
last_conf   = 0.5
last_pid    = None

# ─────────────────────────────────────────────────────────────
#  ANIMATION HELPERS
# ─────────────────────────────────────────────────────────────
# We keep a dict pid -> (current_x, current_y) and lerp toward target
anim_pos: dict[int, list[float]] = {}
LERP_SPEED = 0.18

def lerp(a, b, t):
    return a + (b - a) * t

def get_target_positions():
    """Return {pid: (target_x, target_y)} based on current queue state."""
    targets = {}
    QUEUE_X = 60
    LABEL_W = 70
    PROC_AREA_X = QUEUE_X + LABEL_W
    PROC_AREA_W = 420 - LABEL_W - 10
    PAD = 4

    for qi in range(4):
        q = env.queues[qi]
        n = len(q)
        if n == 0:
            continue
        block_w = max(22, min(48, (PROC_AREA_W - PAD * max(n - 1, 0)) // max(n, 1)))
        for j, (_, _, p) in enumerate(q):
            tx = PROC_AREA_X + j * (block_w + PAD)
            ty = 110 + qi * 90 + 18
            targets[p.pid] = (float(tx), float(ty))

    # current process (shown in the info card area — don't animate there)
    return targets

def update_anim():
    targets = get_target_positions()
    for pid, (tx, ty) in targets.items():
        if pid in anim_pos:
            anim_pos[pid][0] = lerp(anim_pos[pid][0], tx, LERP_SPEED)
            anim_pos[pid][1] = lerp(anim_pos[pid][1], ty, LERP_SPEED)
        else:
            anim_pos[pid] = [tx, ty]

    # remove pids no longer in any queue
    alive = set(targets.keys())
    for pid in list(anim_pos.keys()):
        if pid not in alive:
            del anim_pos[pid]

# ─────────────────────────────────────────────────────────────
#  SIMULATION STEP
# ─────────────────────────────────────────────────────────────
def sim_step():
    global state, done, step_count
    global last_action, last_pred, last_conf, last_pid

    if done:
        return

    p = env.current_process
    if p is None:
        done = True
        return

    # ML prediction  (burst predictor)
    pred, conf = env.predictor.predict(p)
    last_pred = "Interactive" if pred == 1 else "CPU-bound"
    last_conf = conf

    # RL decision   (PPO)
    raw_action = agent.model.predict(state)[0]
    action = int(raw_action.item()) if hasattr(raw_action, "item") else int(raw_action)
    last_action = ["Promote", "Stay", "Demote"][action]
    last_pid = p.pid

    # step env
    new_state, reward, done_flag, _, _ = env.step(action)
    state = new_state
    step_count += 1

    hist_queue.append(p.queue_level)
    hist_remaining.append(p.remaining)
    hist_conf.append(conf)

    action_icon = ["▲", "●", "▼"][action]
    logs.appendleft(f"{action_icon}  P{p.pid} → {last_action}  (conf {conf:.0%})")

    if done_flag:
        done = True

# ─────────────────────────────────────────────────────────────
#  DRAWING  HELPERS
# ─────────────────────────────────────────────────────────────
def draw_rounded_rect(surf, color, rect, radius=8, alpha=255):
    """Draw a filled rounded rectangle, supporting alpha."""
    if alpha < 255:
        s = pygame.Surface((rect[2], rect[3]), pygame.SRCALPHA)
        pygame.draw.rect(s, (*color, alpha), (0, 0, rect[2], rect[3]),
                         border_radius=radius)
        surf.blit(s, (rect[0], rect[1]))
    else:
        pygame.draw.rect(surf, color, rect, border_radius=radius)

def draw_panel(x, y, w, h, title=None):
    draw_rounded_rect(screen, PANEL_BG, (x, y, w, h), 12)
    if title:
        txt = FONT_M.render(title, True, DIM)
        screen.blit(txt, (x + 14, y + 8))

# ── Queues ──
def draw_queues():
    QUEUE_X  = 60
    QUEUE_W  = 420
    LABEL_W  = 70
    PROC_AREA_X = QUEUE_X + LABEL_W
    PROC_AREA_W = QUEUE_W - LABEL_W - 10
    PROC_H   = 28
    PAD      = 4

    for qi in range(4):
        qy = 110 + qi * 90
        # queue bar background
        draw_rounded_rect(screen, QUEUE_DARK[qi], (QUEUE_X, qy, QUEUE_W, 56), 10, 180)
        # queue label
        lbl = FONT_L.render(f"Q{qi}", True, QUEUE_COLORS[qi])
        screen.blit(lbl, (QUEUE_X + 12, qy + 14))

        q = env.queues[qi]
        n = len(q)
        if n == 0:
            empty_t = FONT_S.render("empty", True, (*DIM, 100))
            screen.blit(empty_t, (PROC_AREA_X + 4, qy + 18))
            continue

        block_w = max(22, min(48, (PROC_AREA_W - PAD * max(n - 1, 0)) // max(n, 1)))

        for j, (_, _, p) in enumerate(q):
            # use animated position if available
            if p.pid in anim_pos:
                bx = anim_pos[p.pid][0]
                by = anim_pos[p.pid][1]
            else:
                bx = PROC_AREA_X + j * (block_w + PAD)
                by = qy + 18

            if bx + block_w > QUEUE_X + QUEUE_W - 4:
                overflow = FONT_XS.render(f"+{n - j}", True, WHITE)
                screen.blit(overflow, (int(bx), int(by) + 5))
                break

            # block glow for current process
            is_current = (env.current_process and p.pid == env.current_process.pid)
            col = ACCENT if is_current else (50, 50, 60)
            draw_rounded_rect(screen, col, (int(bx), int(by), block_w, PROC_H), 5)

            pid_txt = FONT_S.render(f"P{p.pid}", True, WHITE)
            tx = int(bx) + (block_w - pid_txt.get_width()) // 2
            ty = int(by) + (PROC_H - pid_txt.get_height()) // 2
            screen.blit(pid_txt, (tx, ty))

# ── Mini-graph ──
def draw_graph(data, x, y, w, h, color, label):
    draw_panel(x, y, w, h + 22)
    lbl = FONT_S.render(label, True, DIM)
    screen.blit(lbl, (x + 10, y + 4))

    if len(data) < 2:
        return

    gx = x + 8
    gy = y + 24
    gw = w - 16
    gh = h - 8

    vals = list(data)
    lo = min(vals)
    hi = max(vals)
    rng = hi - lo if hi != lo else 1

    points = []
    for i, v in enumerate(vals):
        px = gx + i * gw / max(len(vals) - 1, 1)
        py = gy + gh - ((v - lo) / rng) * gh
        points.append((px, py))

    # filled area
    if len(points) >= 2:
        fill_pts = list(points) + [(points[-1][0], gy + gh), (points[0][0], gy + gh)]
        fill_surf = pygame.Surface((w, h + 22), pygame.SRCALPHA)
        shifted = [(px - x, py - y) for px, py in fill_pts]
        pygame.draw.polygon(fill_surf, (*color, 40), shifted)
        screen.blit(fill_surf, (x, y))

    # line
    pygame.draw.lines(screen, color, False, points, 2)

# ── Info card (right side) ──
def draw_info_card():
    cx, cy = 520, 110
    draw_panel(cx, cy, 240, 250, "Current Process")

    if done:
        txt = FONT_M.render("✓  All processes done", True, GREEN)
        screen.blit(txt, (cx + 20, cy + 60))
        return

    if last_pid is None:
        return

    y = cy + 34
    items = [
        ("PID",        f"P{last_pid}",      WHITE),
        ("ML Type",    str(last_pred),       ORANGE if last_pred == "Interactive" else ACCENT),
        ("Confidence", f"{last_conf:.0%}",   GREEN if last_conf > 0.9 else ORANGE),
        ("RL Action",  str(last_action),     GREEN if last_action == "Promote"
                                              else RED if last_action == "Demote" else DIM),
        ("Step",       str(step_count),      WHITE),
        ("Tick Rate",  f"{tick_rate} fps",   DIM),
    ]

    for lbl, val, col in items:
        lt = FONT_S.render(lbl, True, DIM)
        vt = FONT_M.render(val, True, col)
        screen.blit(lt, (cx + 16, y))
        screen.blit(vt, (cx + 120, y - 2))
        y += 34

# ── Logs ──
def draw_logs():
    lx, ly = 520, 380
    draw_panel(lx, ly, 240, 200, "Event Feed")

    y = ly + 30
    for i, log in enumerate(logs):
        alpha = max(80, 255 - i * 25)
        surf = FONT_S.render(log, True, (*WHITE[:3],))
        s = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
        s.blit(surf, (0, 0))
        s.set_alpha(alpha)
        screen.blit(s, (lx + 12, y))
        y += 20

# ── Status bar ──
def draw_status_bar():
    bar_y = HEIGHT - 36
    pygame.draw.rect(screen, (22, 22, 30), (0, bar_y, WIDTH, 36))
    mode = "PAUSED" if paused else ("DONE" if done else "RUNNING")
    mode_col = ORANGE if paused else (GREEN if not done else DIM)
    txt = FONT_S.render(
        f"  {mode}   |   SPACE: pause   S: step   R: reset   ↑↓: speed   ESC: quit",
        True, mode_col
    )
    screen.blit(txt, (12, bar_y + 8))

# ── Title ──
def draw_title():
    txt = FONT_TITLE.render("Adaptive CPU Scheduler  ·  ML + RL", True, WHITE)
    screen.blit(txt, (WIDTH // 2 - txt.get_width() // 2, 18))

    sub = FONT_S.render("PPO Agent  ×  Burst Predictor  ×  MLFQ + CFS", True, DIM)
    screen.blit(sub, (WIDTH // 2 - sub.get_width() // 2, 50))

# ── Progress bar for processes ──
def draw_progress():
    px, py = 800, 110
    draw_panel(px, py, 440, 250, "Process Progress")

    y = py + 34
    for p in env.processes:
        frac = 1.0 - (p.remaining / max(p.burst, 1))
        bar_w = 300
        # label
        pid_txt = FONT_S.render(f"P{p.pid}", True, WHITE)
        screen.blit(pid_txt, (px + 14, y))

        # bg bar
        draw_rounded_rect(screen, (40, 40, 50), (px + 50, y + 2, bar_w, 14), 4)
        # filled bar
        fill_w = int(bar_w * frac)
        if fill_w > 0:
            col = GREEN if frac >= 1.0 else ACCENT
            draw_rounded_rect(screen, col, (px + 50, y + 2, fill_w, 14), 4)

        # percentage
        pct = FONT_XS.render(f"{frac:.0%}", True, DIM)
        screen.blit(pct, (px + 50 + bar_w + 8, y + 1))

        # remaining
        rem = FONT_XS.render(f"rem {p.remaining}", True, DIM)
        screen.blit(rem, (px + 50 + bar_w + 50, y + 1))

        y += 26

# ─────────────────────────────────────────────────────────────
#  MAIN  LOOP
# ─────────────────────────────────────────────────────────────
frame_acc = 0.0
running = True

while running:
    dt = clock.tick(60) / 1000.0  # target 60fps for smooth animation

    # ── events ──
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_SPACE:
                paused = not paused
            elif event.key == pygame.K_s and paused:
                sim_step()
            elif event.key == pygame.K_r:
                env, agent, state = build_sim()
                hist_queue.clear(); hist_remaining.clear(); hist_conf.clear()
                logs.clear(); anim_pos.clear()
                done = False; paused = False; step_count = 0
                last_action = None; last_pred = None; last_conf = 0.5; last_pid = None
            elif event.key == pygame.K_UP:
                tick_rate = min(30, tick_rate + 1)
            elif event.key == pygame.K_DOWN:
                tick_rate = max(1, tick_rate - 1)

    # ── auto step ──
    if not paused and not done:
        frame_acc += dt
        interval = 1.0 / tick_rate
        while frame_acc >= interval:
            sim_step()
            frame_acc -= interval

    # ── animate ──
    update_anim()

    # ── draw ──
    screen.fill(BG)

    draw_title()
    draw_queues()
    draw_info_card()
    draw_logs()
    draw_progress()

    # graphs
    draw_graph(hist_queue,     800, 380, 210, 120, QUEUE_COLORS[0], "Queue Level")
    draw_graph(hist_remaining, 1030, 380, 210, 120, ORANGE,          "Remaining")
    draw_graph(hist_conf,      800, 530, 210, 120, GREEN,            "Confidence")

    draw_status_bar()

    pygame.display.flip()

pygame.quit()
sys.exit()