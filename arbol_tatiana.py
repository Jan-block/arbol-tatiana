"""
Arbolito navideño para Tatiana  -  versión mejorada
Bosque nevado de noche con aurora boreal, el árbol se arma por etapas,
se enciende con luces que titilan y al final gira en 3D con un mensaje.

    py -m pip install pygame-ce numpy pillow
    git clone --depth 1 https://github.com/Nzsqh/Ascii-3D-Python
    py arbol_tatiana_claude.py

La carpeta Ascii-3D-Python debe quedar junto a este archivo: al hacer
clic en los regalos se abre su animación letter (sobre + rosa). Esa
ventana primero muestra "rendering... %" porque precalcula los cuadros;
es normal, no está colgada.

Controles:
    R = repetir el armado        ESPACIO = pausar / reanudar giro
    Arrastrar con el mouse = girar el árbol a mano
    Clic en los regalos = sorpresa + carta con rosa
    M = música on/off            F = pantalla completa        ESC = salir
"""
import math
import os
import random
import subprocess
import sys

import numpy as np
import pygame

W, H = 1000, 850
CX, CY = W // 2, H // 2 - 30
rng = np.random.default_rng(7)
pr = random.Random(11)
BASE, TREE_H, TREE_R, TIERS = -1.35, 2.75, 1.32, 6
CAM, FOCAL, TILT = 9.0, 1500.0, 0.22
CT, ST = math.cos(TILT), math.sin(TILT)
TAU = 2 * math.pi
OFFS = [(2, 2), (2, 1), (1, 2), (2, 0), (0, 2), (1, 1), (1, 0), (0, 1), (0, 0)]

# colores de luz: dorado, rojo, azul, rosa, blanco cálido, verde
GL = [(255, 196, 90), (255, 70, 60), (90, 160, 255),
      (255, 110, 190), (255, 245, 225), (120, 255, 170)]
BALLS = [(220, 40, 48), (255, 200, 70), (222, 230, 242), (60, 110, 230), (170, 70, 200)]
SZ = [12, 22, 34]          # tamaños de los destellos de las luces


# ------------------------------------------------------------------ utilidades
def tree_radius(h):
    frac = (h * TIERS) % 1.0
    return TREE_R * (1 - h) * (0.62 + 0.38 * (1 - frac))


def project(p, ang):
    ca, sa = math.cos(ang), math.sin(ang)
    x = p[..., 0] * ca + p[..., 2] * sa
    z = -p[..., 0] * sa + p[..., 2] * ca
    y = p[..., 1] * CT - z * ST
    z2 = p[..., 1] * ST + z * CT
    k = FOCAL / (CAM - z2)
    return CX + x * k, CY - y * k, z2, k, z


def make_glow(color, size, level=1.0, core=0.16, power=2.4):
    c = (np.arange(size) - (size - 1) / 2) / ((size - 1) / 2)
    d = np.hypot(c[:, None], c[None, :])
    halo = np.clip(1 - d, 0, 1) ** power * 0.75
    centre = np.exp(-(d / core) ** 2)
    inten = np.clip(halo + centre, 0, 1.2) * level
    rgb = inten[..., None] * np.array(color, float)[None, None, :]
    rgb += (centre * level * 110)[..., None]
    return pygame.surfarray.make_surface(np.clip(rgb, 0, 255).astype(np.uint8))


def make_ball(color, rad):
    s = 2 * rad + 3
    c = np.arange(s) - (s - 1) / 2
    X, Y = np.meshgrid(c, c, indexing="ij")
    d2 = (X ** 2 + Y ** 2) / rad ** 2
    nz = np.sqrt(np.clip(1 - d2, 0, 1))
    nx, ny = X / rad, Y / rad
    L = np.array([-0.45, -0.55, 0.70]); L /= np.linalg.norm(L)
    Hv = L + np.array([0, 0, 1.0]); Hv /= np.linalg.norm(Hv)
    diff = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
    spec = np.clip(nx * Hv[0] + ny * Hv[1] + nz * Hv[2], 0, 1) ** 48
    rim = (1 - nz) ** 2 * 0.3
    base = np.array(color, float)
    rgb = (base * (0.26 + 0.85 * diff[..., None]) + spec[..., None] * 240
           + rim[..., None] * base * 0.5)
    alpha = np.clip((1 - np.sqrt(d2)) * rad * 1.2, 0, 1) * 255
    surf = pygame.Surface((s, s), pygame.SRCALPHA)
    a3 = pygame.surfarray.pixels3d(surf); a3[:] = np.clip(rgb, 0, 255).astype(np.uint8); del a3
    aa = pygame.surfarray.pixels_alpha(surf); aa[:] = alpha.astype(np.uint8); del aa
    if rad >= 7:
        pygame.draw.rect(surf, (235, 195, 85), (s // 2 - 2, 0, 4, 3))
    return surf


def make_heart(color, size=96):
    ss = size * 3
    c = np.linspace(-1.35, 1.35, ss)
    X, Y = np.meshgrid(c, -c + 0.12, indexing="ij")
    f = (X ** 2 + Y ** 2 - 1) ** 3 - X ** 2 * Y ** 3
    mask = (f <= 0).astype(float)
    hl = np.exp(-(((X + 0.45) ** 2 + (Y - 0.45) ** 2) / 0.07)) * 0.6
    rgb = np.array(color, float) * (0.82 + 0.18 * Y[..., None]) + hl[..., None] * 200
    surf = pygame.Surface((ss, ss), pygame.SRCALPHA)
    a3 = pygame.surfarray.pixels3d(surf); a3[:] = np.clip(rgb, 0, 255).astype(np.uint8); del a3
    aa = pygame.surfarray.pixels_alpha(surf); aa[:] = (mask * 255).astype(np.uint8); del aa
    return pygame.transform.smoothscale(surf, (size, size))


def make_flare(size=256):
    c = (np.arange(size) - (size - 1) / 2) / ((size - 1) / 2)
    X, Y = np.meshgrid(c, c, indexing="ij")
    ray_h = np.exp(-(Y / 0.022) ** 2) * np.clip(1 - np.abs(X), 0, 1) ** 2.6
    ray_v = np.exp(-(X / 0.022) ** 2) * np.clip(1 - np.abs(Y), 0, 1) ** 2.6
    i = np.clip(ray_h + ray_v, 0, 1)
    rgb = i[..., None] * np.array((255, 236, 170.))
    return pygame.surfarray.make_surface(np.clip(rgb, 0, 255).astype(np.uint8))


def lerp(a, b, k):
    return a + (b - a) * k


# ------------------------------------------------------------------ escena 3D
def build_scene():
    parts = []
    culls = []
    nss = []

    def add(pts, color, t0, size=2.0, cull=1e9, ns=0.0):
        pts = np.asarray(pts, float).reshape(-1, 3)
        n = len(pts)
        culls.append(np.broadcast_to(np.asarray(cull, float), (n,)).copy())
        nss.append(np.full(n, ns))
        col = np.broadcast_to(np.asarray(color, float), (n, 3)).copy()
        tt = np.broadcast_to(np.asarray(t0, float), (n,)).copy()
        parts.append((pts, col, tt))

    def sphere(center, radius, n):
        v = rng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return np.asarray(center) + v * radius

    # suelo nevado que se funde con la nieve del paisaje
    n = 24000
    r = 1.95 * np.sqrt(rng.random(n)); a = rng.random(n) * TAU
    pts = np.stack([r * np.cos(a), np.full(n, BASE - .02), r * np.sin(a)], 1)
    m = np.clip(1 - (r / 1.95) ** 1.6, 0, 1)[:, None]
    lit = np.array((214, 226, 248.)) * rng.uniform(.9, 1.03, (n, 1))
    add(pts, np.array((70, 88, 130.)) * (1 - m) + lit * m, r * 0.3, 2.0, ns=1.0)
    # tronco
    n = 500; a = rng.random(n) * TAU
    add(np.stack([.13 * np.cos(a), BASE + rng.random(n) * .3, .13 * np.sin(a)], 1),
        np.array((105, 66, 38.)) * rng.uniform(.7, 1.1, (n, 1)), 0.2)
    # follaje: crece de abajo hacia arriba
    n = 100000
    h = rng.random(n) ** 0.85; a = rng.random(n) * TAU
    frac = (h * TIERS) % 1.0
    rr = 1 - rng.random(n) ** 3 * 0.8
    r = tree_radius(h) * rr
    pts = np.stack([r * np.cos(a), BASE + h * TREE_H, r * np.sin(a)], 1)
    k = rng.random((n, 1))
    green = np.hstack([14 + 34 * k, 88 + 120 * k, 26 + 50 * k])
    green *= ((0.55 + 0.45 * rr) * (0.85 + 0.3 * frac))[:, None]
    snow = (rng.random(n) < 0.16) & (rr > 0.7) & (frac < 0.35)
    green[snow] = np.array((226, 236, 250.)) * rng.uniform(.8, 1.0, (snow.sum(), 1))
    add(pts, green, 0.4 + h * 2.8 + rng.random(n) * .25, 2.1, cull=tree_radius(h) + .05)
    # regalos
    gifts = [(200, 1.25, (150, 100, 210), (255, 205, 70)), (250, 1.1, (60, 170, 90), (230, 45, 50)),
             (320, 1.35, (230, 45, 50), (255, 205, 70)), (10, 1.25, (60, 100, 230), (230, 45, 50)),
             (80, 1.3, (235, 120, 40), (255, 205, 70)), (140, 1.15, (230, 45, 50), (255, 205, 70))]
    for gi, (deg, dist, color, rib) in enumerate(gifts):
        a = math.radians(deg); sx, sy, sz = .52, .44, .5
        base = np.array([dist * math.cos(a), BASE + sy / 2, dist * math.sin(a)])
        n = 15000
        pts = rng.uniform(-.5, .5, (n, 3)) * np.array([sx, sy, sz])
        face = rng.choice([0, 1, 3, 4, 5], n)      # sin la cara de abajo
        for f in range(6):
            mk = face == f; axis, sign = f // 2, (1 if f % 2 else -1)
            pts[mk, axis] = sign * [sx, sy, sz][axis] / 2
        is_rib = (np.abs(pts[:, 0]) < .05) | (np.abs(pts[:, 2]) < .05)
        col = np.where(is_rib[:, None], np.array(rib, float), np.array(color, float))
        t_g = 5.4 + gi * .25
        add(pts + base, col * rng.uniform(.85, 1.1, (n, 1)),
            t_g + (pts[:, 1] / sy + .5) * .4, 2.1)
        top = base + np.array([0, sy / 2 + .03, 0])
        for sgn in (-1, 1):                                   # moño
            add(sphere(top + np.array([sgn * .08, .02, 0]), .065, 420),
                np.array(rib, float), t_g + .5, 2.2)
    # estrella
    n, cy, star = 2600, BASE + TREE_H + 0.16, []
    while len(star) < n:
        x, y = rng.uniform(-1, 1, 2)
        ang, rad = math.atan2(y, x), math.hypot(x, y)
        d = abs((ang - math.pi / 2 + math.pi / 5) % (TAU / 5) - math.pi / 5)
        if rad <= 1.0 + (0.42 - 1.0) * d / (math.pi / 5):
            star.append((x * .21, cy + y * .21, rng.uniform(-.04, .04)))
    add(star, (255, 218, 90), 7.6, 2.8)
    pos = np.concatenate([p[0] for p in parts])
    col = np.clip(np.concatenate([p[1] for p in parts]), 0, 255)
    t0 = np.concatenate([p[2] for p in parts])
    cull = np.concatenate(culls)
    ns = np.concatenate(nss)

    # luces: dos guirnaldas en espiral + lucecitas "hada" sueltas
    B = {k: [] for k in ("pos", "h", "r", "ci", "ph", "t0", "sp", "ground", "fairy")}

    def push(pos_, h_, r_, ci_, t0_, sp_, ground, fairy):
        n_ = len(pos_)
        B["pos"].append(pos_); B["h"].append(h_); B["r"].append(r_)
        B["ci"].append(ci_); B["t0"].append(t0_); B["sp"].append(sp_)
        B["ph"].append(rng.uniform(0, TAU, n_))
        B["ground"].append(np.full(n_, ground)); B["fairy"].append(np.full(n_, fairy))

    for chain, (n_, turns, off) in enumerate([(170, 5.5, 0.0), (170, 4.2, 1.9)]):
        h = np.linspace(0.07, 0.90, n_)
        ang = h * turns * TAU + off
        r = tree_radius(h) * 1.06
        p = np.stack([r * np.cos(ang), BASE + h * TREE_H, r * np.sin(ang)], 1)
        ci = np.zeros(n_, int) if chain == 0 else np.array([1, 0, 2, 3, 4, 5])[np.arange(n_) % 6]
        push(p, h, r, ci, 3.4 + (h - .07) * 2.2 + chain * .15, rng.uniform(2.0, 3.4, n_), False, False)
    n_ = 130                                                   # sobre el árbol
    h = rng.uniform(0.05, 0.93, n_); a = rng.random(n_) * TAU
    r = tree_radius(h) * rng.uniform(.96, 1.04, n_)
    p = np.stack([r * np.cos(a), BASE + h * TREE_H, r * np.sin(a)], 1)
    push(p, h, r, rng.choice([0, 4], n_), 4.0 + h * 2.0, rng.uniform(4, 9, n_), False, True)
    n_ = 90                                                    # brillos en la nieve
    r = 0.55 + 1.5 * np.sqrt(rng.random(n_)); a = rng.random(n_) * TAU
    p = np.stack([r * np.cos(a), np.full(n_, BASE), r * np.sin(a)], 1)
    push(p, np.zeros(n_), r, np.full(n_, 4), 5.0 + r * .3, rng.uniform(3, 7, n_), True, True)
    bulbs = {k: np.concatenate(v) for k, v in B.items()}

    # adornos (esferas)
    O = []
    hs = list(0.10 + 0.72 * (np.arange(28) + 0.5) / 28)
    pr.shuffle(hs)
    for i in range(28):
        h = hs[i]
        a = i * 2.39996
        r = tree_radius(h) * 0.93
        O.append(dict(pos=(r * math.cos(a), BASE + h * TREE_H - .03, r * math.sin(a)),
                      ci=i % len(BALLS), t0=4.6 + i * .12, ph=pr.uniform(0, TAU),
                      rad=pr.uniform(.072, .1), r=r))
    return pos, col, t0, cull, ns, bulbs, O


# ------------------------------------------------------------------ fondo
def build_sky():
    sky = pygame.Surface((W, H))
    y = np.linspace(0, 1, H) ** 1.3
    top, bot = np.array((4, 6, 26.)), np.array((34, 46, 96.))
    col = top[None, :] * (1 - y[:, None]) + bot[None, :] * y[:, None]
    arr = np.repeat(col[None, :, :], W, axis=0)
    xs, ys = np.arange(W)[:, None], np.arange(H)[None, :]
    d = np.hypot(xs - 110, ys - 105)
    halo = np.exp(-(d / 95) ** 1.4) * 0.55 + np.exp(-(d / 260)) * 0.12
    arr += halo[..., None] * np.array((150, 170, 230.))
    pygame.surfarray.blit_array(sky, np.clip(arr, 0, 255).astype(np.uint8))
    pygame.draw.circle(sky, (238, 241, 252), (110, 105), 30)
    for cx_, cy_, r_ in ((100, 96, 7), (122, 114, 5), (104, 120, 4), (121, 92, 3)):
        pygame.draw.circle(sky, (205, 210, 230), (cx_, cy_), r_)
    r = np.random.default_rng(3)
    stars = []
    for x, y in zip(r.uniform(0, W, 230), r.uniform(0, H * .6, 230)):
        if math.hypot(x - 110, y - 105) < 70:
            continue
        b = int(r.uniform(120, 235))
        sky.set_at((int(x), int(y)), (b, b + 5, 255))
        stars.append((int(x), int(y)))
    return sky, stars[:44]


def build_forest():
    f = pygame.Surface((W, H), pygame.SRCALPHA)
    rr_ = random.Random(5)

    def pines(count, base_y, alto_rng, col, alpha, snowcol):
        for i in range(count):
            x = (i + rr_.uniform(-.4, .4)) * (W / (count - 1))
            alto = rr_.uniform(*alto_rng); ancho = alto * rr_.uniform(.36, .46)
            c = tuple(int(v * rr_.uniform(.88, 1.12)) for v in col) + (alpha,)
            for j in range(5):
                yy = base_y - j * alto * .19
                ww = ancho * (1 - j * .17)
                th = alto * .36
                pygame.draw.polygon(f, c, [(x - ww / 2, yy), (x + ww / 2, yy), (x, yy - th)])
                cw = ww * .5 * .4
                pygame.draw.polygon(f, snowcol + (alpha,),
                                    [(x, yy - th), (x - cw, yy - th * .62), (x + cw, yy - th * .62)])
            pygame.draw.rect(f, (30, 22, 20, alpha), (x - 4, base_y, 8, 10))

    def ground(top_y, c1, c2):
        g = pygame.Surface((W, H), pygame.SRCALPHA)
        xs = np.arange(W)
        top = top_y + 6 * np.sin(xs * .013) + 4 * np.sin(xs * .041 + 1)
        yy = np.arange(H)[None, :]
        k = np.clip((yy - top[:, None]) / (H - top_y), 0, 1)
        rgb = np.array(c1, float) * (1 - k[..., None]) + np.array(c2, float) * k[..., None]
        a3 = pygame.surfarray.pixels3d(g); a3[:] = rgb.astype(np.uint8); del a3
        aa = pygame.surfarray.pixels_alpha(g)
        aa[:] = (np.clip((yy - top[:, None]) * 1.2 + 1, 0, 1) * 255).astype(np.uint8); del aa
        f.blit(g, (0, 0))

    def mist(cy, strength):
        m = pygame.Surface((W, H), pygame.SRCALPHA)
        yy = np.arange(H)[None, :]
        a = np.exp(-((yy - cy) / 70.0) ** 2) * strength
        a = np.repeat(a, W, axis=0)
        a3 = pygame.surfarray.pixels3d(m); a3[:] = np.array((150, 178, 220), np.uint8); del a3
        aa = pygame.surfarray.pixels_alpha(m); aa[:] = a.astype(np.uint8); del aa
        f.blit(m, (0, 0))

    pines(17, 548, (130, 200), (18, 42, 68), 255, (150, 175, 210))
    ground(540, (62, 78, 120), (30, 40, 74))
    mist(545, 120)
    pines(13, 578, (190, 270), (11, 34, 50), 255, (185, 205, 232))
    mist(580, 70)
    pines(9, 612, (250, 340), (7, 24, 34), 255, (205, 220, 242))
    return f


def build_vignette():
    v = pygame.Surface((W, H), pygame.SRCALPHA)
    xs = (np.arange(W)[:, None] - W / 2) / (W / 2)
    ys = (np.arange(H)[None, :] - H / 2) / (H / 2)
    d = np.clip(np.sqrt(xs ** 2 * .8 + ys ** 2) - .55, 0, 1)
    a3 = pygame.surfarray.pixels3d(v); a3[:] = (2, 3, 12); del a3
    aa = pygame.surfarray.pixels_alpha(v); aa[:] = (d ** 1.6 * 190).astype(np.uint8); del aa
    return v


# ------------------------------------------------------------------ música (generada)
def make_music():
    sr = 44100
    beat = 60 / 132
    notes = [(64, 1), (64, 1), (64, 2), (64, 1), (64, 1), (64, 2), (64, 1), (67, 1), (60, 1.5), (62, .5),
             (64, 4), (65, 1), (65, 1), (65, 1.5), (65, .5), (65, 1), (64, 1), (64, 1), (64, .5), (64, .5),
             (62, 1), (62, 1), (64, 1), (62, 1), (67, 4)]
    bass = [(48, 0), (48, 2), (48, 4), (48, 6), (48, 8), (43, 10), (48, 12), (48, 14),
            (41, 16), (41, 18), (48, 20), (48, 22), (43, 24), (43, 26), (48, 28)]
    total = int(sr * (32 * beat + 2.2))
    buf = np.zeros(total)

    def bell(midi, start, tau, amp):
        f = 440 * 2 ** ((midi - 69) / 12)
        n = int(sr * min(tau * 5, 2.2))
        tt = np.arange(n) / sr
        w = (np.sin(TAU * f * tt) + .45 * np.sin(TAU * 2 * f * tt)
             + .2 * np.sin(TAU * 3.01 * f * tt) + .08 * np.sin(TAU * 4.2 * f * tt))
        w *= np.exp(-tt / tau) * np.minimum(tt / 0.004, 1) * amp
        i0 = int(start * sr)
        e = min(total, i0 + n)
        buf[i0:e] += w[:e - i0]

    pos_ = 0.0
    for m, d in notes:
        bell(m + 12, pos_ * beat, 0.55, 0.55)
        pos_ += d
    for m, b in bass:
        bell(m, b * beat, 0.9, 0.30)
    for delay, g in ((0.30, 0.35), (0.62, 0.18)):               # eco suave
        d = int(delay * sr)
        buf[d:] += buf[:-d] * g
    buf /= max(1e-6, np.abs(buf).max()) / 0.55
    st = np.ascontiguousarray(np.stack([buf, buf], 1) * 32767).astype(np.int16)
    return pygame.sndarray.make_sound(st)


# ------------------------------------------------------------------ aplicación
class App:
    def __init__(self):
        pygame.mixer.pre_init(44100, -16, 2, 512)
        pygame.init()
        try:
            self.scr = pygame.display.set_mode((W, H), pygame.SCALED | pygame.RESIZABLE)
        except pygame.error:
            self.scr = pygame.display.set_mode((W, H))
        pygame.display.set_caption("Feliz Navidad, Tatiana")
        self.sky, self.twk = build_sky()
        self.forest = build_forest()
        self.vig = build_vignette()
        self.pos, self.col, self.t0, self.cull, self.ns, self.bulbs, self.orn = build_scene()
        self.f1 = pygame.font.SysFont("georgia", 46, bold=True)
        self.f2 = pygame.font.SysFont("georgia", 24, italic=True)
        self.f3 = pygame.font.SysFont("georgia", 15)
        self.title = self.f1.render("Feliz Navidad, Tatiana", True, (255, 218, 92)).convert_alpha()
        tw, th = self.title.get_size()
        cv = pygame.Surface((tw + 80, th + 80), pygame.SRCALPHA)
        cv.blit(self.title, (40, 40))
        sm = pygame.transform.smoothscale(cv, (cv.get_width() // 7, cv.get_height() // 7))
        self.title_glow = pygame.transform.smoothscale(sm, cv.get_size())
        self.sub = self.f2.render("Mi mejor regalo este año fuiste tú  —  Michel",
                                  True, (255, 255, 255)).convert_alpha()
        self.hint = self.f3.render("R repetir · espacio pausa · arrastra para girar · M música · F pantalla completa",
                                   True, (200, 210, 235)).convert_alpha()
        self.gl_cache, self.ball_cache = {}, {}
        self.hearts = [make_heart(c) for c in ((255, 105, 150), (255, 80, 120), (255, 140, 175))]
        self.heart_glow = make_glow((255, 90, 150), 150, .5, .3, 2.0)
        self.flare = make_flare()
        self.star_glow = make_glow((255, 205, 90), 256, 1.0, .12, 2.0)
        self.ground_glow = self._ground_glow()
        self.orb = make_glow((255, 235, 180), 120, 1.0, .2, 2.0)
        # nieve en pantalla (2 capas)
        self.snow = []
        for far, n in ((True, 240), (False, 130)):
            for _ in range(n):
                self.snow.append([pr.uniform(0, W), pr.uniform(0, H),
                                  pr.uniform(18, 40) if far else pr.uniform(55, 110),
                                  pr.uniform(0, TAU), pr.uniform(.6, 1.6), far,
                                  1 if far else pr.choice([1, 2, 2])])
        self.snow_spr = []
        for s in (3, 5, 9):
            g = make_glow((235, 242, 255), s, 1.0, .5, 1.2)
            self.snow_spr.append(g)
        self.flies = [dict(r=pr.uniform(1.25, 2.3), a=pr.uniform(0, TAU), sp=pr.uniform(.15, .45) * pr.choice([-1, 1]),
                           y=pr.uniform(-.9, 1.5), bob=pr.uniform(0, TAU), c=pr.choice([0, 4, 0])) for _ in range(46)]
        self.shooting = []
        self.particles = []
        self.gift_t = -99.0
        self.gatito_en = None
        self.gatito_proc = None      # proceso del gatito (precargado minimizado)
        self.gatito_esperando = False  # clic hecho, esperando que su ventana exista
        self.gatito_abierto = False
        self.gatito_check = 0.0
        self.luces_en = None
        self.luces_proc = None       # CAT-LIGHTS, tambien precargado minimizado
        self.luces_esperando = False
        self.luces_abierto = False
        self.luces_check = 0.0
        self.luces_intentado = False
        self.gatito_intentado = False
        self.sorpresa = "carta"
        self.carta_proc = None
        self.clock = pygame.time.Clock()
        self.sound, self.muted = None, False
        try:
            mp3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "musica.mp3")
            self.sound = pygame.mixer.Sound(mp3) if os.path.exists(mp3) else make_music()
            self.sound.set_volume(.5)
            self.sound.play(-1, fade_ms=2500)
        except Exception:
            self.sound = None
        self.ang, self.rot_on, self.dragging = 0.0, True, False
        self.reset()

    def reset(self):
        self.t = 0.0
        self.burst_done = False
        self.particles.clear()

    def _ground_glow(self):
        w, h = 760, 280
        x = (np.arange(w)[:, None] - w / 2) / (w / 2)
        y = (np.arange(h)[None, :] - h / 2) / (h / 2)
        d = np.sqrt(x ** 2 + y ** 2)
        i = np.clip(1 - d, 0, 1) ** 2.2
        rgb = i[..., None] * np.array((255, 190, 100.)) * .26
        return pygame.surfarray.make_surface(np.clip(rgb, 0, 255).astype(np.uint8))

    # sprites en caché
    def gl(self, ci, lv, sz):
        key = (ci, lv, sz)
        s = self.gl_cache.get(key)
        if s is None:
            s = make_glow(GL[ci], SZ[sz], 0.12 + 0.88 * lv / 7.0)
            self.gl_cache[key] = s
        return s

    def ball(self, ci, rad):
        key = (ci, rad)
        s = self.ball_cache.get(key)
        if s is None:
            s = make_ball(BALLS[ci], rad)
            self.ball_cache[key] = s
        return s

    def add_blit(self, spr, cx, cy):
        self.scr.blit(spr, (int(cx - spr.get_width() / 2), int(cy - spr.get_height() / 2)),
                      special_flags=pygame.BLEND_RGB_ADD)

    # ------------------------------------------------------------ dibujo
    def draw_aurora(self, t):
        gw, gh = 150, 64
        x = np.linspace(0, 1, gw)[:, None]
        y = np.linspace(0, 1, gh)[None, :]
        center = 0.52 + 0.10 * np.sin(x * 5 + t * .35) + 0.05 * np.sin(x * 11 - t * .5)
        d = y - center
        band = np.exp(-(np.where(d > 0, d / 0.05, d / 0.26)) ** 2)
        streak = 0.62 + 0.38 * np.sin(x * 70 + np.sin(x * 7 + t * .6) * 4 + t * .8)
        amp = 0.5 + 0.5 * np.sin(x * 2.4 + t * .2 + 1.0)
        inten = band * streak * amp
        mix = np.clip(-d / 0.40, 0, 1)
        col = (np.array((60, 255, 150.)) * (1 - mix[..., None]) + np.array((150, 90, 255.)) * mix[..., None])
        rgb = np.clip(inten[..., None] * col * 0.95, 0, 255).astype(np.uint8)
        surf = pygame.surfarray.make_surface(rgb)
        surf = pygame.transform.smoothscale(surf, (W, int(H * .55)))
        self.scr.blit(surf, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    def draw_sky_extras(self, t, dt):
        for i, (x, y) in enumerate(self.twk):
            lv = int((0.5 + 0.5 * math.sin(t * (1.2 + i % 5 * .4) + i)) ** 2 * 7)
            self.add_blit(self.gl(4, lv, 0), x, y)
        if pr.random() < dt / 5.5:
            self.shooting.append([pr.uniform(300, 950), pr.uniform(20, 200), 0.0])
        for s in self.shooting[:]:
            s[2] += dt
            if s[2] > 1.0:
                self.shooting.remove(s); continue
            for i in range(16):
                u = max(0.0, s[2] * 520 - i * 12)
                px, py = s[0] - u * .85, s[1] + u * .45
                lv = int(7 * (1 - i / 16) * (1 - s[2]))
                if lv > 0:
                    self.add_blit(self.gl(4, lv, 0), px, py)

    def draw_snow(self, t, dt, far):
        for s in self.snow:
            if s[5] != far:
                continue
            s[1] += s[2] * dt
            s[0] += math.sin(t * s[4] + s[3]) * 22 * dt + 6 * dt
            if s[1] > H + 5:
                s[1] = -5; s[0] = pr.uniform(0, W)
            if s[0] > W + 5:
                s[0] -= W + 10
            spr = self.snow_spr[s[6] - 1 if not far else 0]
            self.scr.blit(spr, (int(s[0]), int(s[1])), special_flags=pygame.BLEND_RGB_ADD)

    def draw_flies(self, t, back):
        for f in self.flies:
            a = f["a"] + t * f["sp"]
            p = np.array((f["r"] * math.cos(a), BASE + 1.4 + f["y"] * .8 + math.sin(t * .9 + f["bob"]) * .12,
                          f["r"] * math.sin(a)))
            sx, sy, z2, k, z = project(p, self.ang)
            if (z < 0) != back:
                continue
            lv = int((0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * 2.3 + f["bob"] * 3))) * 7)
            self.add_blit(self.gl(f["c"], lv, 1), sx, sy)

    def draw_tree(self, t):
        pos, col, t0 = self.pos, self.col, self.t0
        vis = np.nonzero(t0 <= t)[0]
        if len(vis) == 0:
            return
        sx, sy, z2, k, z = project(pos[vis], self.ang)
        ix, iy = sx.astype(np.int32), sy.astype(np.int32)
        m = (ix >= 0) & (ix < W - 2) & (iy >= 0) & (iy < H - 2)
        m &= z > -0.35 * self.cull[vis]                          # no dibujar la parte oculta
        vi = vis[m]; ix, iy, z2m = ix[m], iy[m], z2[m]
        shade = np.clip(0.45 + 0.55 * (z2m + 2.2) / 4.4, 0.45, 1.0)
        shade = 1 - (1 - shade) * (1 - self.ns[vi])
        age = t - t0[vi]
        fade = np.clip(age * 5, 0, 1)
        boost = np.clip(1 - age / 0.30, 0, 1)[:, None]
        c = col[vi] * (shade * fade)[:, None] + boost * np.array((255, 235, 170.)) * .8
        c = np.clip(c, 0, 255).astype(np.uint32)
        rs, gs, bs, _ = self.scr.get_shifts()
        packed = (c[:, 0] << rs) | (c[:, 1] << gs) | (c[:, 2] << bs)
        order = np.argsort(z2m)
        ix, iy, packed = ix[order], iy[order], packed[order]
        arr = pygame.surfarray.pixels2d(self.scr)
        for dx, dy in OFFS:
            arr[ix + dx, iy + dy] = packed
        del arr

    def draw_lights(self, t):
        B = self.bulbs
        sx, sy, z2, k, z = project(B["pos"], self.ang)
        vis_front = np.clip((z / np.maximum(B["r"], .2) + .25) / .5, 0, 1)
        vis_ground = np.where((z < -0.1) & (B["r"] < 1.4), 0.0, 1.0)
        vis = np.where(B["ground"], vis_ground, vis_front)
        tw = 0.5 + 0.5 * np.sin(t * B["sp"] + B["ph"])
        lvl = 0.30 + 0.70 * np.where(B["fairy"], tw ** 3, tw ** 1.5)
        if t > 9.0:
            wp = ((t - 9.0) * 0.30) % 1.6 - 0.2
            lvl += np.exp(-((B["h"] - wp) / 0.07) ** 2) * 0.9 * (~B["ground"])
        lvl = np.clip(lvl, 0, 1) * np.clip((t - B["t0"]) * 2.0, 0, 1) * vis
        idx = np.nonzero(lvl > 0.04)[0]
        ci, fairy = B["ci"], B["fairy"]
        lv = (lvl * 7).astype(int)
        near = z2 > 0.2
        for i in idx.tolist():
            s = 0 if fairy[i] else (2 if near[i] else 1)
            self.add_blit(self.gl(int(ci[i]), int(lv[i]), s), sx[i], sy[i])

    def draw_ornaments(self, t):
        items = []
        for o in self.orn:
            if t < o["t0"]:
                continue
            sx, sy, z2, k, z = project(np.array(o["pos"]), self.ang)
            if z < -0.04:
                continue
            items.append((z2, o, sx, sy, k))
        items.sort(key=lambda a: a[0])
        for z2, o, sx, sy, k in items:
            u = min(1.0, (t - o["t0"]) / 0.55)
            pop = 1 + 2.2 * (u - 1) ** 3 + 1.2 * (u - 1) ** 2 if u < 1 else 1.0
            rad = max(3, int(o["rad"] * k * max(pop, .05)))
            spr = self.ball(o["ci"], rad)
            sway = math.sin(t * 1.6 + o["ph"]) * 1.2
            self.scr.blit(spr, (int(sx - spr.get_width() / 2 + sway), int(sy - spr.get_height() / 2)))

    def star_screen(self):
        sx, sy, z2, k, z = project(np.array((0, BASE + TREE_H + .16, 0.0)), self.ang)
        return float(sx), float(sy)

    def draw_star(self, t):
        if t < 7.6:
            return
        cx, cy = self.star_screen()
        ramp = min(1.0, (t - 7.6) / 1.0)
        pulse = 1 + 0.12 * math.sin(t * 3.0)
        g = pygame.transform.smoothscale(self.star_glow, (int(260 * pulse), int(260 * pulse)))
        g = g.copy(); v = int(255 * ramp * .85)
        g.fill((v, v, v), special_flags=pygame.BLEND_RGB_MULT)
        self.add_blit(g, cx, cy)
        fl = pygame.transform.rotozoom(self.flare, t * 14, 0.9 + 0.12 * math.sin(t * 2.2))
        fl.fill((v, v, v), special_flags=pygame.BLEND_RGB_MULT)
        self.add_blit(fl, cx, cy)
        fl2 = pygame.transform.rotozoom(self.flare, -t * 9 + 45, 0.55)
        fl2.fill((v, v, v), special_flags=pygame.BLEND_RGB_MULT)
        self.add_blit(fl2, cx, cy)

    def draw_particles(self, t, dt):
        cx, cy = self.star_screen()
        if 4.4 < t < 7.5:
            # chispas doradas mientras se forman las bolas y los regalos
            for _ in range(3):
                self.particles.append([CX + pr.uniform(-260, 260),
                                       pr.uniform(H * .25, H * .88),
                                       pr.uniform(-25, 25), pr.uniform(-45, -10),
                                       pr.uniform(.7, 1.5), 0, pr.choice([0, 4, 3])])
        if t > 7.6 and pr.random() < 0.7:
            for _ in range(2):
                a = pr.uniform(0, TAU); sp = pr.uniform(15, 55)
                self.particles.append([cx, cy, math.cos(a) * sp, math.sin(a) * sp * .6,
                                       pr.uniform(1.4, 2.8), 0, pr.choice([0, 4, 0])])
        if t > 7.6 and not self.burst_done:
            self.burst_done = True
            for _ in range(150):
                a = pr.uniform(0, TAU); sp = pr.uniform(80, 320)
                self.particles.append([cx, cy, math.cos(a) * sp, math.sin(a) * sp,
                                       pr.uniform(.8, 1.8), 0, pr.choice([0, 4, 0, 1, 3])])
        for p in self.particles[:]:
            p[5] += dt
            if p[5] >= p[4]:
                self.particles.remove(p); continue
            p[3] += 90 * dt
            p[2] *= (1 - .8 * dt)
            p[0] += p[2] * dt; p[1] += p[3] * dt
            lv = int((1 - p[5] / p[4]) * 7)
            self.add_blit(self.gl(p[6], lv, 0), p[0], p[1])

    def draw_orb(self, t):
        if 0.35 < t < 3.7:
            h = min(1.0, (t - 0.4) / 2.8)
            sx, sy, z2, k, z = project(np.array((0, BASE + h * TREE_H, 0.0)), self.ang)
            self.add_blit(self.orb, sx, sy)
            for _ in range(2):
                self.add_blit(self.gl(4, 5, 0), sx + pr.uniform(-24, 24), sy + pr.uniform(-24, 24))

    # --- gatito: se precarga minimizado para que al clic ya este listo ---
    def _ruta_gatito(self):
        base = os.path.dirname(os.path.abspath(__file__))
        gatito = os.path.join(base, "BOX-KITTEN", "box_kitten.py")
        if not os.path.exists(gatito):  # respaldo: carpeta en el Escritorio
            gatito = os.path.join(os.path.expanduser("~"), "Desktop",
                                  "Heidi-ASCII-Py", "BOX-KITTEN", "box_kitten.py")
        return gatito if os.path.exists(gatito) else None

    def _lanzar_gatito(self, minimizado):
        if self.gatito_proc is not None and self.gatito_proc.poll() is None:
            return
        gatito = self._ruta_gatito()
        if not gatito:
            return
        kw = {}
        if minimizado and sys.platform == "win32":
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 7  # SW_SHOWMINNOACTIVE: minimizado, sin robar foco
            kw["startupinfo"] = si
        self.gatito_proc = subprocess.Popen(
            [sys.executable, gatito], cwd=os.path.dirname(gatito), **kw)

    def _ventana_gatito(self):
        """HWND de la ventana del gatito en Windows, o None si aun no existe."""
        if self.gatito_proc is None or sys.platform != "win32":
            return None
        try:
            import ctypes
            from ctypes import wintypes
            user32 = ctypes.windll.user32
            pid_buscado = self.gatito_proc.pid
            encontrado = []

            @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            def _cb(hwnd, _):
                pid = wintypes.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if pid.value == pid_buscado and user32.IsWindowVisible(hwnd):
                    encontrado.append(hwnd)
                    return False
                return True

            user32.EnumWindows(_cb, 0)
            return encontrado[0] if encontrado else None
        except Exception:
            return None

    def _minimizar_gatito(self):
        # por si su ventana nace visible pese al arranque minimizado
        hwnd = self._ventana_gatito()
        if hwnd:
            try:
                import ctypes
                user32 = ctypes.windll.user32
                if not user32.IsIconic(hwnd):
                    user32.ShowWindow(hwnd, 6)  # SW_MINIMIZE
            except Exception:
                pass

    def _mostrar_gatito(self):
        """Trae al frente la ventana del gatito si ya existe. True si lo logro."""
        if self.gatito_proc is None:
            return False
        if sys.platform != "win32":
            return True
        hwnd = self._ventana_gatito()
        if not hwnd:
            return False
        try:
            import ctypes
            user32 = ctypes.windll.user32
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            user32.SetForegroundWindow(hwnd)
            return True
        except Exception:
            return False

    def _cerrar_gatito_precargado(self):
        # si nunca se abrio, no dejar el proceso minimizado corriendo solo
        if (self.gatito_proc is not None and not self.gatito_abierto
                and self.gatito_proc.poll() is None):
            self.gatito_proc.terminate()

    # --- gatito con luces (caja azul): misma precarga, sin tocar su codigo ---
    def _ruta_luces(self):
        base = os.path.dirname(os.path.abspath(__file__))
        luces = os.path.join(base, "CAT-LIGHTS", "cat_lights.py")
        if not os.path.exists(luces):  # respaldo: carpeta en el Escritorio
            luces = os.path.join(os.path.expanduser("~"), "Desktop",
                                 "Heidi-ASCII-Py", "CAT-LIGHTS", "cat_lights.py")
        return luces if os.path.exists(luces) else None

    def _lanzar_luces(self, minimizado):
        if self.luces_proc is not None and self.luces_proc.poll() is None:
            return
        luces = self._ruta_luces()
        if not luces:
            print("Falta la carpeta CAT-LIGHTS junto a arbol_tatiana.py")
            return
        kw = {}
        if minimizado and sys.platform == "win32":
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 7  # SW_SHOWMINNOACTIVE
            kw["startupinfo"] = si
        self.luces_proc = subprocess.Popen(
            [sys.executable, luces], cwd=os.path.dirname(luces), **kw)

    def _ventana_de(self, proc):
        if proc is None or sys.platform != "win32":
            return None
        try:
            import ctypes
            from ctypes import wintypes
            user32 = ctypes.windll.user32
            encontrado = []

            @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            def _cb(hwnd, _):
                pid = wintypes.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if pid.value == proc.pid and user32.IsWindowVisible(hwnd):
                    encontrado.append(hwnd)
                    return False
                return True

            user32.EnumWindows(_cb, 0)
            return encontrado[0] if encontrado else None
        except Exception:
            return None

    def _minimizar_luces(self):
        hwnd = self._ventana_de(self.luces_proc)
        if hwnd:
            try:
                import ctypes
                user32 = ctypes.windll.user32
                if not user32.IsIconic(hwnd):
                    user32.ShowWindow(hwnd, 6)  # SW_MINIMIZE
            except Exception:
                pass

    def _mostrar_luces(self):
        if self.luces_proc is None:
            return False
        if sys.platform != "win32":
            return True
        hwnd = self._ventana_de(self.luces_proc)
        if not hwnd:
            return False
        try:
            import ctypes
            user32 = ctypes.windll.user32
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            user32.SetForegroundWindow(hwnd)
            return True
        except Exception:
            return False

    def _cerrar_luces_precargado(self):
        if (self.luces_proc is not None and not self.luces_abierto
                and self.luces_proc.poll() is None):
            self.luces_proc.terminate()

    def _tarjeta_espera(self, t):
        card = pygame.Surface((380, 190), pygame.SRCALPHA)
        pygame.draw.rect(card, (30, 18, 48, 225), card.get_rect(), border_radius=18)
        pygame.draw.rect(card, (255, 140, 180, 255), card.get_rect(), 3, border_radius=18)
        for i in range(3):
            hs = pygame.transform.smoothscale(self.hearts[i % 3], (46, 46))
            salto = int(10 * abs(math.sin(t * 3.2 + i * 0.9)))
            card.blit(hs, hs.get_rect(center=(140 + i * 50, 62 - salto)))
        puntos = "." * (1 + int(t * 2) % 3)
        txt = self.f2.render("Abriendo tu sorpresa" + puntos, True, (255, 218, 235))
        card.blit(txt, txt.get_rect(center=(190, 132)))
        self.scr.blit(card, card.get_rect(center=(W // 2, H // 2)))

    def draw_message(self, t):
        t0 = 8.4
        if t < t0:
            return
        frase = "Feliz Navidad mi amor \u2665"
        rev = min(1.0, (t - t0) / 2.4)
        n = max(1, int(len(frase) * rev))
        radio = 330
        for i, ch in enumerate(frase[:n]):
            frac = i / max(1, len(frase) - 1)
            a = math.pi * (0.92 - 0.84 * frac) + 0.10 * math.sin(self.ang)
            x = W // 2 + radio * math.cos(a) * (0.75 + 0.25 * abs(math.cos(self.ang)))
            y = 205 - radio * 0.52 * math.sin(a)
            if ch == "\u2665":
                letra = pygame.transform.smoothscale(self.hearts[0], (44, 44))
            else:
                letra = self.f1.render(ch, True, (255, 218, 92))
            letra = pygame.transform.rotate(letra, math.degrees(a) - 90)
            self.scr.blit(letra, letra.get_rect(center=(int(x), int(y))))
        # sorpresa del regalo abierto
        gt = t - self.gift_t
        if 0 < gt < 4.5:
            a = min(1.0, gt / .5) * min(1.0, (4.5 - gt) / 1.0)
            sorpresa = self.f1.render("Te amo, Tatiana", True, (255, 140, 180))
            sorpresa.set_alpha(int(255 * a))
            esc = 1 + .25 * math.exp(-gt * 3) * math.cos(gt * 10)
            sorpresa = pygame.transform.rotozoom(sorpresa, 0, esc)
            self.scr.blit(sorpresa, sorpresa.get_rect(center=(W // 2, H // 2)))
        # precarga: apenas el arbol termina de armarse, el gatito arranca
        # minimizado y hace su carga lenta en segundo plano, sin tocar su codigo
        if (t >= 9.0 and self.gatito_proc is None and not self.gatito_abierto
                and not self.gatito_intentado):
            self.gatito_intentado = True
            self._lanzar_gatito(minimizado=True)
        if (self.gatito_proc is not None and not self.gatito_abierto
                and not self.gatito_esperando and t - self.gatito_check > 0.5):
            self.gatito_check = t
            self._minimizar_gatito()
        if self.gatito_en is not None and t >= self.gatito_en:
            self.gatito_en = None
            self._lanzar_gatito(minimizado=False)
            self.gatito_esperando = True
        if self.gatito_esperando:
            if self.gatito_proc is None or self.gatito_proc.poll() is not None:
                self.gatito_esperando = False
            elif self._mostrar_gatito():
                self.gatito_esperando = False
                self.gatito_abierto = True
            else:
                self._tarjeta_espera(t)
        # el de luces precarga despues (t=15) para no cargar los dos a la vez
        if (t >= 15.0 and self.luces_proc is None and not self.luces_abierto
                and not self.luces_intentado):
            self.luces_intentado = True
            self._lanzar_luces(minimizado=True)
        if (self.luces_proc is not None and not self.luces_abierto
                and not self.luces_esperando and t - self.luces_check > 0.5):
            self.luces_check = t
            self._minimizar_luces()
        if self.luces_en is not None and t >= self.luces_en:
            self.luces_en = None
            self._lanzar_luces(minimizado=False)
            self.luces_esperando = True
        if self.luces_esperando:
            if self.luces_proc is None or self.luces_proc.poll() is not None:
                self.luces_esperando = False
            elif self._mostrar_luces():
                self.luces_esperando = False
                self.luces_abierto = True
            elif not self.gatito_esperando:
                self._tarjeta_espera(t)
        if self.sorpresa == "carta" and 1.2 < gt < 9.0:
            a = min(1.0, (gt - 1.2) / .8) * min(1.0, (9.0 - gt) / 1.0)
            card = pygame.Surface((380, 450), pygame.SRCALPHA)
            pygame.draw.rect(card, (255, 248, 238, int(228 * a)), card.get_rect(), border_radius=18)
            pygame.draw.rect(card, (212, 160, 60, int(255 * a)), card.get_rect(), 3, border_radius=18)
            # sobre que se abre arriba de la tarjeta
            abre = min(1.0, max(0.0, (gt - 1.4) / 1.0))
            pygame.draw.polygon(card, (245, 220, 190, int(255 * a)),
                                [(60, 70), (320, 70), (190, 70 + int(70 * (1 - abre)) - int(45 * abre))])
            pygame.draw.rect(card, (238, 205, 170, int(255 * a)), (60, 70, 260, 90), border_radius=8)
            cxr, cyr = 190, 215
            crece = min(1.0, max(0.0, (gt - 2.2) / 2.4))
            # tallo que crece con curva
            puntos = [(cxr + int(16 * math.sin(i / 9)), cyr + 60 + i) for i in range(int(105 * crece))]
            if len(puntos) > 1:
                pygame.draw.lines(card, (40, 130, 60, int(255 * a)), False, puntos, 6)
            pygame.draw.ellipse(card, (50, 150, 70, int(255 * a)), (cxr + 4, cyr + 118, 58, 24))
            pygame.draw.ellipse(card, (60, 165, 80, int(255 * a)), (cxr - 62, cyr + 140, 58, 24))
            # rosa: petalos en espiral que se abren girando
            giro_r = gt * 0.7
            for i in range(int(140 * crece)):
                ang2 = i * 2.399 + giro_r
                rr = 2 + i * 0.42
                x = cxr + rr * math.cos(ang2); y = cyr + rr * math.sin(ang2) * .8
                tono = 150 + int(90 * (i / 140))
                pygame.draw.circle(card, (tono, 30, 65, int(255 * a)), (int(x), int(y)), 8)
            pygame.draw.circle(card, (255, 120, 150, int(255 * a)), (cxr, cyr), 10)
            # chispas doradas alrededor
            for i in range(18):
                ang3 = i * 2.4 + gt * 1.6
                rr = 78 + 14 * math.sin(gt * 3 + i)
                x = cxr + rr * math.cos(ang3); y = cyr + rr * .8 * math.sin(ang3)
                pygame.draw.circle(card, (255, 205, 80, int(220 * a)), (int(x), int(y)), 3)
            # texto que se escribe letra a letra
            texto = "Para Tatiana"
            n = max(0, int(len(texto) * min(1.0, max(0.0, (gt - 4.2) / 1.6))))
            if n:
                txt = self.f1.render(texto[:n], True, (170, 40, 80)); txt.set_alpha(int(255 * a))
                card.blit(txt, txt.get_rect(center=(190, 392)))
            if gt > 5.8:
                firma = self.f2.render("\u2014 Michel", True, (120, 90, 60)); firma.set_alpha(int(255 * a))
                card.blit(firma, firma.get_rect(center=(190, 425)))
            self.scr.blit(card, card.get_rect(center=(W // 2, H // 2 + 20)))
        # corazones
        ts = t - t0
        for i in range(16):
            prog = (ts * 28 + i * 47) % 430
            life = prog / 430
            al = min(1.0, life / .1) * min(1.0, (1 - life) / .3) * max(0.0, min(1.0, (ts - i * .2) / .5))
            if al <= 0.02:
                continue
            hx = W // 2 + int(330 * math.sin(i * 2.4 + ts * .7))
            hy = int(H - 190 - prog)
            size = int((0.55 + 0.5 * ((i * 37) % 10) / 10) * 40 * (1 + .09 * math.sin(t * 6 + i)))
            hs = pygame.transform.smoothscale(self.hearts[i % 3], (size, size))
            hs.set_alpha(int(235 * al))
            gs = pygame.transform.smoothscale(self.heart_glow, (size * 3, size * 3))
            v = int(180 * al)
            gs = gs.copy(); gs.fill((v, v, v), special_flags=pygame.BLEND_RGB_MULT)
            self.add_blit(gs, hx, hy)
            self.scr.blit(hs, (hx - size // 2, hy - size // 2))

    # ------------------------------------------------------------ frame
    def step(self, dt):
        dt = min(dt, 0.05)
        self.t += dt
        t = self.t
        if self.rot_on and not self.dragging and not (0 < t - self.gift_t < 9.0):
            self.ang += dt * 0.5
        scr = self.scr
        scr.blit(self.sky, (0, 0))
        self.draw_aurora(t)
        self.draw_sky_extras(t, dt)
        scr.blit(self.forest, (0, 0))
        self.draw_snow(t, dt, True)
        self.draw_flies(t, True)
        self.draw_tree(t)
        if t > 3.5:                                             # resplandor sobre la nieve
            gx, gy, _, k, _ = project(np.array((0, BASE, 0.0)), self.ang)
            g = self.ground_glow.copy(); v = int(255 * min(1, (t - 3.5) / 2.0) * (0.85 + .15 * math.sin(t * 2)))
            g.fill((v, v, v), special_flags=pygame.BLEND_RGB_MULT)
            self.add_blit(g, gx, gy)
        self.draw_ornaments(t)
        self.draw_lights(t)
        self.draw_orb(t)
        self.draw_star(t)
        if 7.6 < t < 8.0:                                       # destello al poner la estrella
            v = int(70 * (1 - (t - 7.6) / .4))
            scr.fill((v, v, int(v * .8)), special_flags=pygame.BLEND_RGB_ADD)
        self.draw_flies(t, False)
        self.draw_particles(t, dt)
        self.draw_snow(t, dt, False)
        scr.blit(self.vig, (0, 0))
        self.draw_message(t)
        if t < 8:
            a = max(0.0, min(1.0, t / 1.0, (7.5 - t) / 1.5))
            if a > 0:
                h = self.hint.copy(); h.set_alpha(int(150 * a))
                scr.blit(h, (16, 14))

    def abrir_carta(self):
        # Lanza la animación letter (sobre que se abre y crece una rosa)
        # del repo Ascii-3D-Python, que debe estar junto a este archivo.
        # No se importa: ese script corre solo al importarlo, por eso va
        # como proceso aparte. Si ya está abierta, no abre otra.
        if self.carta_proc is not None and self.carta_proc.poll() is None:
            return
        carpeta = os.path.dirname(os.path.abspath(__file__))
        carta = os.path.join(carpeta, "Ascii-3D-Python", "letter", "Nzsqh.py")
        if not os.path.exists(carta):
            print("Falta la carpeta Ascii-3D-Python junto a este archivo.")
            print("Clónala con: git clone --depth 1 "
                  "https://github.com/Nzsqh/Ascii-3D-Python")
            return
        self.carta_proc = subprocess.Popen(
            [sys.executable, carta], cwd=os.path.dirname(carta))

    def run(self):
        while True:
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    self._cerrar_gatito_precargado()
                    self._cerrar_luces_precargado()
                    return
                if e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_r:
                        self.reset()
                    elif e.key == pygame.K_SPACE:
                        self.rot_on = not self.rot_on
                    elif e.key == pygame.K_f:
                        pygame.display.toggle_fullscreen()
                    elif e.key == pygame.K_m and self.sound:
                        self.muted = not self.muted
                        self.sound.set_volume(0 if self.muted else .5)
                elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                    self.dragging = True
                    # la sorpresa depende del COLOR de la caja tocada
                    cajas = [(200, 1.25, "carta"), (250, 1.1, "corazones"),
                             (320, 1.35, "corazones"), (10, 1.25, "luces"),
                             (80, 1.3, "gatito"), (140, 1.15, "corazones")]
                    mejor, dist_min = None, 130
                    for deg, dist, nombre in cajas:
                        a = math.radians(deg)
                        centro = np.array([dist * math.cos(a), BASE + .22, dist * math.sin(a)])
                        sx, sy, z2, k, z = project(centro, self.ang)
                        d = math.hypot(e.pos[0] - sx, e.pos[1] - sy)
                        if z > -0.2 and d < dist_min:
                            mejor, dist_min = nombre, d
                    if mejor:
                        self.gift_t = self.t
                        if mejor == "carta":
                            self.sorpresa = "carta"
                        elif mejor == "gatito":
                            self.sorpresa = "gatito"
                            self.gatito_en = self.t + 0.1
                        elif mejor == "luces":
                            self.sorpresa = "luces"
                            self.luces_en = self.t + 0.1
                        for _ in range(180):
                            a = pr.uniform(0, TAU); sp = pr.uniform(60, 340)
                            self.particles.append([e.pos[0], e.pos[1],
                                                   math.cos(a) * sp, math.sin(a) * sp - 160,
                                                   pr.uniform(.9, 2.0), 0,
                                                   pr.choice([0, 1, 3, 4])])
                elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                    self.dragging = False
                elif e.type == pygame.MOUSEMOTION and self.dragging:
                    self.ang += e.rel[0] * 0.01
            self.step(self.clock.tick(60) / 1000)
            pygame.display.flip()


def main():
    App().run()
    pygame.quit()


if __name__ == "__main__":
    main()
