"""
Arbolito navideno para Tatiana, como el video:
bosque de noche, el arbol se arma por etapas y al final gira en 3D.

    py -m pip install pygame numpy
    py arbol_tatiana.py

Controles:  R = repetir el armado   ESC = salir
"""
import math
import time

import numpy as np
import pygame

W, H = 1000, 850
rng = np.random.default_rng(7)
BASE, TREE_H, TREE_R, TIERS = -1.35, 2.9, 1.05, 6
CAM, FOCAL, TILT = 9.0, 1500.0, 0.22

P = []  # (x, y, z, color, t_aparece, tamano)


def add(pts, color, t0, size=2.0):
    pts = np.asarray(pts, float).reshape(-1, 3)
    n = len(pts)
    col = np.broadcast_to(np.asarray(color, float), (n, 3)).copy()
    tt = np.broadcast_to(np.asarray(t0, float), (n,)).copy()
    P.append((pts, col, tt, np.full(n, size)))


def tree_radius(h):
    frac = (h * TIERS) % 1.0
    return TREE_R * (1 - h) * (0.62 + 0.38 * (1 - frac))


def sphere(center, radius, n):
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return np.asarray(center) + v * radius


def build_scene():
    # suelo nevado
    n = 14000
    r = 1.9 * np.sqrt(rng.random(n)); a = rng.random(n) * 2 * np.pi
    pts = np.stack([r * np.cos(a), np.full(n, BASE - .02), r * np.sin(a)], 1)
    shade = 120 + rng.random((n, 1)) * 60
    add(pts, np.hstack([shade * .85, shade * .93, shade]), r * 0.3, 1.7)
    # tronco
    n = 400; a = rng.random(n) * 2 * np.pi
    add(np.stack([.13 * np.cos(a), BASE + rng.random(n) * .3, .13 * np.sin(a)], 1),
        (110, 70, 40), 0.2)
    # follaje denso, crece de abajo hacia arriba
    n = 70000
    h = rng.random(n) ** 0.85; a = rng.random(n) * 2 * np.pi
    r = tree_radius(h) * (1 - rng.random(n) ** 3 * 0.8)
    pts = np.stack([r * np.cos(a), BASE + h * TREE_H, r * np.sin(a)], 1)
    k = rng.random((n, 1))
    add(pts, np.hstack([12 + 30 * k, 85 + 110 * k, 25 + 45 * k]),
        0.4 + h * 2.8 + rng.random(n) * .25, 2.1)
    # luces doradas en espiral
    n = 4200
    h = np.sort(rng.uniform(0.07, 0.90, n)); ang = h * 5.5 * 2 * np.pi
    r = tree_radius(h) * 1.05
    pts = np.stack([r * np.cos(ang), BASE + h * TREE_H, r * np.sin(ang)], 1)
    add(pts, np.array((255, 205, 95)) * rng.uniform(.9, 1.2, (n, 1)),
        3.4 + (h - .07) * 2.2, 3.6)
    # esferas rojas, doradas y plateadas, pegadas al follaje
    cols = [(230, 45, 50), (255, 205, 70), (225, 230, 240)]
    for i in range(26):
        h, a = rng.uniform(0.08, 0.85), rng.uniform(0, 2 * np.pi)
        r = tree_radius(h) * 0.92
        c = (r * math.cos(a), BASE + h * TREE_H - .03, r * math.sin(a))
        add(sphere(c, .085, 650), cols[i % 3], 4.6 + i * .12, 2.6)
    # regalos al pie
    gifts = [(200, 1.25, (150, 100, 210), (255, 205, 70)), (250, 1.1, (60, 170, 90), (230, 45, 50)),
             (320, 1.35, (230, 45, 50), (255, 205, 70)), (10, 1.25, (60, 100, 230), (230, 45, 50)),
             (80, 1.3, (235, 120, 40), (255, 205, 70)), (140, 1.15, (230, 45, 50), (255, 205, 70))]
    for gi, (deg, dist, color, rib) in enumerate(gifts):
        a = math.radians(deg); sx, sy, sz = .52, .44, .5
        base = np.array([dist * math.cos(a), BASE + sy / 2, dist * math.sin(a)])
        n = 5200
        pts = rng.uniform(-.5, .5, (n, 3)) * np.array([sx, sy, sz])
        face = rng.integers(0, 6, n)
        for f in range(6):
            m = face == f; axis, sign = f // 2, (1 if f % 2 else -1)
            pts[m, axis] = sign * [sx, sy, sz][axis] / 2
        is_rib = (np.abs(pts[:, 0]) < .05) | (np.abs(pts[:, 2]) < .05)
        col = np.where(is_rib[:, None], np.array(rib, float), np.array(color, float))
        add(pts + base, col * rng.uniform(.85, 1.1, (n, 1)),
            5.4 + gi * .25 + (pts[:, 1] / sy + .5) * .4, 2.1)
    # estrella dorada al final
    n, cy, star = 2200, BASE + TREE_H + 0.16, []
    while len(star) < n:
        x, y = rng.uniform(-1, 1, 2)
        ang, rad = math.atan2(y, x), math.hypot(x, y)
        d = abs((ang - math.pi / 2 + math.pi / 5) % (2 * math.pi / 5) - math.pi / 5)
        if rad <= 1.0 + (0.42 - 1.0) * d / (math.pi / 5):
            star.append((x * .21, cy + y * .21, rng.uniform(-.04, .04)))
    add(star, (255, 215, 80), 7.6, 2.8)
    pos = np.concatenate([p[0] for p in P])
    col = np.clip(np.concatenate([p[1] for p in P]), 0, 255)
    t0 = np.concatenate([p[2] for p in P])
    siz = np.concatenate([p[3] for p in P])
    return pos, col, t0, siz


def draw_background(scr):
    for y in range(H):
        k = y / H
        pygame.draw.line(scr, (8 + 14 * k, 10 + 18 * k, 38 + 26 * k), (0, y), (W, y))
    pygame.draw.circle(scr, (235, 238, 250), (110, 105), 26)          # luna
    pygame.draw.circle(scr, (200, 205, 225), (100, 96), 6)
    r = np.random.default_rng(3)                                        # estrellas
    for x, y in zip(r.uniform(0, W, 160), r.uniform(0, H * .55, 160)):
        scr.set_at((int(x), int(y)), (220, 228, 255))
    for i in range(15):                                                # bosque de pinos
        x = i * (W / 14) + (30 if i % 2 else -10)
        alto = 300 + (i * 67) % 190
        ancho = 95 + (i * 41) % 55
        col = (10, 32, 40) if i % 2 else (14, 44, 52)
        for j in range(4):
            yy = H - 60 - j * alto * .22
            ww = ancho * (1 - j * .2)
            pygame.draw.polygon(scr, col, [(x - ww / 2, yy), (x + ww / 2, yy),
                                           (x, yy - alto * .42)])


def main():
    pygame.init()
    scr = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Feliz Navidad, Tatiana")
    bg = pygame.Surface((W, H)); draw_background(bg)
    pos, col, t0, siz = build_scene()
    snow = np.stack([rng.uniform(-3.4, 3.4, 380), rng.uniform(BASE, 2.6, 380),
                     rng.uniform(-3.4, 3.4, 380)], 1)
    fall = rng.uniform(.25, .7, 380)
    f1 = pygame.font.SysFont("georgia", 46, bold=True)
    f2 = pygame.font.SysFont("georgia", 24)
    clock = pygame.time.Clock()
    start = time.time()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                start = time.time()
        dt = clock.tick(60) / 1000
        t = time.time() - start
        ang = t * 0.5
        scr.blit(bg, (0, 0))
        vis = np.nonzero(t0 <= t)[0]
        p = pos[vis]
        ca, sa = math.cos(ang), math.sin(ang)
        x = p[:, 0] * ca + p[:, 2] * sa
        z = -p[:, 0] * sa + p[:, 2] * ca
        ct, st = math.cos(TILT), math.sin(TILT)
        y = p[:, 1] * ct - z * st
        z2 = p[:, 1] * st + z * ct
        k = FOCAL / (CAM - z2)
        sx = (W / 2 + x * k).astype(int)
        sy = (H / 2 - 30 - y * k).astype(int)
        shade = np.clip(0.45 + 0.55 * (z2 + 2.2) / 4.4, 0.45, 1.0)
        cols = (col[vis] * shade[:, None]).astype(int)
        order = np.argsort(z2)
        for i in order:
            if 0 <= sx[i] < W and 0 <= sy[i] < H:
                pygame.draw.circle(scr, tuple(cols[i]), (sx[i], sy[i]),
                                   max(1, int(siz[vis[i]] * k[i] / 260)))
        snow[:, 1] -= fall * dt
        snow[snow[:, 1] < BASE, 1] = 2.6
        for s in snow:
            xx = s[0] * ca + s[2] * sa; zz = -s[0] * sa + s[2] * ca
            yy = s[1] * ct - zz * st; zz2 = s[1] * st + zz * ct
            kk = FOCAL / (CAM - zz2)
            pygame.draw.circle(scr, (240, 244, 255),
                               (int(W / 2 + xx * kk), int(H / 2 - 30 - yy * kk)), 2)
        if t > 8.4:
            for i in range(14):
                hx = W // 2 + int(330 * math.sin(i * 2.4 + t * .7))
                hy = int(H - 190 - ((t * 28 + i * 47) % 430))
                pygame.draw.circle(scr, (255, 105, 150), (hx - 6, hy), 7)
                pygame.draw.circle(scr, (255, 105, 150), (hx + 6, hy), 7)
                pygame.draw.polygon(scr, (255, 105, 150),
                                    [(hx - 12, hy + 3), (hx + 12, hy + 3), (hx, hy + 20)])
            m1 = f1.render("Feliz Navidad, Tatiana", True, (255, 215, 80))
            m2 = f2.render("Mi mejor regalo este año fuiste tú  —  Michel", True, (255, 255, 255))
            # la frase arriba, girando junto al arbol
            giro = math.sin(ang) * 14
            escala = 0.92 + 0.08 * math.cos(ang)
            m1r = pygame.transform.rotozoom(m1, giro, escala)
            scr.blit(m1r, m1r.get_rect(center=(W // 2 + int(36 * math.sin(ang)), 58)))
            scr.blit(m2, m2.get_rect(center=(W // 2, H - 36)))
        pygame.display.flip()


if __name__ == "__main__":
    main()
