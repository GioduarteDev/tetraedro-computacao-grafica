#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
✿ tetraedro.exe ♡  —  versão "kawaii girly tech" do trabalho de computação gráfica.

Saída: tetraedro_kawaii.mp4  (800x640, 30 fps, 15 s, H.264)

Dependências: numpy, Pillow e o executável ffmpeg no PATH.
    pip install numpy pillow
    python3 tetraedro_kawaii.py

Requisitos do trabalho (todos mantidos)
---------------------------------------
1. normal_unitario(p1, p2, p3): normal unitária com fail-safe (pontos colineares -> None).
2. x horizontal, y vertical, z profundidade; câmera em perspectiva.
3. Tetraedro (0,0,0), (1,0,0), (0,1,0), (0,0,1).
4. Uma cor por face (rosa, lilás, menta, pêssego).
5. Luz na direção (1, 0, 0), da esquerda para a direita.
6. 15 s, 800x640, 30 fps, mp4.
7. Uma volta completa em torno dos eixos x (0-5 s), y (5-10 s) e z (10-15 s),
   os eixos coordenados de verdade (passam pela origem).
8. Luz refletida = Lambert + especular Blinn-Phong + glitter, TODOS calculados
   com a normal da função do item 1.
9. Enquadramento automático: o objeto cabe inteiro em todos os quadros.
Bônus: iniciais G, I, O (e GIO) nas faces + glitter que cintila conforme a normal.

Extras visuais (não alteram o cálculo de iluminação)
----------------------------------------------------
* janela retrô "tetraedro.exe ♡" sobre uma "área de trabalho" xadrez pastel;
* sol emitindo os raios de luz em +x;
* eixos x, y, z em neon, com o eixo da rotação atual pulsando;
* rastro de brilhinhos seguindo os vértices;
* arestas brilhantes e aura rosada;
* faixas de abertura e encerramento (sobrepostas, sem mudar a duração das rotações).
"""

import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# --------------------------------------------------------------------------
# Parâmetros
# --------------------------------------------------------------------------
LARGURA, ALTURA = 800, 640
FPS = 30
DURACAO = 15.0
SSAA = 2
SAIDA = "tetraedro_kawaii.mp4"

NOME = "Gio"                           # aparece na faixa de abertura
TEXTOS_FACES = ["G", "I", "O", "GIO"]  # iniciais em cada face (bônus de não-uniformidade)

DIST_CAMERA = 4.0
DIR_CAMERA = np.array([-0.55, 0.40, 1.0])     # frente, um pouco à esquerda e acima
# área livre para o objeto (esquerda, direita, topo, base) em pixels
MARGENS = (190, 40, 112, 92)

DIR_LUZ = np.array([1.0, 0.0, 0.0])           # raios na direção +x
KA, KD, KS, BRILHO_ESPEC = 0.34, 0.66, 0.55, 14.0
KG, BRILHO_GLITTER = 1.3, 70.0                # glitter (especular de micro-facetas)
COR_ESPEC = np.array([1.0, 0.93, 0.97])

EIXO_POS, EIXO_NEG = 1.15, 0.35               # comprimento dos eixos neon desenhados

VERTICES = np.array([[0.0, 0.0, 0.0],
                     [1.0, 0.0, 0.0],
                     [0.0, 1.0, 0.0],
                     [0.0, 0.0, 1.0]])
FACES = [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)]   # anti-horárias vistas de fora
CORES_FACES = np.array([[1.00, 0.55, 0.75],   # rosa
                        [0.74, 0.60, 1.00],   # lilás
                        [0.50, 0.92, 0.80],   # menta
                        [1.00, 0.74, 0.55]])  # pêssego

ROSA = (232, 62, 140)
ROXO = (120, 70, 190)
CORES_EIXOS = {"x": (255, 95, 170), "y": (160, 120, 255), "z": (60, 205, 170)}

FONTE_BOLD = "DejaVuSans-Bold.ttf"
_cache_fontes = {}


def fonte(tam):
    tam = int(tam)
    if tam not in _cache_fontes:
        try:
            _cache_fontes[tam] = ImageFont.truetype(FONTE_BOLD, tam)
        except OSError:
            _cache_fontes[tam] = ImageFont.load_default(size=tam)
    return _cache_fontes[tam]


# --------------------------------------------------------------------------
# 1. Vetor normal unitário com fail-safe
# --------------------------------------------------------------------------
def normal_unitario(p1, p2, p3, tol=1e-9):
    """Normal unitária do triângulo (p1, p2, p3): n = (p2-p1) x (p3-p1) / |...|.

    Fail-safe: se os pontos forem colineares ou coincidentes (definem uma reta
    ou um ponto), não há normal; a função retorna None em vez de gerar NaN.
    O teste é relativo (|a x b| <= tol*|a|*|b|), independente da escala.
    """
    p1, p2, p3 = (np.asarray(p, dtype=np.float64) for p in (p1, p2, p3))
    a, b = p2 - p1, p3 - p1
    n = np.cross(a, b)
    norma_n = np.linalg.norm(n)
    escala = np.linalg.norm(a) * np.linalg.norm(b)
    if escala == 0.0 or norma_n <= tol * escala:
        return None
    return n / norma_n


# --------------------------------------------------------------------------
# Rotação, câmera e projeção
# --------------------------------------------------------------------------
def matriz_rotacao(eixo, ang):
    c, s = np.cos(ang), np.sin(ang)
    if eixo == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if eixo == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def pose(t):
    k = min(int(t // 5.0), 2)
    return "xyz"[k], 2.0 * np.pi * (t - 5.0 * k) / 5.0


def vertices_no_instante(t):
    """Rotação em torno dos eixos x, y, z de verdade (retas pela origem)."""
    eixo, ang = pose(t)
    return VERTICES @ matriz_rotacao(eixo, ang).T, eixo, ang


ALVO = np.array([0.0, 0.0, 0.0])
ENQ = {}


def base_camera():
    dcam = DIR_CAMERA / np.linalg.norm(DIR_CAMERA)
    camera = ALVO + DIST_CAMERA * dcam
    frente = -dcam
    direita = np.cross(frente, [0.0, 1.0, 0.0]); direita /= np.linalg.norm(direita)
    cima = np.cross(direita, frente)
    return camera, frente, direita, cima


def projetar(P, escala=1.0):
    """Projeta pontos 3D (N,3) para pixels; escala=SSAA para a imagem supersampled."""
    camera, frente, direita, cima = base_camera()
    rel = np.atleast_2d(P) - camera
    w = rel @ frente
    f = ENQ["f"] * escala
    return (ENQ["cx"] * escala + f * (rel @ direita) / w,
            ENQ["cy"] * escala - f * (rel @ cima) / w, w)


def pontas_eixos():
    pts = []
    for k in range(3):
        e = np.zeros(3); e[k] = 1.0
        pts += [EIXO_POS * e, -EIXO_NEG * e]
    return np.array(pts)


def ajustar_enquadramento():
    """Escolhe focal e centro para que o objeto (em TODAS as posições) e os eixos
    caibam inteiros na área livre da tela."""
    camera, frente, direita, cima = base_camera()
    pts = [pontas_eixos()]
    for k in range(int(round(DURACAO * FPS)) * 4):
        pts.append(vertices_no_instante(k / (FPS * 4))[0])
    rel = np.vstack(pts) - camera
    w = rel @ frente
    xs, ys = (rel @ direita) / w, (rel @ cima) / w
    esq, dir_, topo, base = MARGENS
    lu, au = LARGURA - esq - dir_, ALTURA - topo - base
    f = min(lu / np.ptp(xs), au / np.ptp(ys))
    ENQ.update(f=f, cx=esq + lu / 2 - f * (xs.min() + xs.max()) / 2,
               cy=topo + au / 2 + f * (ys.min() + ys.max()) / 2)
    print(f"enquadramento: focal = {f:.0f} px, centro = ({ENQ['cx']:.0f}, {ENQ['cy']:.0f})")


# --------------------------------------------------------------------------
# Texturas: cor pastel lisa + iniciais + glitter
# --------------------------------------------------------------------------
def criar_textura(cor, texto, semente, tam=512):
    """Retorna (textura RGB, máscara de glitter, perturbações das micro-facetas).
    A face é da cor pastel lisa, com as iniciais no centro e pontinhos de glitter.
    Coordenadas: pixel (linha, coluna) = ((1 - v) * tam, u * tam)."""
    base = tuple(int(255 * c) for c in cor)
    escura = tuple(int(255 * c * 0.75) for c in cor)
    img = Image.new("RGB", (tam, tam), base)
    d = ImageDraw.Draw(img)
    tam_fonte = tam * 0.26 * min(1.0, 1.6 / max(len(texto), 1))   # textos longos menores
    d.text((tam / 3.0, tam * 2 / 3.0), texto, font=fonte(tam_fonte), anchor="mm",
           fill=(255, 255, 255), stroke_width=int(tam * 0.014), stroke_fill=escura)
    tex = np.asarray(img, dtype=np.float64) / 255.0

    # glitter: pontinhos com micro-normais aleatórias
    rng = np.random.default_rng(semente)
    mascara = np.zeros((tam, tam))
    pert = np.zeros((tam, tam, 3))
    for _ in range(1400):
        cx, cy = rng.integers(0, tam, 2)
        p = rng.normal(size=3); p /= np.linalg.norm(p)
        p *= rng.uniform(0.1, 0.6)
        y0, y1, x0, x1 = max(cy - 2, 0), min(cy + 2, tam), max(cx - 2, 0), min(cx + 2, tam)
        mascara[y0:y1, x0:x1] = 1.0
        pert[y0:y1, x0:x1] = p
    tex = np.clip(tex + 0.10 * mascara[..., None], 0, 1)          # glitter levemente mais claro
    return tex, mascara, pert


# --------------------------------------------------------------------------
# Rasterização com z-buffer
# --------------------------------------------------------------------------
def renderizar(t, texturas):
    W, H = LARGURA * SSAA, ALTURA * SSAA
    camera = base_camera()[0]
    V, eixo, ang = vertices_no_instante(t)
    sx, sy, w = projetar(V, SSAA)

    cor = np.zeros((H, W, 3))
    zbuf = np.full((H, W), np.inf)
    L = -DIR_LUZ / np.linalg.norm(DIR_LUZ)                 # vetor apontando para a luz
    centro_obj = V.mean(axis=0)
    faces_frente = []

    for i, (a, b, c) in enumerate(FACES):
        n = normal_unitario(V[a], V[b], V[c])               # <- item 1
        if n is None:
            continue
        centro_face = (V[a] + V[b] + V[c]) / 3.0
        if np.dot(n, centro_face - centro_obj) < 0:
            n = -n
        if np.dot(n, camera - centro_face) > 0:
            faces_frente.append(i)
        difusa = max(0.0, float(np.dot(n, L)))

        xs, ys = sx[[a, b, c]], sy[[a, b, c]]
        x0, x1 = max(int(np.floor(xs.min())), 0), min(int(np.ceil(xs.max())), W - 1)
        y0, y1 = max(int(np.floor(ys.min())), 0), min(int(np.ceil(ys.max())), H - 1)
        if x0 > x1 or y0 > y1:
            continue
        px, py = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        (xa, xb, xc), (ya, yb, yc) = xs, ys
        area = (xb - xa) * (yc - ya) - (xc - xa) * (yb - ya)
        if abs(area) < 1e-12:
            continue
        l0 = ((xb - px) * (yc - py) - (xc - px) * (yb - py)) / area
        l1 = ((xc - px) * (ya - py) - (xa - px) * (yc - py)) / area
        l2 = 1.0 - l0 - l1
        dentro = (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
        if not dentro.any():
            continue
        q0, q1, q2 = l0 / w[a], l1 / w[b], l2 / w[c]       # correção de perspectiva
        prof = 1.0 / (q0 + q1 + q2)
        b0, b1, b2 = q0 * prof, q1 * prof, q2 * prof
        sub_z = zbuf[y0:y1 + 1, x0:x1 + 1]
        vis = dentro & (prof < sub_z)
        if not vis.any():
            continue
        sub_z[vis] = prof[vis]

        tex, gmask, gpert = texturas[i]
        T = tex.shape[0]
        col = np.clip((b1[vis] * (T - 1)).astype(int), 0, T - 1)
        lin = np.clip(((1 - b2[vis]) * (T - 1)).astype(int), 0, T - 1)
        sombreado = tex[lin, col] * (KA + KD * difusa)      # Lambert

        if difusa > 0:
            P = b0[vis, None] * V[a] + b1[vis, None] * V[b] + b2[vis, None] * V[c]
            Vd = camera - P
            Vd /= np.linalg.norm(Vd, axis=1, keepdims=True)
            Hv = Vd + L
            Hv /= np.linalg.norm(Hv, axis=1, keepdims=True)
            # especular Blinn-Phong com a normal n
            sombreado = sombreado + (KS * np.clip(Hv @ n, 0, None) ** BRILHO_ESPEC)[:, None] * COR_ESPEC
            # glitter: micro-normal = n perturbada; brilha quando alinha com H
            gm = gmask[lin, col]
            if gm.any():
                ng = n + gpert[lin, col]
                ng /= np.linalg.norm(ng, axis=1, keepdims=True)
                brilho = KG * difusa * gm * np.clip(np.sum(ng * Hv, axis=1), 0, None) ** BRILHO_GLITTER
                sombreado = sombreado + brilho[:, None]
        cor[y0:y1 + 1, x0:x1 + 1][vis] = np.clip(sombreado, 0, 1)

    mascara = np.isfinite(zbuf).astype(np.float64)
    cor = cor.reshape(ALTURA, SSAA, LARGURA, SSAA, 3).mean(axis=(1, 3))
    alfa = mascara.reshape(ALTURA, SSAA, LARGURA, SSAA).mean(axis=(1, 3))
    return cor, alfa, eixo, ang, V, faces_frente


# --------------------------------------------------------------------------
# Camadas decorativas
# --------------------------------------------------------------------------
def com_brilho(camada, raio):
    """Soma um halo desfocado à própria camada (efeito neon)."""
    halo = camada.filter(ImageFilter.GaussianBlur(raio))
    out = Image.new("RGBA", camada.size, (0, 0, 0, 0))
    out.alpha_composite(halo)
    out.alpha_composite(halo)
    out.alpha_composite(camada)
    return out


def estrela4(d, x, y, r, cor):
    k = r * 0.22
    d.polygon([(x, y - r), (x + k, y - k), (x + r, y), (x + k, y + k),
               (x, y + r), (x - k, y + k), (x - r, y), (x - k, y - k)], fill=cor)


def fundo_degrade():
    y = np.linspace(0, 1, ALTURA)[:, None, None]
    topo, base = np.array([0.80, 0.74, 0.98]), np.array([1.00, 0.80, 0.90])
    return np.broadcast_to(topo * (1 - y) + base * y, (ALTURA, LARGURA, 3)).copy()


rng = np.random.default_rng(7)
BRILHOS = [(rng.uniform(20, LARGURA - 20), rng.uniform(50, ALTURA - 30), rng.uniform(3, 8),
            rng.uniform(0, 2 * np.pi), rng.uniform(1.5, 4.0)) for _ in range(40)]
CORES_RASTRO = [(255, 120, 190), (180, 140, 255), (90, 215, 185), (255, 190, 110)]


def camada_cenario(t):
    cam = Image.new("RGBA", (LARGURA, ALTURA), (0, 0, 0, 0))
    d = ImageDraw.Draw(cam)
    for x, y, r, fase, vel in BRILHOS:
        a = 0.5 + 0.5 * np.sin(vel * t + fase)
        estrela4(d, x, y, r * (0.6 + 0.4 * a), (255, 255, 255, int(50 + 170 * a)))
    return cam


def camada_eixos(t, eixo_atual):
    """Eixos x, y, z em neon (o da rotação atual pulsa)."""
    cam = Image.new("RGBA", (LARGURA, ALTURA), (0, 0, 0, 0))
    d = ImageDraw.Draw(cam)
    pulso = 0.5 + 0.5 * np.sin(2 * np.pi * 1.5 * t)
    for k, nome in enumerate("xyz"):
        e = np.zeros(3); e[k] = 1.0
        sx, sy, _ = projetar(np.array([-EIXO_NEG * e, EIXO_POS * e]))
        ativo = nome == eixo_atual
        cor = CORES_EIXOS[nome]
        alfa = int(150 + 105 * pulso) if ativo else 130
        larg = 5 if ativo else 3
        d.line([(sx[0], sy[0]), (sx[1], sy[1])], fill=cor + (alfa,), width=larg)
        # ponta de seta
        dx, dy = sx[1] - sx[0], sy[1] - sy[0]
        n = np.hypot(dx, dy) + 1e-9
        ux, uy = dx / n, dy / n
        s = 12 if ativo else 9
        d.polygon([(sx[1] + ux * s, sy[1] + uy * s), (sx[1] - uy * s * 0.6, sy[1] + ux * s * 0.6),
                   (sx[1] + uy * s * 0.6, sy[1] - ux * s * 0.6)], fill=cor + (alfa,))
        d.text((sx[1] + ux * 26, sy[1] + uy * 26), nome, font=fonte(22 if ativo else 18),
               anchor="mm", fill=cor + (255,), stroke_width=2, stroke_fill=(255, 255, 255, 220))
    return com_brilho(cam, 6)


def camada_rastro(t):
    """Brilhinhos nas posições recentes dos vértices (rastro de 'varinha mágica')."""
    cam = Image.new("RGBA", (LARGURA, ALTURA), (0, 0, 0, 0))
    d = ImageDraw.Draw(cam)
    N = 36
    atual = projetar(vertices_no_instante(t)[0])
    for k in range(N, 0, -2):
        tk = t - k / FPS
        if tk < 0:
            continue
        sx, sy, _ = projetar(vertices_no_instante(tk)[0])
        frac = 1 - k / N
        for v in range(4):
            if np.hypot(sx[v] - atual[0][v], sy[v] - atual[1][v]) < 2:   # vértice parado no eixo
                continue
            cint = 0.6 + 0.4 * np.sin(9 * tk + v * 1.7)
            estrela4(d, sx[v], sy[v], 2 + 7 * frac * cint, CORES_RASTRO[v] + (int(230 * frac),))
    return com_brilho(cam, 4)


def camada_arestas(V, faces_frente):
    """Arestas das faces voltadas para a câmera, como um cristal brilhante."""
    S = SSAA
    cam = Image.new("RGBA", (LARGURA * S, ALTURA * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(cam)
    sx, sy, _ = projetar(V, S)
    arestas = set()
    for i in faces_frente:
        a, b, c = FACES[i]
        for p, q in ((a, b), (b, c), (c, a)):
            arestas.add((min(p, q), max(p, q)))
    for p, q in arestas:
        d.line([(sx[p], sy[p]), (sx[q], sy[q])], fill=(255, 150, 210, 200), width=7 * S // 2)
    halo = cam.filter(ImageFilter.GaussianBlur(5 * S))
    nucleo = Image.new("RGBA", cam.size, (0, 0, 0, 0))
    dn = ImageDraw.Draw(nucleo)
    for p, q in arestas:
        dn.line([(sx[p], sy[p]), (sx[q], sy[q])], fill=(255, 255, 255, 235), width=2 * S)
    out = Image.new("RGBA", cam.size, (0, 0, 0, 0))
    out.alpha_composite(halo)
    out.alpha_composite(nucleo)
    return out.resize((LARGURA, ALTURA), Image.LANCZOS)


def sol(d, x, y, t):
    amarelo = (255, 205, 80, 255)
    for k in range(10):
        a = 2 * np.pi * k / 10 + 0.6 * t
        d.line([(x + 38 * np.cos(a), y + 38 * np.sin(a)), (x + 52 * np.cos(a), y + 52 * np.sin(a))],
               fill=amarelo, width=6)
    d.ellipse([x - 32, y - 32, x + 32, y + 32], fill=(255, 220, 100, 255),
              outline=(255, 180, 60, 255), width=3)
    d.ellipse([x - 20, y - 20, x - 4, y - 8], fill=(255, 245, 200, 200))   # reflexo


def camada_hud(t, eixo, ang):
    cam = Image.new("RGBA", (LARGURA, ALTURA), (0, 0, 0, 0))
    d = ImageDraw.Draw(cam)
    topo_conteudo = 50

    d.text((30, topo_conteudo + 12), f"girando no eixo {eixo.upper()}  ♡  {np.degrees(ang):5.1f}°",
           font=fonte(20), fill=ROSA + (255,))

    # sol + raios de luz animados (+x)
    sxl, syl = 80, ALTURA // 2 + 10
    for k, dy in enumerate((-38, 0, 38)):
        desloc = (t * 70 + k * 17) % 34
        for xi in range(-34, 120, 34):
            xa = 132 + xi + desloc
            if 132 <= xa <= 172:
                d.line([(xa, syl + dy), (xa + 16, syl + dy)], fill=(255, 190, 60, 235), width=4)
        estrela4(d, 182, syl + dy, 7, (255, 200, 70, 255))
    sol(d, sxl, syl, t)
    d.text((sxl, syl + 74), "luz (1, 0, 0)", font=fonte(15), anchor="mm", fill=(200, 130, 20, 255))

    # barra de progresso X | Y | Z
    x0, x1, yb = 200, LARGURA - 200, ALTURA - 46
    d.rounded_rectangle([x0, yb - 7, x1, yb + 7], radius=7, fill=(255, 255, 255, 180))
    xp = x0 + (x1 - x0) * (t / DURACAO)
    d.rounded_rectangle([x0, yb - 7, max(xp, x0 + 14), yb + 7], radius=7, fill=(255, 130, 190, 255))
    for k, nome in enumerate("XYZ"):
        xc = x0 + (x1 - x0) * (k + 0.5) / 3
        d.text((xc, yb - 24), nome, font=fonte(16), anchor="mm",
               fill=CORES_EIXOS[nome.lower()] + (255,) if nome.lower() == eixo else (150, 120, 180, 255))
        if k:
            xs = x0 + (x1 - x0) * k / 3
            d.line([(xs, yb - 7), (xs, yb + 7)], fill=(255, 255, 255, 255), width=2)
    pulso = 1.0 + 0.15 * np.sin(2 * np.pi * 2 * t)
    d.text((xp, yb), "♥", font=fonte(30 * pulso), anchor="mm", fill=(232, 40, 120, 255),
           stroke_width=2, stroke_fill=(255, 255, 255, 255))

    # faixas de abertura / encerramento (sobrepostas)
    def faixa(texto, alfa):
        if alfa <= 0:
            return
        a = int(255 * min(alfa, 1))
        bb = d.textbbox((0, 0), texto, font=fonte(20))
        lw = bb[2] - bb[0] + 36
        xr, yr = LARGURA - 26 - lw, topo_conteudo + 8
        d.rounded_rectangle([xr, yr, xr + lw, yr + 34], radius=17, fill=(255, 255, 255, int(a * 0.85)),
                            outline=(255, 130, 190, a), width=2)
        d.text((xr + lw / 2, yr + 17), texto, font=fonte(20), anchor="mm", fill=ROXO + (a,))
    faixa(f"✿ tetraedro ✿ por {NOME}", (2.5 - t) / 0.6)
    faixa("obrigada ♡ ✦", (t - 12.4) / 0.6)
    return cam


def camada_janela():
    """Área de trabalho xadrez + moldura de janela retrô (estática)."""
    cam = Image.new("RGBA", (LARGURA, ALTURA), (0, 0, 0, 0))
    d = ImageDraw.Draw(cam)
    q = 16
    for j in range(0, ALTURA, q):                                # área de trabalho vichy
        for i in range(0, LARGURA, q):
            c = (255, 214, 232) if (i // q + j // q) % 2 else (214, 245, 236)
            d.rectangle([i, j, i + q, j + q], fill=c + (255,))
    jx0, jy0, jx1, jy1 = 10, 10, LARGURA - 10, ALTURA - 10
    d.rectangle([jx0 + 5, jy0 + 5, jx1 + 5, jy1 + 5], fill=(200, 150, 210, 160))   # sombrinha
    d.rectangle([jx0, jy0, jx1, jy1], fill=(236, 224, 255, 255))                    # moldura
    d.line([(jx0, jy0), (jx1, jy0)], fill=(255, 255, 255, 255), width=2)            # bisel retrô
    d.line([(jx0, jy0), (jx0, jy1)], fill=(255, 255, 255, 255), width=2)
    d.line([(jx0, jy1), (jx1, jy1)], fill=(150, 120, 190, 255), width=2)
    d.line([(jx1, jy0), (jx1, jy1)], fill=(150, 120, 190, 255), width=2)
    # barra de título em degradê rosa -> lilás
    tb0, tb1 = jy0 + 4, jy0 + 34
    for x in range(jx0 + 4, jx1 - 3):
        f = (x - jx0) / (jx1 - jx0)
        c = tuple(int(a * (1 - f) + b * f) for a, b in zip((255, 120, 185), (165, 125, 255)))
        d.line([(x, tb0), (x, tb1)], fill=c + (255,))
    d.text((jx0 + 14, (tb0 + tb1) / 2), "♡ tetraedro.exe", font=fonte(17), anchor="lm",
           fill=(255, 255, 255, 255))
    for k, simb in enumerate(["×", "□", "_"]):
        bx = jx1 - 30 - 28 * k
        d.rectangle([bx - 11, tb0 + 4, bx + 11, tb1 - 4], fill=(250, 240, 255, 255),
                    outline=(150, 120, 190, 255))
        d.text((bx, (tb0 + tb1) / 2 - (3 if simb == "_" else 0)), simb, font=fonte(14),
               anchor="mm", fill=(150, 90, 170, 255))
    # recorta a área de conteúdo (transparente)
    d.rectangle([jx0 + 4, tb1 + 2, jx1 - 4, jy1 - 4], fill=(0, 0, 0, 0))
    d.rectangle([jx0 + 3, tb1 + 1, jx1 - 3, jy1 - 3], outline=(150, 120, 190, 255))
    return cam


# --------------------------------------------------------------------------
# Composição do quadro
# --------------------------------------------------------------------------
def compor_quadro(t, texturas, fundo, janela):
    cor, alfa, eixo, ang, V, faces_frente = renderizar(t, texturas)

    base = Image.fromarray((fundo * 255).astype(np.uint8)).convert("RGBA")
    base.alpha_composite(camada_cenario(t))
    base.alpha_composite(camada_eixos(t, eixo))
    base.alpha_composite(camada_rastro(t))
    img = np.asarray(base.convert("RGB"), dtype=np.float64) / 255.0

    aura = Image.fromarray((alfa * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(22))
    aura = np.asarray(aura, dtype=np.float64)[..., None] / 255.0
    img = img + (0.5 + 0.15 * np.sin(2 * np.pi * t / 2.5)) * aura * (np.array([1.0, 0.55, 0.85]) - img)
    img = img * (1 - alfa[..., None]) + cor                      # objeto

    quadro = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
    quadro.alpha_composite(camada_arestas(V, faces_frente))
    quadro.alpha_composite(camada_hud(t, eixo, ang))
    quadro.alpha_composite(janela)
    return np.asarray(quadro.convert("RGB"))


def main():
    assert normal_unitario((0, 0, 0), (1, 1, 1), (2, 2, 2)) is None
    print("fail-safe (pontos colineares) -> None ✓")
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg não encontrado no PATH.")

    ajustar_enquadramento()
    texturas = [criar_textura(CORES_FACES[i], TEXTOS_FACES[i], semente=i)
                for i in range(4)]
    fundo, janela = fundo_degrade(), camada_janela()

    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{LARGURA}x{ALTURA}",
           "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
           "-pix_fmt", "yuv420p", SAIDA]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n_quadros = int(round(DURACAO * FPS))
    for k in range(n_quadros):
        proc.stdin.write(compor_quadro(k / FPS, texturas, fundo, janela).tobytes())
        if k % FPS == 0:
            print(f"  quadro {k}/{n_quadros} ♡")
    proc.stdin.close()
    proc.wait()
    print("vídeo salvo em", SAIDA, "✿")


if __name__ == "__main__":
    main()
