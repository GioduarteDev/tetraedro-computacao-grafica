#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Renderização de um tetraedro iluminado, girando em torno dos eixos x, y e z.

Saída: tetraedro.mp4  (800x640, 30 fps, 15 s, H.264)

Dependências: numpy, Pillow e o executável ffmpeg no PATH.
    pip install numpy pillow
    python3 tetraedro.py

Convenções
----------
* x = horizontal (para a direita), y = vertical (para cima), z = profundidade
  (positivo saindo da tela, em direção à câmera).
* Câmera: perspectiva, em C = D * DIR_CAMERA (à frente, levemente à esquerda e
  acima), apontada para a origem, com 'up' = +y. Assim x continua na horizontal
  e y na vertical da tela, e as faces iluminadas ficam visíveis. A distância
  focal é calculada automaticamente (ajustar_enquadramento) para que o
  tetraedro caiba inteiro na tela em todos os quadros.
* Luz: raios na direção d = (1, 0, 0) (da esquerda para a direita da tela).
  O vetor "para a luz" usado no sombreamento é L = -d = (-1, 0, 0).
* Iluminação (Blinn-Phong): cor = albedo * (ka + kd * max(0, N·L)) + ks * max(0, N·H)^s
  onde N é o vetor normal calculado pela função normal_unitario() (item 1).
* Rotação: 0-5 s em torno do eixo x, 5-10 s em torno do eixo y, 10-15 s em
  torno do eixo z, uma volta completa (360°) em cada. Os eixos são os eixos
  coordenados de verdade (retas que passam pela origem (0,0,0)).
* Não-uniformidade: cada face tem listras diagonais e um texto (número da face
  ou iniciais) mapeados como textura com correção de perspectiva.
"""

import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# --------------------------------------------------------------------------
# Parâmetros
# --------------------------------------------------------------------------
LARGURA, ALTURA = 800, 640
FPS = 30
DURACAO = 15.0                 # segundos (5 s por eixo)
SSAA = 2                       # supersampling para antialiasing
SAIDA = "tetraedro.mp4"

# Texto desenhado em cada face (troque pelas suas iniciais, ex.: ["J", "S", "JS", "S"])
TEXTOS_FACES = ["1", "2", "3", "4"]

DIST_CAMERA = 4.0              # distância da câmera à origem
# direção (a partir da origem) em que a câmera fica: à frente (+z), um pouco
# à esquerda (-x, lado de onde vem a luz) e um pouco acima (+y)
DIR_CAMERA = np.array([-0.55, 0.40, 1.0])
# margens livres (esquerda, direita, topo, base) em pixels; a distância focal
# é calculada automaticamente para o objeto caber inteiro nesse espaço
MARGENS = (30, 30, 30, 30)

DIR_LUZ = np.array([1.0, 0.0, 0.0])   # direção de propagação dos raios (+x)
KA, KD, KS, BRILHO_ESPEC = 0.14, 0.86, 0.55, 14.0

COR_FUNDO = np.array([18, 20, 28], dtype=np.float64) / 255.0

VERTICES = np.array([[0.0, 0.0, 0.0],
                     [1.0, 0.0, 0.0],
                     [0.0, 1.0, 0.0],
                     [0.0, 0.0, 1.0]])
# Face i = triângulo formado pelos vértices diferentes do vértice i
# (ordem anti-horária vista de fora: a normal (p2-p1)x(p3-p1) já aponta para fora
#  e a textura não aparece espelhada)
FACES = [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)]
CORES_FACES = np.array([[0.90, 0.20, 0.20],    # vermelho
                        [0.20, 0.75, 0.30],    # verde
                        [0.20, 0.45, 0.95],    # azul
                        [0.95, 0.80, 0.15]])   # amarelo


# --------------------------------------------------------------------------
# 1. Vetor normal unitário com fail-safe para pontos colineares
# --------------------------------------------------------------------------
def normal_unitario(p1, p2, p3, tol=1e-9):
    """Retorna o vetor normal unitário ao triângulo (p1, p2, p3).

    O sentido segue a regra da mão direita: n = (p2 - p1) x (p3 - p1).

    Fail-safe: se os três pontos forem colineares (ou coincidentes), o
    triângulo é degenerado e não existe normal bem definida. Nesse caso a
    função retorna None (em vez de dividir por zero e produzir NaN).
    O teste é relativo: |a x b| <= tol * |a| * |b|, ou seja, sen(ângulo) ~ 0,
    o que o torna independente da escala das coordenadas.
    """
    p1, p2, p3 = (np.asarray(p, dtype=np.float64) for p in (p1, p2, p3))
    a = p2 - p1
    b = p3 - p1
    n = np.cross(a, b)
    norma_n = np.linalg.norm(n)
    escala = np.linalg.norm(a) * np.linalg.norm(b)
    if escala == 0.0 or norma_n <= tol * escala:
        return None        # pontos coincidentes ou alinhados: definem uma reta
    return n / norma_n


# --------------------------------------------------------------------------
# Rotação
# --------------------------------------------------------------------------
def matriz_rotacao(eixo, ang):
    c, s = np.cos(ang), np.sin(ang)
    if eixo == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if eixo == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def pose(t):
    """Eixo e ângulo no instante t (s): uma volta completa por eixo, 5 s cada."""
    eixos = ["x", "y", "z"]
    k = min(int(t // 5.0), 2)
    ang = 2.0 * np.pi * (t - 5.0 * k) / 5.0
    return eixos[k], ang


# --------------------------------------------------------------------------
# Texturas das faces (listras + texto) -> não-uniformidade
# --------------------------------------------------------------------------
def criar_textura(cor, texto, tam=512):
    """Textura em coordenadas (u, v) do triângulo de referência (0,0),(1,0),(0,1).
    Pixel (linha, coluna) = ((1 - v) * tam, u * tam)."""
    base = np.array(cor)
    uu, vv = np.meshgrid(np.linspace(0, 1, tam), np.linspace(1, 0, tam))
    listra = (np.floor((uu + vv) * 9.0) % 2) == 0         # listras diagonais
    tex = np.where(listra[..., None], base, base * 0.62)

    img = Image.fromarray((tex * 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    try:
        fonte = ImageFont.truetype("DejaVuSans-Bold.ttf", int(tam * 0.24))
    except OSError:
        fonte = ImageFont.load_default(size=int(tam * 0.24))
    # centro do texto no baricentro do triângulo de referência (1/3, 1/3)
    cx, cy = tam / 3.0, tam * (1 - 1 / 3.0)
    d.text((cx, cy), texto, font=fonte, anchor="mm", fill=(255, 255, 255),
           stroke_width=int(tam * 0.012), stroke_fill=(10, 10, 10))
    return np.asarray(img, dtype=np.float64) / 255.0


# --------------------------------------------------------------------------
# Câmera e enquadramento automático
# --------------------------------------------------------------------------
ALVO = np.array([0.0, 0.0, 0.0])     # a câmera aponta para a origem (por onde passam os eixos)
ENQ = {}                              # preenchido por ajustar_enquadramento()


def base_camera():
    """Posição e base ortonormal (frente, direita, cima) da câmera (look-at, up = +y)."""
    dcam = DIR_CAMERA / np.linalg.norm(DIR_CAMERA)
    camera = ALVO + DIST_CAMERA * dcam
    frente = -dcam
    direita = np.cross(frente, [0.0, 1.0, 0.0]); direita /= np.linalg.norm(direita)
    cima = np.cross(direita, frente)
    return camera, frente, direita, cima


def vertices_no_instante(t):
    """Rotação em torno dos eixos x, y, z de verdade (retas que passam pela origem)."""
    eixo, ang = pose(t)
    R = matriz_rotacao(eixo, ang)
    return VERTICES @ R.T, eixo, ang


def ajustar_enquadramento():
    """Percorre todos os quadros antes de renderizar e escolhe a distância focal e o
    centro da projeção de modo que o tetraedro inteiro, em TODAS as posições, caiba
    na área útil da tela (descontadas as MARGENS). Assim ele nunca é cortado e fica
    o maior possível."""
    camera, frente, direita, cima = base_camera()
    xs, ys = [], []
    for k in range(int(round(DURACAO * FPS)) * 4):       # amostragem fina do movimento
        V, _, _ = vertices_no_instante(k / (FPS * 4))
        rel = V - camera
        w = rel @ frente
        xs.extend((rel @ direita) / w)
        ys.extend((rel @ cima) / w)
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    esq, dir_, topo, base = MARGENS
    larg_util, alt_util = LARGURA - esq - dir_, ALTURA - topo - base
    f = min(larg_util / (xmax - xmin), alt_util / (ymax - ymin))
    ENQ["f"] = f
    ENQ["cx"] = esq + larg_util / 2.0 - f * (xmin + xmax) / 2.0
    ENQ["cy"] = topo + alt_util / 2.0 + f * (ymin + ymax) / 2.0
    print(f"enquadramento: focal = {f:.0f} px, centro = ({ENQ['cx']:.0f}, {ENQ['cy']:.0f})")


# --------------------------------------------------------------------------
# Rasterização com z-buffer
# --------------------------------------------------------------------------
def renderizar(t, texturas):
    W, H = LARGURA * SSAA, ALTURA * SSAA
    f = ENQ["f"] * SSAA
    camera, frente, direita, cima = base_camera()
    V, eixo, ang = vertices_no_instante(t)                # vértices no mundo

    # projeção perspectiva
    rel = V - camera
    w = rel @ frente                                       # profundidade (>0)
    sx = ENQ["cx"] * SSAA + f * (rel @ direita) / w
    sy = ENQ["cy"] * SSAA - f * (rel @ cima) / w

    cor = np.broadcast_to(COR_FUNDO, (H, W, 3)).copy()
    zbuf = np.full((H, W), np.inf)
    L = -DIR_LUZ / np.linalg.norm(DIR_LUZ)                 # vetor para a luz
    centro_obj = V.mean(axis=0)

    for i, (a, b, c) in enumerate(FACES):
        # --- normal da face pela função do item 1 ---
        n = normal_unitario(V[a], V[b], V[c])
        if n is None:                                     # face degenerada: ignora
            continue
        centro_face = (V[a] + V[b] + V[c]) / 3.0
        if np.dot(n, centro_face - centro_obj) < 0:        # orienta para fora
            n = -n

        difusa = max(0.0, float(np.dot(n, L)))

        # --- caixa delimitadora em tela ---
        xs, ys = sx[[a, b, c]], sy[[a, b, c]]
        x0, x1 = max(int(np.floor(xs.min())), 0), min(int(np.ceil(xs.max())), W - 1)
        y0, y1 = max(int(np.floor(ys.min())), 0), min(int(np.ceil(ys.max())), H - 1)
        if x0 > x1 or y0 > y1:
            continue
        px, py = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)

        # --- coordenadas baricêntricas em tela ---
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

        # --- correção de perspectiva ---
        q0, q1, q2 = l0 / w[a], l1 / w[b], l2 / w[c]
        soma = q0 + q1 + q2
        prof = 1.0 / soma
        b0, b1, b2 = q0 * prof, q1 * prof, q2 * prof

        sub_z = zbuf[y0:y1 + 1, x0:x1 + 1]
        vis = dentro & (prof < sub_z)
        if not vis.any():
            continue
        sub_z[vis] = prof[vis]

        # --- textura (u, v) = (b1, b2) ---
        tex = texturas[i]
        T = tex.shape[0]
        u, v = b1[vis], b2[vis]
        col = np.clip((u * (T - 1)).astype(int), 0, T - 1)
        lin = np.clip(((1 - v) * (T - 1)).astype(int), 0, T - 1)
        albedo = tex[lin, col]

        # --- especular de Blinn-Phong (também usa a normal n) ---
        P = (b0[vis, None] * V[a] + b1[vis, None] * V[b] + b2[vis, None] * V[c])
        Vdir = camera - P
        Vdir /= np.linalg.norm(Vdir, axis=1, keepdims=True)
        Hv = Vdir + L
        Hv /= np.linalg.norm(Hv, axis=1, keepdims=True)
        espec = KS * np.clip(Hv @ n, 0, None) ** BRILHO_ESPEC if difusa > 0 else 0.0

        sombreado = albedo * (KA + KD * difusa)
        if np.ndim(espec):
            sombreado = sombreado + espec[:, None]
        sub_c = cor[y0:y1 + 1, x0:x1 + 1]
        sub_c[vis] = np.clip(sombreado, 0, 1)

    # downsample (antialiasing)
    img = cor.reshape(ALTURA, SSAA, LARGURA, SSAA, 3).mean(axis=(1, 3))
    return img, eixo, ang


def anotar(img, t, eixo, ang, fonte):
    """Sobrepõe legenda e uma seta indicando a direção da luz."""
    im = Image.fromarray((img * 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.text((16, 14), f"Rotação em torno do eixo {eixo.upper()}:  {np.degrees(ang):5.1f}°",
           font=fonte, fill=(230, 230, 230))
    d.text((16, ALTURA - 34), f"t = {t:5.2f} s", font=fonte, fill=(170, 170, 170))
    # seta de luz (+x)
    y = ALTURA // 2
    d.line([(14, y), (74, y)], fill=(255, 240, 150), width=4)
    d.polygon([(86, y), (70, y - 9), (70, y + 9)], fill=(255, 240, 150))
    d.text((14, y + 14), "luz (+x)", font=fonte, fill=(255, 240, 150))
    return np.asarray(im)


def main():
    # demonstração do fail-safe
    assert normal_unitario((0, 0, 0), (1, 1, 1), (2, 2, 2)) is None
    print("Teste fail-safe (pontos colineares) -> None  OK")
    print("Normal de (0,0,0),(1,0,0),(0,1,0):", normal_unitario((0, 0, 0), (1, 0, 0), (0, 1, 0)))

    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg não encontrado no PATH.")

    ajustar_enquadramento()
    texturas = [criar_textura(CORES_FACES[i], TEXTOS_FACES[i]) for i in range(4)]
    try:
        fonte = ImageFont.truetype("DejaVuSans.ttf", 20)
    except OSError:
        fonte = ImageFont.load_default(size=20)

    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{LARGURA}x{ALTURA}",
           "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
           "-pix_fmt", "yuv420p", SAIDA]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    n_quadros = int(round(DURACAO * FPS))
    for k in range(n_quadros):
        t = k / FPS
        img, eixo, ang = renderizar(t, texturas)
        quadro = anotar(img, t, eixo, ang, fonte)
        proc.stdin.write(quadro.tobytes())
        if k % FPS == 0:
            print(f"  quadro {k}/{n_quadros}")
    proc.stdin.close()
    proc.wait()
    print("Vídeo salvo em", SAIDA)


if __name__ == "__main__":
    main()
