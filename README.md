# ✿ tetraedro.exe ♡

Trabalho de Computação Gráfica: renderização de um tetraedro iluminado, girando em torno dos eixos **x**, **y** e **z**, gerado em Python com um rasterizador próprio (z-buffer, perspectiva e iluminação Blinn-Phong).

| Versão kawaii (principal) | Versão básica |
|:---:|:---:|
| [![prévia kawaii](img/preview_kawaii.png)](tetraedro_kawaii.mp4) | [![prévia básica](img/preview_basica.png)](tetraedro.mp4) |
| ▶ [`tetraedro_kawaii.mp4`](tetraedro_kawaii.mp4) | ▶ [`tetraedro.mp4`](tetraedro.mp4) |

## O que o trabalho pede e como foi feito

| # | Requisito | Implementação |
|---|---|---|
| 1 | Função que recebe 3 pontos 3D e retorna a normal unitária, com fail-safe para pontos colineares | `normal_unitario(p1, p2, p3)`: calcula `(p2−p1)×(p3−p1)` e normaliza. Se os pontos forem colineares ou coincidentes (teste relativo `‖a×b‖ ≤ tol·‖a‖·‖b‖`), retorna `None` em vez de dividir por zero |
| 2 | x horizontal, y vertical, z profundidade; câmera livre | Câmera em perspectiva à frente do objeto, levemente à esquerda e acima, apontada para a origem, com "up" = +y |
| 3 | Tetraedro (0,0,0), (1,0,0), (0,1,0), (0,0,1) | Exatamente esses vértices |
| 4 | Uma cor por face | Rosa, lilás, menta e pêssego (kawaii) / vermelho, verde, azul e amarelo (básica) |
| 5 | Luz na direção (1,0,0) | Raios em +x, da esquerda para a direita |
| 6 | Vídeo de 15 s, 800×640, ≥ 24 fps | MP4 (H.264), 800×640, 30 fps, 450 quadros |
| 7 | Uma volta completa em torno de x, y e z, 5 s cada | 0–5 s em x, 5–10 s em y, 10–15 s em z, em torno dos eixos coordenados de verdade (que passam pela origem) |
| 8 | Mudança perceptível de brilho e cor, usando a normal do item 1 | Difusa (Lambert) + especular (Blinn-Phong) + glitter, todos calculados com a normal do item 1 a cada quadro |
| 9 | Escala/câmera adequadas | Enquadramento automático: antes de renderizar, o script percorre toda a trajetória e escolhe o zoom para o tetraedro caber inteiro em todos os quadros |
| ★ | Bônus: não-uniformidade nas faces | Iniciais **G**, **I**, **O** e **GIO** + glitter (kawaii) / listras e números (básica) |

> **Observação sobre a rotação em x:** como a luz vem exatamente na direção x, girar em torno de x não muda a componente x das normais e, portanto, não muda a parte difusa da iluminação. Nesse trecho a variação de brilho vem do especular, do glitter e das faces que aparecem e somem. Nas rotações em y e z a variação difusa é bem visível.

## Extras da versão kawaii

Janela retrô "tetraedro.exe", eixos x/y/z em neon (o eixo da rotação atual pulsa), sol indicando a direção da luz, rastro de brilhinhos seguindo os vértices, arestas brilhantes, aura rosada e barra de progresso X/Y/Z. Os extras só enfeitam a cena: o cálculo da iluminação do tetraedro é o mesmo da versão básica.

## Como rodar

Requer Python 3, `numpy`, `pillow` e o `ffmpeg` instalado no PATH.

```bash
pip install -r requirements.txt
python3 tetraedro_kawaii.py   # gera tetraedro_kawaii.mp4 (~3 min)
python3 tetraedro.py          # gera tetraedro.mp4 (~1 min)
```

Para personalizar a versão kawaii, edite no começo do arquivo:

```python
NOME = "Gio"                           # faixa de abertura
TEXTOS_FACES = ["G", "I", "O", "GIO"]  # texto de cada face do meu apelido
```

## Arquivos

- `tetraedro_kawaii.py` / `tetraedro_kawaii.mp4`: versão principal
- `tetraedro.py` / `tetraedro.mp4`: versão básica
- `img/`: imagens de prévia
