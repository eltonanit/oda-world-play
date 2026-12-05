# Rifa' il pezzo di Franky del manifesto: la sagoma vecchia perdeva la spalla fra il pugno rosso e la testa.
# python rifai.py <cartella TemplateData> <cartella uscita>
import sys, re, numpy as np, cv2
from PIL import Image
T, OUT = sys.argv[1], sys.argv[2]
img = cv2.imread(T + '/carica.jpg'); H, W = img.shape[:2]
html = open(T + '/../index.html', encoding='utf-8').read()
pos = {}
for m in re.finditer(r'left:([\d.]+)%;top:([\d.]+)%;width:([\d.]+)%;height:([\d.]+)%;[^"]*"><div class="c" style="background-image:url\(TemplateData/ciurma/(\w+)\.webp', html):
    pos[m.group(5).rstrip('2')] = [float(m.group(i)) for i in range(1, 5)]
ordine = ['franky','brook','jinbe','zoro','sanji','robin','usopp','nami','luffy','chopper']
def alfa(n):
    a = np.zeros((H, W), np.float32); p = np.array(Image.open(f'{T}/ciurma/{n}.webp'))[..., 3] / 255.0
    x, y = round(pos[n][0] * W / 100), round(pos[n][1] * H / 100); h, w = p.shape
    a[y:y + h, x:x + w] = p[:H - y, :W - x]; return a
davanti = np.zeros((H, W), np.uint8)
for n in ordine[1:]: davanti |= (alfa(n) > 0.5).astype(np.uint8)
vecchia = (alfa('franky') > 0.5).astype(np.uint8)
vecchia[davanti > 0] = 0
# dentro la scatola di Franky, tutto quello che non e' cielo (rosso o pelle: r > b) e non e' di chi sta davanti
b, g, r = [img[..., i].astype(np.int32) for i in range(3)]
non_cielo = ((r > b + 12)).astype(np.uint8)
giallo = ((r > 190) & (g > 150) & (b < 130)).astype(np.uint8)          # le piume di Brook restano a Brook
spada = np.zeros((H, W), np.uint8); cv2.line(spada, (8, 376), (168, 600), 1, 40)   # la spada di Zoro sta nel fondo, ferma: non e' di Franky
# 5/12: la spada entra nel pezzo di Franky (prima restava nel fondo, che non si ingrandisce col gruppo: oltre l'80% il pugno si spezzava)
non_cielo = (non_cielo & (1 - giallo) & (1 - spada)) | (spada & (b <= r + 12).astype(np.uint8))
scatola = np.zeros((H, W), np.uint8); scatola[285:585, 5:int(sys.argv[3]) if len(sys.argv) > 3 else 400] = 1
nuova = vecchia | (non_cielo & scatola & (1 - davanti))
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
nuova = cv2.morphologyEx(nuova, cv2.MORPH_CLOSE, k); nuova = cv2.morphologyEx(nuova, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
inv = (1 - nuova).astype(np.uint8); ff = np.zeros((H + 2, W + 2), np.uint8); cv2.floodFill(inv, ff, (0, 0), 2); nuova[inv == 1] = 1
nuova[davanti > 0] = 0
nn, lab, st, _ = cv2.connectedComponentsWithStats(nuova, 8); tieni = np.zeros_like(nuova)
for i in range(1, nn):
    if st[i, cv2.CC_STAT_AREA] >= 0.03 * st[1:, cv2.CC_STAT_AREA].max(): tieni[lab == i] = 1
nuova = tieni
print('vecchia', int(vecchia.sum()), 'nuova', int(nuova.sum()))
def cola(base, noto, passi):
    bb = base.astype(np.float32); kk = noto.astype(np.float32)
    for _ in range(passi):
        s = cv2.blur(bb * kk[..., None], (3, 3)); w = cv2.blur(kk, (3, 3))
        nuovi = (kk == 0) & (w > 0); bb[nuovi] = s[nuovi] / w[nuovi][:, None]; kk[nuovi] = 1
    return bb.astype(np.uint8), kk
est, noto = cola(img, nuova, 24)
sotto = (noto > 0) & (davanti > 0)
a = cv2.GaussianBlur(nuova.astype(np.float32), (0, 0), 0.8); a[sotto] = 1.0
ys, xs = np.where(a > 0.02); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
rgba = np.dstack([cv2.cvtColor(est, cv2.COLOR_BGR2RGB), (a * 255).astype(np.uint8)])[y0:y1, x0:x1]
Image.fromarray(rgba).save(OUT + '/franky.webp', quality=90, method=6)
d = [round(100 * x0 / W, 3), round(100 * y0 / H, 3), round(100 * (x1 - x0) / W, 3), round(100 * (y1 - y0) / H, 3)]
print('posto', d, 'vecchio', pos['franky'])
open(OUT + '/posto.txt', 'w').write(f'left:{d[0]}%;top:{d[1]}%;width:{d[2]}%;height:{d[3]}%')
# prove: manifesto ricomposto con Franky spostato ai due estremi, vecchio e nuovo
# il fondo senza la spada (ora sta nel pezzo): la striscia si riempie col cielo attorno
fo = cv2.imread(T + '/ciurma/fondo.jpg'); via = cv2.dilate(spada, np.ones((9, 9), np.uint8)) * 255
fo = cv2.inpaint(fo, via, 9, cv2.INPAINT_TELEA); cv2.imwrite(OUT + '/fondo2.jpg', fo, [cv2.IMWRITE_JPEG_QUALITY, 90])
fondo = Image.open(OUT + '/fondo2.jpg').convert('RGBA')
def prova(fr, p, sp, nome):
    im = fondo.copy()
    for n in ordine:
        l = fr if n == 'franky' else Image.open(f'{T}/ciurma/{n}.webp'); q = p if n == 'franky' else pos[n]
        x, y = round(q[0] * W / 100), round(q[1] * H / 100)
        if n == 'franky': x += sp[0]; y += sp[1]; l = l.rotate(sp[2], resample=Image.BICUBIC, center=(l.width / 2, l.height))
        im.alpha_composite(l, (max(0, x), max(0, y)))
    im.convert('RGB').crop((0, 235, 520, 650)).save(f'{OUT}/{nome}.png')
vf = Image.open(T + '/ciurma/franky.webp').convert('RGBA'); nf = Image.open(OUT + '/franky.webp').convert('RGBA')
for nome, sp in (('a', (-7, -3, 0.8)), ('b', (7, 3, -0.8))):
    prova(vf, pos['franky'], sp, 'vecchio-' + nome); prova(nf, d, sp, 'nuovo-' + nome)
bg = Image.new('RGBA', nf.size, (255, 0, 255, 255)); bg.alpha_composite(nf); bg.save(OUT + '/pezzo.png')
