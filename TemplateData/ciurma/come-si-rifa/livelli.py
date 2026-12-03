import numpy as np, cv2, json, os
from PIL import Image
img = cv2.imread('carica.jpg'); H, W = img.shape[:2]
ordine = ['franky','brook','jinbe','zoro','sanji','robin','usopp','nami','luffy','chopper']
M = {n: (cv2.imread(f'm_{n}.png', 0) > 127).astype(np.uint8) for n in ordine}
M['luffy'][885:, 325:545] = 0; M['luffy'][1000:] = 0      # il teschio del logo non e di Luffy
k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
for n in ordine:
    m = cv2.morphologyEx(M[n], cv2.MORPH_CLOSE, k5)
    # buchi dentro la sagoma: tutto quello che non si raggiunge dal bordo
    piena = m.copy(); ff = np.zeros((H + 2, W + 2), np.uint8); inv = (1 - m).astype(np.uint8)
    cv2.floodFill(inv, ff, (0, 0), 2); m[inv == 1] = 1
    # solo il pezzo piu grande (piu i pezzi non minuscoli)
    nn, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    tieni = np.zeros_like(m)
    for i in range(1, nn):
        if st[i, cv2.CC_STAT_AREA] >= 0.03 * st[1:, cv2.CC_STAT_AREA].max(): tieni[lab == i] = 1
    M[n] = tieni
for i, n in enumerate(ordine):        # chi sta davanti vince
    for d in ordine[i + 1:]: M[n][M[d] > 0] = 0
def cola(base, noto, passi):
    # allarga i colori noti dentro la zona ignota, un punto alla volta
    b = base.astype(np.float32); k = noto.astype(np.float32)
    for _ in range(passi):
        s = cv2.blur(b * k[..., None], (3, 3)); w = cv2.blur(k, (3, 3))
        nuovi = (k == 0) & (w > 0)
        b[nuovi] = s[nuovi] / w[nuovi][:, None]; k[nuovi] = 1
    return b.astype(np.uint8), k
BORDO = 24
unione = np.zeros((H, W), np.uint8)
for n in ordine: unione |= M[n]
fondo, _ = cola(img, 1 - unione, BORDO + 6)
cv2.imwrite('out/fondo.jpg', fondo, [cv2.IMWRITE_JPEG_QUALITY, 90]) if os.path.isdir('out') or not os.makedirs('out') else None
cv2.imwrite('out/fondo.jpg', fondo, [cv2.IMWRITE_JPEG_QUALITY, 90])
dati = {}
for i, n in enumerate(ordine):
    davanti = np.zeros((H, W), np.uint8)
    for d in ordine[i + 1:]: davanti |= M[d]
    est, noto = cola(img, M[n], BORDO)
    sotto = (noto > 0) & (davanti > 0)                  # il pezzo allungato sotto chi sta davanti
    a = (M[n] > 0).astype(np.float32); a = cv2.GaussianBlur(a, (0, 0), 0.8)
    a[sotto] = 1.0
    ys, xs = np.where(a > 0.02); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    rgba = np.dstack([cv2.cvtColor(est, cv2.COLOR_BGR2RGB), (a * 255).astype(np.uint8)])[y0:y1, x0:x1]
    Image.fromarray(rgba).save(f'out/{n}.webp', quality=90, method=6)
    dati[n] = [round(100 * x0 / W, 3), round(100 * y0 / H, 3), round(100 * (x1 - x0) / W, 3), round(100 * (y1 - y0) / H, 3)]
    print(n, dati[n], os.path.getsize(f'out/{n}.webp') // 1024, 'KB')
json.dump(dati, open('out/dati.json', 'w'))
# prova: tutti spostati di 8 punti in direzioni diverse sopra il fondo
prova = Image.fromarray(cv2.cvtColor(fondo, cv2.COLOR_BGR2RGB)).convert('RGBA')
sp = [(-8,-3),(2,-8),(8,-2),(-3,-8),(8,1),(-7,2),(-8,3),(7,3),(9,-1),(4,5)]
for (n, d) in zip(ordine, sp):
    l = Image.open(f'out/{n}.webp'); x, y = int(dati[n][0] * W / 100), int(dati[n][1] * H / 100)
    prova.alpha_composite(l, (max(0, x + d[0]), max(0, y + d[1])))
prova.convert('RGB').crop((0, 200, W, 1050)).save('prova.jpg', quality=88)
print('fondo', os.path.getsize('out/fondo.jpg') // 1024, 'KB')
