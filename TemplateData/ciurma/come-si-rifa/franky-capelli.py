# Aggiunge al pezzo di Franky il ciuffo azzurro che il ritaglio aveva lasciato fuori (il blu era stato preso per cielo).
import sys, numpy as np, cv2
from PIL import Image
T, OUT = sys.argv[1], sys.argv[2]
X, Y = 10, 297
P = np.array(Image.open(T + '/carica.jpg').convert('RGB'))
F = np.array(Image.open(T + '/ciurma/franky3.webp').convert('RGBA')); fh, fw = F.shape[:2]
C = P[Y:Y + fh, X:X + fw].astype(np.int32); r, g, b = C[..., 0], C[..., 1], C[..., 2]
vecchia = (F[..., 3] > 127).astype(np.uint8)
# il ciuffo: azzurro chiaro (molto verde dentro il blu), non bianco come le nuvole, solo nella zona della testa
zona = np.zeros((fh, fw), np.uint8); zona[0:150, 205:345] = 1
zona[52:150, 205:226] = 0   # fra l'orecchio e la spalla c'e' cielo, non capelli
chiaro = ((g > 105) & (b > 150) & (g - r > 55) & (r < 150)).astype(np.uint8) & zona
chiaro = cv2.morphologyEx(chiaro, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
# tiene solo i pezzi che toccano la testa gia' ritagliata (allargata di poco)
vicino = cv2.dilate(vecchia, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
n, lab, st, _ = cv2.connectedComponentsWithStats(chiaro | (vecchia & zona), 8)
tieni = np.zeros_like(chiaro)
for i in range(1, n):
    if (vecchia[lab == i]).any(): tieni[lab == i] = 1
ciuffo = cv2.morphologyEx(tieni, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
# i contorni e le ombre scure del ciuffo, attaccati a lui
scuro = ((np.maximum(np.maximum(r, g), b) < 120) | ((b > 110) & (g > 70) & (g - r > 35))).astype(np.uint8) & zona
ciuffo = ciuffo | (cv2.dilate(ciuffo, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) & scuro)
inv = (1 - (ciuffo | vecchia)).astype(np.uint8); ff = np.zeros((fh + 2, fw + 2), np.uint8); cv2.floodFill(inv, ff, (fw - 1, 0), 2); cv2.floodFill(inv, ff, (0, 0), 2)
buchi = (inv == 1).astype(np.uint8) & zona
nuova = (ciuffo | buchi) & (1 - vecchia) & zona
print('aggiunti', int(nuova.sum()), 'pixel')
out = F.copy()
a = cv2.GaussianBlur((nuova * 255).astype(np.uint8), (3, 3), 0)
out[..., :3] = np.where(nuova[..., None] > 0, P[Y:Y + fh, X:X + fw], F[..., :3])
# dove il vecchio bordo era mezzo trasparente e ora c'e' ciuffo accanto, colore del manifesto e alfa piena
bordo = (cv2.dilate(nuova, np.ones((3, 3), np.uint8)) > 0) & (F[..., 3] > 0)
out[..., :3][bordo] = P[Y:Y + fh, X:X + fw][bordo]
out[..., 3] = np.maximum(F[..., 3], np.maximum(a * (nuova > 0), (bordo * 255).astype(np.uint8)))
Image.fromarray(out).save(OUT + '/franky4.webp', quality=92, method=6)
v = Image.new('RGB', (fw * 2 + 10, fh), (255, 0, 255)); v.paste(Image.fromarray(F), (0, 0), Image.fromarray(F)); o = Image.fromarray(out); v.paste(o, (fw + 10, 0), o); v.save(OUT + '/franky4-vedi.png')
