import os, re, json, json, random
import numpy as np
from math import exp
from scipy.cluster.vq import kmeans2
import sys

k = 10

def readjson(fn):
    with open(fn, "r") as file:
        return json.loads(file.read())

n2idx = dict()
idx2n = dict()

for name, idx in readjson('dataset/nameidx.json'):
    n2idx[name] = idx
    idx2n[idx] = name

idx2i = dict()
i2idx = dict()

n = 0
for idx in readjson('dataset/trainable.json'):
    idx2i[idx] = n
    i2idx[n] = idx
    n += 1

fets = readjson('dataset/features.json')

def nfeatures(sub):
    if not sub in n2idx or not n2idx[sub] in fets:
        raise Exception(f'subreddit {sub} not found!')
    return np.array(fets[n2idx[sub]])

def normed(v):
    return v / np.linalg.norm(v)

def makeaxis(s1, s2):
    u = sum(map(normed, map(nfeatures, s2)))/len(s2) - sum(map(normed, map(nfeatures, s1)))/len(s1)
    return u / np.linalg.norm(u)


class Compass:
    def __init__(self, quads):
        M = sum(len(subs) for _, subs in quads)

        A = np.zeros((2*M, 2*(k+1)))
        Z = np.zeros(2*M)
        weights = np.zeros(2*M)

        j = 0
        for quad, subs in quads:
            weight = 1 / len(subs)**.5

            for sub in subs:
                F = nfeatures(sub)

                A[2*j, 0:k] = F
                A[2*j, k] = 1

                A[2*j+1, k+1:2*k+1] = F
                A[2*j+1, 2*k+1] = 1

                Z[2*j] = quad[0]
                Z[2*j+1] = quad[1]

                weights[2*j:2*j+2] = weight

                j += 1

        Aw = A * weights[:, None]
        Zw = Z * weights

        Q, R = np.linalg.qr(Aw, mode='reduced')
        params = np.linalg.solve(R, Q.T @ Zw)

        self.pX = params[:k]
        self.bX = params[k]
        self.pY = params[k+1:2*k+1]
        self.bY = params[2*k+1]

    def locate(self, sub):
        F = nfeatures(sub)
        return (
            F @ self.pX + self.bX,
            F @ self.pY + self.bY
        )

compass_anchors = [
        ((-1, 1), 'communism,marxism,socialism,communism101,genzedong'.split(',')),
        (( 1, 1), 'conservative,republican,askconservatives,monarchism,traditionalcatholics'.split(',')),
        ((-1,-1), 'anarchism,anarchy101,libertariansocialism,mutualism,completeanarchy'.split(',')),
        (( 1,-1), 'anarcho_capitalism,goldandblack,libertarian,asklibertarians,ancap101'.split(','))
]
compass = Compass(compass_anchors)


def labf(x, l1, l2):
    if x < -1e-6:
        return l1
    if x > 1e-6:
        return l2
    return '---'


import matplotlib.pyplot as plt

def plot_compass(compass, subs):
    fig, ax = plt.subplots(figsize=(10, 8))

    points = []
    Mx, My = 0, 0

    for sub in subs:
        x, y = compass.locate(sub)
        points.append((sub, x, y))

        lab = f"{labf(y, 'LIB', 'AUTH')},{labf(x, 'LIJEVO', 'DESNO')}"
        print(f"r/{sub} : ({x:.3f}, {y:.3f}) - {lab}")

        Mx = max(Mx, abs(x))
        My = max(My, abs(y))

    for sub, x, y in points:
        ax.scatter(x, y, s=45)
        ax.annotate('r/' + sub, (x, y), xytext=(-15, 5),
                    textcoords='offset points', fontsize=9)

    ax.axhline(0, color='black', linewidth=0.8)
    ax.axvline(0, color='black', linewidth=0.8)

    ax.text(0.02, 0.5, 'Lijevo',
            transform=ax.transAxes, ha='left', va='center', fontweight='bold')
    ax.text(0.98, 0.5, 'Desno',
            transform=ax.transAxes, ha='right', va='center', fontweight='bold')
    ax.text(0.5, 0.98, 'Autoritarizam',
            transform=ax.transAxes, ha='center', va='top', fontweight='bold')
    ax.text(0.5, 0.02, 'Liberalizam',
            transform=ax.transAxes, ha='center', va='bottom', fontweight='bold')

    E = 2
    ax.set_xlim(-max(Mx * E, 1), max(Mx * E, 1))
    ax.set_ylim(-max(My * E, 1), max(My * E, 1))

    ax.set_xscale('symlog', linthresh=1)
    ax.set_yscale('symlog', linthresh=1)

    ax.set_aspect('equal', adjustable='box')
    ax.set_title('Politicki kompas')

    ax.grid(True, which='both', alpha=0.2)
    plt.tight_layout()
    plt.show()



plot_compass(compass, [
    'communism', 'conservative', 'anarchism', 'libertarian', 'vegan', 'antinatalism',
    'israel', 'palestine', 'israelpalestine',
    'croatia', 'bih', 'serbia', 'slovenia', 'albania',
    'wallstreetbets', 'trueunpopularopinion', 'unpopularopinion',
    'schizophrenia', 'christianity', 'truechristian', 'islam'
])





