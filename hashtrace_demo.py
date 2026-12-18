"""HashTrace-22M（研究ファイルでの名前は flat4x）の仕組みを 1 本で読むためのデモ（PyTorch、CPU で動きます）。

学習済みの重み（hashtrace/model/weights.safetensors）を読み、文章の BPB を測って、続きを生成します。
読みやすさを優先した実装で、速さは測れません。速い版は C++ のデコーダ（hashtrace/sample.py）です。

  python hashtrace_demo.py
  python hashtrace_demo.py --text "灯台は、" --generate 200

モデルの流れ（1 バイトを予測するたびに）:
  1. 直前の 2・3・4・5・6・8 バイトの並びをハッシュし、6 つの参照表から 24 次元ずつ引く
  2. それを 192 次元にして、直前 1 バイトの埋め込みに足す
  3. 幅 192 の層を 9 段通す。注意は 7 層がブロック（192 バイト）の中だけ、4 層目と 8 層目が全履歴
  4. 次の 1 バイト（256 種類と文書の終わり）の確率を出す
"""
import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

D = 192                    # 層の幅
HEADS = 3                  # 注意の頭の数（各 64 次元）
LAYERS = 9
BLOCK = 192                # 局所の注意のブロックの長さ
GLOBAL_LAYERS = (3, 7)     # 全履歴を見る層（0 から数えて 3 と 7 = 4 層目と 8 層目）
ORDERS = (2, 3, 4, 5, 6, 8)  # 参照表を引くバイト列の長さ
ROWS = 131072              # 各参照表の行数（2 の 17 乗）
ROTARY, THETA = 32, 10000.0
CAP = 24.0                 # 出力の大きさの上限（tanh で丸める）
BOS, EOS = 256, 256        # 入力では「先頭」、出力では「文書の終わり」


def table_rows(raw):
    """位置 t ごとに、直前 n バイト（raw[t-n:t]）をハッシュして参照表の行番号を返す。

    raw: (b, t) の uint8。返り値: (b, t, 6) の行番号（6 つの表を縦につないだ番号）。
    文書の先頭より前は 0 バイトとして扱う。位置 t は raw[t] 自身を見ない。
    """
    b, t = raw.shape
    prev = np.pad(raw.astype(np.uint64), ((0, 0), (8, 0)))   # 先頭の前に 0 を 8 個
    key = np.zeros((b, t), dtype=np.uint64)
    rows = []
    for j in range(max(ORDERS)):
        key |= prev[:, 7 - j:t + 7 - j] << np.uint64(8 * j)   # 1 バイト前ほど下位のバイトに
        if j + 1 in ORDERS:
            h = key * np.uint64(0x9E3779B97F4A7C15)             # 64 ビットの混ぜ合わせ
            h ^= h >> np.uint64(29)
            h *= np.uint64(0xD6E8FEB86659FD93)
            h ^= h >> np.uint64(32)
            rows.append((h & np.uint64(ROWS - 1)) + np.uint64(ROWS * len(rows)))
    return torch.from_numpy(np.stack(rows, axis=2).astype(np.int64))


def rms(x):
    return F.rms_norm(x, (x.shape[-1],), eps=1e-6)


def rotate(a, angles):
    """回転位置埋め込み。先頭 32 次元を 2 つ組で回す。"""
    pair = a[..., :ROTARY].reshape(*a.shape[:-1], -1, 2)
    r, s = pair.unbind(-1)
    cos, sin = angles.cos(), angles.sin()
    turned = torch.stack([r * cos - s * sin, r * sin + s * cos], -1).flatten(-2)
    return torch.cat((turned, a[..., ROTARY:]), -1)


def attention_mask(t, j):
    """層 j で、位置 i が位置 k を見てよいか（True = 見てよい）。

    全履歴の層は普通の因果マスク。局所の層は同じブロックの中の過去だけ。
    奇数番目の層はブロックの境目を半分（96 バイト）ずらす。
    """
    pos = torch.arange(t)
    causal = pos[None, :] <= pos[:, None]
    if j in GLOBAL_LAYERS:
        return causal
    shift = BLOCK // 2 if j % 2 else 0
    block = torch.where(pos < shift, 0, 1 + (pos - shift) // BLOCK)
    return causal & (block[None, :] == block[:, None])


def layer(w, x, x0, j, angles):
    p = f"m{j}"
    a, c = w[p + "mix"]
    x = a * x + c * x0                                          # 入力の埋め込みを各層で少し混ぜ直す
    b, t, _ = x.shape
    q, k, v = F.linear(rms(x), w[p + "qkv"]).view(b, t, 3, HEADS, 64).permute(2, 0, 3, 1, 4)
    q = rotate(rms(q), angles) * w[p + "scale"][None, :, None, None]
    k = rotate(rms(k), angles)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask(t, j))
    x = x + F.linear(y.transpose(1, 2).reshape(b, t, D), w[p + "o"])
    return x + F.linear(F.relu(F.linear(rms(x), w[p + "up"])).square(), w[p + "dn"])


@torch.inference_mode()
def forward(w, raw):
    """raw: (b, t) の uint8。返り値: 各位置で次の 1 バイトを予測するロジット (b, t, 257)。"""
    b, t = raw.shape
    y = torch.from_numpy(raw.astype(np.int64))
    before = F.pad(y[:, :-1], (1, 0), value=BOS)                # 位置 t の入力は直前の 1 バイト
    x = F.embedding(before, w["emb"])
    grams = F.embedding(table_rows(raw), w["grams"]).reshape(b, t, -1)   # 6 表 × 24 次元
    x = x0 = rms(x + F.linear(grams, w["mapping"]))
    f = torch.arange(0, ROTARY, 2, dtype=torch.float32)
    angles = torch.arange(t, dtype=torch.float32)[:, None] * torch.exp(-f * math.log(THETA) / ROTARY)
    for j in range(LAYERS):
        x = layer(w, x, x0, j, angles)
    z = F.linear(rms(x), w["head"])
    return CAP * torch.tanh(z / CAP)


def bpb(w, text):
    raw = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)[None]
    logits = forward(w, raw)
    nll = F.cross_entropy(logits[0], torch.from_numpy(raw[0].astype(np.int64)))
    return nll.item() / math.log(2)


def generate(w, prompt, n, temperature, seed):
    rng = torch.Generator().manual_seed(seed)
    out = bytearray(prompt.encode("utf-8"))
    for _ in range(n):
        logits = forward(w, np.frombuffer(bytes(out) + b"\0", dtype=np.uint8)[None])[0, -1]
        nxt = torch.multinomial(F.softmax(logits / temperature, -1), 1, generator=rng).item()
        if nxt == EOS:
            break
        out.append(nxt)
    return out.decode("utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", default="hashtrace/model/weights.safetensors")
    ap.add_argument("--text", default="灯台は、夜間や悪天候のときに船の位置を知らせるために、岬や島、港の入口などに建てられる塔である。")
    ap.add_argument("--generate", type=int, default=120, help="生成するバイト数")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    w = {k: v.float() for k, v in load_file(a.weights).items() if not k.startswith("opt.")}
    print(f"パラメータ {sum(v.numel() for v in w.values()):,}（うち参照表 {w['grams'].numel():,}）")
    print(f"BPB {bpb(w, a.text):.4f}  （{len(a.text.encode('utf-8'))} バイトの文章、低いほど良い）")
    print("生成:", generate(w, a.text, a.generate, a.temperature, a.seed))


if __name__ == "__main__":
    main()
