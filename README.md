<p align="center">
  <img src="hashtrace/assets/hashtrace.svg" width="400" alt="HashTrace">
</p>

<p align="center"><strong>Efficient Byte-Level Language Modeling with Hash-Based Memory</strong></p>

<p align="center">
  <a href="https://atemoyacode-sudo.github.io/HashTrace/hashtrace/report.html">実験レポート</a> ·
  <a href="hashtrace_demo.py">PyTorch デモ</a> ·
  <a href="hashtrace/">HashTrace-22M</a> ·
  <a href="research/REPRODUCE.md">再現手順</a> ·
  <a href="LICENSE">MIT License</a>
</p>

**English abstract** — HashTrace is a byte-level language model that adds six hashed n-gram tables (the last 2, 3, 4, 5, 6 and 8 bytes) to a narrow decoder-only Transformer (width 192, 9 layers). Each table has 131,072 rows × 24 dims; at every byte the model reads one row per table, 144 values in all. The tables hold 84.6% of its 22.3M parameters.

Trained on the same ~300 MB of Japanese, English and Python as a plain 30M Transformer, HashTrace-22M lowers BPB on 18 fresh documents from 1.1306 to 1.1104 (all 3 seeds; spans matching the training data for 64+ bytes excluded). On one NVIDIA L4 it reaches the baseline's final BPB in 15.4 min instead of 54.9 min, and on one Apple M5 CPU thread it processes the same bytes 10.08× faster.

It is a small research model: not instruction-tuned, and its generated text is not coherent. The optimizer, sequence length and batch size also differ between the two models. The rest of this README is in Japanese.

## 1. Introduction

**1,887万個の重みを持つ参照表から、1バイトごとに読むのは144個。**

短い並びを表に覚えさせると、Transformer をどこまで細くできるか。

> HashTrace は、6つの参照表と幅192の decoder-only Transformer を組み合わせたバイト言語モデルです。幅512の Transformer-30M と比較するため、両モデルをそれぞれ日本語・英語・Python の計約3億バイトで学習しました。

- **予測精度**　パラメータを **26.3%** 減らし、新規18文書での未出 BPB を **1.1306 → 1.1104** に改善しました。3つの初期値すべてで BPB が下がりました。
- **学習**　NVIDIA L4 での学習スループットは **3.26倍**。基準モデルが54.9分で達した予測精度に、平均 **15.4分** で到達しました。
- **推論**　Apple M5 の CPU 1スレッドで同じバイト列を逐次処理すると **10.08倍**、M5 GPU で1件ずつ続きを生成すると **1.64〜3.68倍** の速度でした。

[図とデモを見る](https://atemoyacode-sudo.github.io/HashTrace/hashtrace/report.html) · 生成例の再生や、参照表の読み出しを試せます。

## 2. Architecture

`return x` の次に何が来るでしょうか。まず、末尾の2・3・4・5・6・8バイトをそれぞれハッシュします。たとえば、8バイトの表では `return x` が10,679番の行を選びます。

<p align="center">
  <img src="hashtrace/assets/lookup.svg" width="850" alt="return x の末尾2・3・4・5・6・8バイトで6行を選び、144次元を192次元に写して直前のバイトの埋め込みに加える。全履歴を見るのは第4層と第8層。">
</p>

- **記憶**　各表は131,072行 × 24次元。6表が全パラメータの84.6%を占めます。表の中身は学習したベクトルです。推論時に訓練文書を検索する必要はありません。
- **入力**　6本のベクトルを連結し、144次元から192次元に変換して、直前のバイトの埋め込みに足します。
- **文脈**　9層のうち7層は最大192バイトのブロック内を見ます。層によって境界を96バイトずらし、第4層と第8層でウィンドウ全体を参照します。

[基準モデルとの構成比較](figures/architecture.svg) · [ハッシュと Attention の実装](hashtrace_demo.py) · [配布モデルの設定](hashtrace/model/run.json)

## 3. Evaluation

### 参照表の容量を、行数と幅にどう配るか

1行の幅を96から24に縮め、その分だけ行数を4倍にしました。**表に使う重みはどちらも18,874,368個。毎回読む量は4分の1になり、開発用 BPB も下がりました。**

| 構成 | 行数 × 幅 | 読み出す要素数 | BPB ↓ |
| :--- | ---: | ---: | ---: |
| 表なし · `flatplain` | — | 0 | 1.2243 |
| `flat` | 32,768 × 96 | 576 | 1.1455 |
| **HashTrace-22M** · `flat4x` | 131,072 × 24 | **144** | **1.1248** |

開発用15文書、seed 7。行数と幅を同時に変えたため、それぞれ単独の効果は未確認です。[比較した全7構成](research/RESULTS.md)

### 学習データとの重複を除いても差は残るか

BPB（bits per byte）は、正解の1バイトを表すために必要な平均ビット数です。低いほど正解に高い確率を割り当てています。学習データと64バイト以上一致した範囲を除いて集計しました。

| 評価対象 | HashTrace-22M | Transformer-30M | 差の95%区間 |
| :--- | ---: | ---: | ---: |
| 検証13文書 · 879,699 B | **1.1751** | 1.1981 | −0.0271 〜 −0.0182 |
| 新規18文書 · 639,256 B | **1.1104** | 1.1306 | −0.0238 〜 −0.0165 |

補正なし、seed 7・17・27 の平均。検証13文書は開発中にも参照しました。新規18文書は同じ出典の別の部分から取り、構成を決めた後で初めて評価しました。区間は文書の選び方による変動を示します。分野別では seed 17 のコードで基準モデルがわずかに上回りました。

### 同じ BPB まで何分かかるか

<p align="center">
  <img src="figures/training.svg" width="820" alt="NVIDIA L4での学習曲線。Transformer-30M が54.9分で到達した未出BPBにHashTraceは平均15.4分で到達。">
</p>

両モデルを同じ L4 で学習し直すと、学習スループットは毎秒91,041バイトから296,894バイトに増えました。各 seed で基準モデルの最終 BPB に達する時刻を評価点の間で補間すると、平均 **39.5分** 短縮しました。学習中のピーク確保量は 5.57 GiB から 1.12 GiB に減りました。

<p align="center">
  <img src="figures/training_bytes.svg" width="820" alt="学習したバイト数ごとの未出BPBと学習率。200〜250 MBではTransformer-30Mがわずかに低く、両方が学習率を下げ終えた300 MBではHashTraceが0.0277低い。">
</p>

学習したバイト数で並べると、200〜250 MB の区間では Transformer-30M がわずかに低くなります（225 MB で最大 0.013、3 seed とも）。HashTrace は学習の 32% まで学習率を保ってから直線で下げ、Transformer-30M は cosine で早めに下げるので、途中の値は同じ条件の比較になりません。両方が学習率を下げ終えた 300 MB では、HashTrace が 0.0277 低くなりました。

| 学習したバイト数 | HashTrace-22M の時間 | BPB ↓ | Transformer-30M の時間 | BPB ↓ |
| ---: | ---: | ---: | ---: | ---: |
| 50 MB | 2.8分 | **1.3877** | 9.1分 | 1.8153 |
| 100 MB | 5.6分 | **1.3438** | 18.3分 | 1.4280 |
| 150 MB | 8.4分 | **1.3022** | 27.5分 | 1.3262 |
| 200 MB | 11.2分 | 1.2654 | 36.6分 | **1.2605** |
| 250 MB | 14.0分 | 1.2264 | 45.8分 | **1.2189** |
| 300 MB | 16.8分 | **1.1710** | 54.9分 | 1.1987 |

L4 で学習し直した seed 7・17・27 の平均です。時間は評価を除いた学習時間で、seed 間の差は0.1分未満でした。BPB は検証13文書で、学習データと64バイト以上一致した範囲を除いています。上の重複を除いた比較の表は T4 と A100 で学習したモデルの値なので、300 MB の行とは一致しません。

### CPU と GPU でどのくらい変わるか

| Apple M5 | 256 B | 1,024 B | 2,592 B |
| :--- | ---: | ---: | ---: |
| CPU · 既知入力、1スレッド、日本語 | 11.90× | 10.07× | 9.68× |
| GPU · Prefill、1件 | 2.26× | 3.51× | 4.06× |
| GPU · Decode、1件 | 1.64× | 2.27× | 3.68× |

CPU は C++・FP32 で同じ270バイトを逐次処理しました。冒頭の **10.08倍** は日本語・英語・コードの全132組の幾何平均です。GPU は MLX・FP16 で学習済みの両モデルを測定し、Decode では各モデル自身の予測を128回入力しました。速度測定は seed 7 です。

> **比較の範囲**　主な BPB 比較には T4 で学習した HashTrace と A100 で学習した Transformer を使いました。L4 での学習比較も、最適化手法、系列長、バッチ、実装が異なります。測定した速度比にはこれらの違いも含まれます。

[全 seed の結果と測定条件](research/RESULTS.md) · [実験計画](research/PLAN.md) · [L4 の学習記録](research/gcp/)

## 4. Case Study

**同じ6行を引いても、次の予測は変わります。**

次のコードで、関数 `f` の戻り値だけを変えます。3つとも入力は49バイト。`g` の末尾は同じ `return x` なので、最後の位置で読み出す144個の値はすべて同じです。

```python
def f(x):
    return x[0]

def g(x):
    return x
```

| `f` の戻り値 | `g` での次の1バイト | 予測確率 |
| :--- | :---: | ---: |
| `x[0]` | `[` | **84.5%** |
| `x.id` | `.` | **63.0%** |
| `x*10` | `*` | **63.2%** |

末尾8バイトだけでは、この3つを区別できません。先に出てきたコードが最終予測に効いていることが分かります。配布する seed 7 の重みで違いが出た例を選びました。コードの正しさを測る試験は行っていません。

<details>
<summary>PyTorch で3例の確率と行番号を再現する</summary>

次節の PyTorch デモと同じ環境で、リポジトリのルートから実行します。終端のゼロは予測対象の位置を用意するための仮の値です。

```python
import numpy as np
import hashtrace_demo as ht
from safetensors.torch import load_file

w = load_file("demo/hashtrace/model/weights.safetensors")
for suffix in ("[0]", ".id", "*10"):
    text = f"def f(x):\n    return x{suffix}\n\ndef g(x):\n    return x"
    raw = np.frombuffer(text.encode() + b"\x00", dtype=np.uint8)[None, :]
    rows = ht.table_rows(raw)[0, -1] % ht.ROWS
    p = ht.forward(w, raw)[0, -1].softmax(0)
    i = p.argmax().item()
    print(suffix, rows.tolist(), chr(i), f"{p[i]:.1%}")
```

どの入力でも、各表の0始まりの行番号は `[80148, 37612, 121007, 107418, 24138, 10679]` です。

</details>

## 5. Quick Start

[Releases の v0.1.0](https://github.com/atemoyacode-sudo/HashTrace/releases/tag/v0.1.0) から `hashtrace.zip` をダウンロードし、リポジトリのルートに置きます。学習済みの重みは ZIP に含まれます。

```bash
unzip hashtrace.zip -d demo
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python hashtrace_demo.py --weights demo/hashtrace/model/weights.safetensors
```

既定の日本語144バイトでは **1.6968 BPB** を表示し、続きを生成します。GPU は不要です。Apple Silicon Mac で高速な C++ 版を使う場合は [推論ガイド](hashtrace/README.md) を参照してください。

このモデルは次の1バイトを予測する研究用モデルです。会話用の指示学習は行っていません。実験の再現に必要な訓練データと比較モデルの重みは配布物に含めていません。

## 6. References & License

- [Byte Latent Transformer](https://arxiv.org/abs/2412.09871) と [Byte Language Models](https://arxiv.org/abs/2610.05978) は、バイト列をハッシュして入力に特徴を加える先行研究です。
- [Engram](https://github.com/deepseek-ai/Engram) とは、計算に使うモデルの幅と参照表の容量を別々に設計する発想を共有しています。HashTrace は6本のベクトルを入力で一度だけ合流させます。
- HashTrace の学習には [Muon](https://github.com/KellerJordan/Muon) と AdamW を使いました。

コード、学習済み重み、レポートは [MIT License](LICENSE) で配布します。学習データの出典は enwik8、日本語版 Wikipedia（2023-11-01）、Python 3.13 標準ライブラリです。[出典と実験の詳細](research/RESULTS.md)

