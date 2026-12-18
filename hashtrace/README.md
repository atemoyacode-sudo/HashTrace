<p align="center">
  <img src="assets/hashtrace.svg" width="370" alt="HashTrace">
</p>

<p align="center"><strong>HashTrace-22M &nbsp; · &nbsp; v0.1.0 &nbsp; · &nbsp; seed 7</strong></p>
<p align="center">
  <a href="report.html">実験レポート</a> ·
  <a href="sample.py">Python API</a> ·
  <a href="stream.cpp">C++ デコーダ</a> ·
  <a href="SHA256SUMS">SHA-256</a> ·
  <a href="LICENSE">MIT License</a>
</p>

**`return x` の次は、`[` か、`.` か。**

HashTrace-22M は、日本語・英語・Python で学習したバイト単位の言語モデルです。6つの表が直前の並びを表現し、幅192の Transformer がそれまでの文脈を読んで、次の1バイトを予測します。

| 総パラメータ | うち参照表 | 読み出し / B | 文脈長 |
| ---: | ---: | ---: | ---: |
| 22,318,509 | 18,874,368 | 6行 × 24要素 | 3,456 B |

## 1. Quick Start

Apple Silicon Mac、Python 3.11 以降、Xcode Command Line Tools が必要です。学習済みの重みは配布 ZIP の `model/weights.safetensors` に入っています。ZIP を展開して `hashtrace` フォルダで実行します。

```bash
shasum -a 256 -c SHA256SUMS
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bash build_predict.sh
.venv/bin/python sample.py model --prompt 'def square(x)' --bytes 32 --temperature 0
```

生成結果は JSON です。`completion` が続き、`hex` が生成したバイト列です。UTF-8 の文字の途中で終わった場合も `hex` から元のバイトを復元できます。初回の準備後はオフラインで動きます。

## 2. Same suffix, different predictions

次の2つの入力は長さも末尾8バイトも同じです。手前の関数を変えると、同じ6行を読んだモデルが別の続きを選びます。

```bash
.venv/bin/python sample.py model --prompt $'def f(x):\n    return x[0]\n\ndef g(x):\n    return x' --bytes 1 --temperature 0
.venv/bin/python sample.py model --prompt $'def f(x):\n    return x.id\n\ndef g(x):\n    return x' --bytes 1 --temperature 0
```

| 前の関数 | 最有力の1バイト | 確率 |
| :--- | :---: | ---: |
| `return x[0]` | `[` | 84.5% |
| `return x.id` | `.` | 63.0% |

上のコマンドは最有力のバイトを返します。表の確率は補正なしの `Session.next()` で測った値です。動作を説明するために選んだ2例です。

<p align="center">
  <img src="assets/lookup.svg" width="830" alt="末尾の return x が6つの参照表を通り、幅192の9層の Transformer に入る流れ">
</p>

## 3. Generation & Scoring

```bash
.venv/bin/python sample.py model --prompt '日本の首都は' --temperature 0 --bytes 60
.venv/bin/python sample.py model --score README.md
.venv/bin/python sample.py model --score README.md --post
.venv/bin/python sample.py model --score README.md --adaptive
```

- **通常**　学習済みのモデルだけを使います。出力は256種類のバイトと文書の終端です。
- **`--post`**　現在の文脈で既に見たバイト列や予測誤差で、次のバイトの確率を補正します。
- **`--adaptive`**　さらに小さな出力層を文脈内で更新します。重みファイルは変更しません。

`--score` は指定ファイル全体の BPB（bits per byte）を測ります。研究レポートの未出 BPB は学習データとの一致区間を除くため、集計対象が異なります。3,456バイトの窓が満杯になると、追加状態を破棄して直前864バイトを読み直します。重複部分の損失は二重に数えません。

## 4. Model & License

[report.html](report.html) をブラウザで開くと、参照表の行番号、学習曲線、速度と精度の比較を確認できます。

- [run.json](model/run.json) の `flat4x` は HashTrace-22M の実験名です。学習済みテンソルは `weights.safetensors` にあり、`rotation.npy` は再計算できる位置符号です。
- 学習元は enwik8、日本語版 Wikipedia（2023-11-01）、Python 3.13 標準ライブラリです。会話用の指示学習は行っていません。出力には誤りが含まれます。生成したコードは自動実行されません。
- コード、重み、レポートは [MIT License](LICENSE) で配布します。
