# 実験の再現と監査

## 入力を固定する

`byte_rethink` で実行する。研究版は元の `boxes_proto` の `data_v4`、`gpu_30m/full`、`byte_memory/gap_30m`、`raw_v3` と、兄弟フォルダ `../global_use/routing_probe/speed` およびその参照先を使用する。元資料は読み取り専用。既存の結果を上書きしないよう、再実験には必ず別の実験名、採点には未使用の出力パスを使う。環境によっては環境変数 `BOXES_PROTO` に元のフォルダを設定する。Python 3.13.9、Apple Silicon M5、ローカルのライブラリのバージョンは各 `run.json` に記録した。推論だけを使う場合は配布用フォルダの README に従えばよい。

```sh
bash build.sh
python3 -B corpus.py
python3 -B extra_data.py check
python3 -B selftest.py
python3 -B history.py
python3 -B cost.py
python3 -B train_report.py train2.json train4.json
```

- `data_v4/manifest.json` と各文書の SHA-256 を確認する。公式の未出マスクを [match.cpp](match.cpp) で再構築し、全位置を照合する。64 バイトはその並びに入る全バイトを既出とし、17 バイトは正解を末尾に置いた場合だけ一致とする。17 バイトの判定は文書ごとの冒頭 16 バイトを除く。どちらも正解を参照する事後の分類で、入力経路では使わない。
- `corpus.data_splits` で訓練 2,658 文書、開発用 15 文書、公式の 13 文書を分ける。元の Byte1 は開発用の 15 文書も既に訓練に使っているため、そこでの Byte1 との直接比較を選別に使わない。
- `independent/sources.json` は新しい 18 文書の元記事・ファイル 155 件を元のハッシュと ID で指定する。再構築は `extra_data.load()` を使用する。元の実行での分割生成は `python3 -B extra_data.py build` で行い、既存のフォルダがあるときは上書きしない。新しい資料も同じ分野・同系統の出典で、未知の言語や他分野の独立証拠にはならない。

## 学習と対照

Mac 側は [run.py](run.py) で署名付きのチェックポイントを作る。設定とコードが同じときだけ `resume.safetensors` から続ける。初期の短い試験は以下の形で再現できる。最後に `--steps 2000` を外すと 24,414 更新まで続く。MLX は AC 電源、空き容量、GPU とシステムのメモリを確認する。保存中は将来の重みと前回の復元ファイルに加えて一時ファイル分が必要。

```sh
python3 -B pilot.py three 1536 8 1,2,4,8,16
python3 -B run.py three trials/repro_three --steps 2000
python3 -B decode.py trials/repro_three partial
python3 -B run.py three trials/repro_three
```

Kaggle ではソースを [cloud/src/learn.py](cloud/src/learn.py)、[cloud/src/worker.py](cloud/src/worker.py)、[config.py](config.py) に分けた。提出時のスクリプトそのものを各 `cloud/実験名/run.py` に保存。既存の判定は再提出せずローカルファイルだけで確認できる。非公開データセットの `code.bin` は名前に反して今回はデータと分割記述だけ。ネット接続を無効にした 1 台の T4 × 2 で別々のプロセスを走らせる。同じジョブ内でデータ並列にはしない。クラウドは課金なしの割当時間を消費する。

```sh
python3 -B cloud/verify_backend.py
python3 -B cloud/read_job.py pilot
python3 -B cloud/read_job.py audit2
python3 -B cloud/read_job.py pair1 --link
python3 -B cloud/read_job.py pair2 --link
```

`read_job.py` は提出したソースと署名、入力、最終バイト数、全 100 更新区間の記録、保存した重みを確認し、`--link` で完走した結果だけを `trials/cu_形状名` にハードリンクする。書き換えず読み取り用として扱う。CPU 照合は入力全 24,414 バッチと、5 構成の短いサンプルでの出力・勾配、それに小型モデルの保存再開。GPU の通常更新と CUDA graph の近さは [audit2 の結果](cloud/audit2_validation.json) を使う。Mac と Kaggle の学習結果を厳密な同一条件とみなさない。

## 選択と評価

下は <実験> の代わりに実際のフォルダを入れて使う例。出力済みのファイルがあるなら読み出すだけでよい。数百秒かかる検査がある。速度測定中は別のベンチマークや訓練を実行しない。

```sh
R=trials/repro_three
python3 -B evaluate.py "$R" "$R/devfull.json" --post --adaptive
python3 -B dev_report.py repro_three
python3 -B span_probe.py "$R" "$R/span.json"
python3 -B intervention.py "$R" "$R/intervention.json"
```

- `evaluate.py` の無指定の評価先は開発用。元の Byte1 は `reference_post.py baseline/s7.json --seed 7` の形で各 seed を採点。窓の位置と元の各バイトの損失を確認する。
- `independent_eval.py` は同じ入力・窓に両方のモデルを適用。`--official` で既存 13 文書、それを外すと新しい 18 文書。公式と別テストの混同を避ける。採点条件を決めた後に実施する。
- `--post` は履歴を使った補正を両モデルで集計。`--adaptive` を足すと窓内での小さな出力層の更新も計算。無補正の成績は同じファイルに必ず残す。
- `bench.py` は両方とも無補正。`mixbench.py` は候補側のみ補正し、`--both` で両方を補正。`--adaptive` で出力層の更新を含める。速度は各区間の Byte1 と候補の時間比の幾何平均を取り、9 区間の最低を見る。ウォームアップ、反復、接頭辞等は [事前計画](PLAN.md) を参照。
- `latency.py` は途切れず 1 バイトずつ入力したときの遅延の追加診断。予測と状態更新を含み、定義上は Python から関数を呼ぶ部分も測る。周期の重い更新だけを抜き出した値も計算する。

```sh
python3 -B independent_eval.py "$R" "$R/paired.json" --official --post --adaptive
python3 -B evaluate.py "$R" "$R/live.json" --final --post --adaptive --device live
python3 -B bench.py "$R" "$R/bench.json"
python3 -B mixbench.py "$R" "$R/mixed.json"
python3 -B mixbench.py "$R" "$R/both.json" --both
python3 -B mixbench.py "$R" "$R/adaptive_speed.json" --adaptive
python3 -B mixbench.py "$R" "$R/both_adapt_speed.json" --adaptive --both
python3 -B independent_eval.py "$R" "independent/$(basename "$R").json" --post --adaptive
python3 -B combine.py "$R" --output summary_one.json
python3 -B combine.py "$R" --fresh --output fresh_one.json
python3 -B audit_result.py "$R" --full --out audit_one.json
```

3 seed の再現性確認は `combine.py` と `audit_result.py` に seed 7、17、27 の実験フォルダを順に渡す。文書とバイトを対応づけた差を初期値ごとに計算し、損失を平均する。複数モデルを組み合わせた推論ではない。文書を分野内で再抽出する 95% 区間に加え、初期値も同時に再抽出した参考区間、各 1 文書を外したときの範囲を出力する。初期値が 3 個、文書数も限られるので、他のコーパスに対する保証には使わない。
