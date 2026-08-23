# vlm-basic-toolkit

Vision-Language Model(VLM)の最小構成ツールキット。画像キャプション生成・自由質問(VQA)・物体検出(バウンディングボックス)をローカルGPUで実行する。画像はサンプルとして著作権フリーの生成画像を同梱しているが、任意の画像パスを渡して使える。

対象モデルは [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)(4bit量子化)。

## 動作環境

- NVIDIA GPU (CUDA)、VRAM 11GB以上を推奨(GTX 1080 Ti で動作確認)
- Python 3.11

## セットアップ

```bash
python -m venv .venv
source .venv/bin/activate   # Windows は .venv\Scripts\activate
pip install -r requirements.txt
```

## 使い方

### 1. キャプション生成・自由質問(VQA)

```bash
cd scripts
python caption_image.py ../data/sample_image_1.png
python caption_image.py ../data/sample_image_1.png --prompt "このキャラクターの表情はどんな感情を表していますか？"
```

### 2. 物体検出(バウンディングボックス)

```bash
python detect_objects.py ../data/sample_image_1.png --out ../data/detected.png

# 検出対象を指定する場合
python detect_objects.py ../data/sample_image_1.png --objects "人物,空,建物" --out ../data/detected.png
```

Qwen2.5-VLは座標を画像の実ピクセル空間でそのまま返すため、追加のスケーリング計算は不要。検出結果は元画像に矩形とラベルを描画して保存される。

## 実行イメージ

### キャプション生成

```
$ python caption_image.py ../data/sample_image_2.png

=== Caption ===
この画像には、美しい海岸線と海が描かれています。太陽は雲の間から光を放ち、空には薄い
オレンジ色と紫色のグラデーションが広がっています。海は穏やかで、波は静かに砂浜に打ち
寄せています。砂浜は細かい粒で、光の反射で金色に輝いています。遠くには水平線があり、
海と空が融合しています。全体的に、この画像は平和で静かな雰囲気を持っています。
```

### 物体検出(5要素を同時検出)

```bash
python detect_objects.py ../data/sample_image_1.png \
    --objects "人物,髪,制服,背景の建物,空" --out ../data/detected_sample1.png
```

```
=== Raw model output ===
[
    {"bbox_2d": [123, 96, 504, 756], "label": "person"},
    {"bbox_2d": [189, 96, 504, 498], "label": "髪"},
    {"bbox_2d": [123, 214, 362, 510], "label": "制服"},
    {"bbox_2d": [0, 420, 504, 756], "label": "背景の建物"},
    {"bbox_2d": [0, 0, 504, 420], "label": "空"}
]

Saved annotated image to: ../data/detected_sample1.png
```

出力画像(`data/detected_sample1.png`):

![物体検出結果](data/detected_sample1.png)

人物・髪・制服はいずれも妥当な範囲で検出できている一方、「空」と「背景の建物」は画面を単純に上下2分割しているだけで、境界はやや大雑把。**主要な被写体ほど検出精度が高く、背景要素は粗くなりやすい**という傾向が実測でも確認できる。

## 既知の注意点

- **Windows + mmap の相性問題**: ネットワークドライブ等にモデルキャッシュを置いた環境で、7B級モデルを `from_pretrained` でロードするとセグメンテーション違反が発生することがある。本スクリプトでは `disable_mmap=True` を指定して回避している。
- **`torchvision` が別途必要**: `qwen-vl-utils` が内部で使用するため、`transformers`/`torch` だけでは動かない。
- **物体検出の粒度**: 検出対象を多く指定するほど、個々の境界の精度は粗くなる傾向がある。厳密な検出が必要な場合は対象を絞ること。

## ライセンス

このリポジトリのコード自体に付属する追加のライセンス条件はない。使用するベースモデル(Qwen2.5-VL等)のライセンスについては各自で確認すること。同梱のサンプル画像はAI生成画像であり、実在の作品・人物とは無関係。
