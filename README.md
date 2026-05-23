# piano_movie2midi

ピアノ演奏の手元映像（動画）と対応するMIDIファイルから、左右の手を判別してピアノ大譜表のPDF楽譜を生成するツールです。

## 概要

```
手元映像 (a.mkv) ──┐
                    ├→ split_hands.py → left.mid / right.mid / piano.mid
MIDI (a.mid) ───────┘
                              ↓
                        make_score.py → piano.pdf（ピアノ大譜表）
```

- MIDIを「正」として、映像から各音符を左手・右手どちらが弾いたかを推定します
- MediaPipe Handsで両手の位置を検出し、鍵盤上のX座標境界で左右を判別します
- 楽譜はMuseScore 4でレンダリングし、ト音記号（右手）・ヘ音記号（左手）の2段ピアノ譜を出力します

---

## 必要なもの

- Python 3.11（uvで自動管理）
- [uv](https://docs.astral.sh/uv/)
- [MuseScore 4](https://musescore.org/)（`/Applications/MuseScore 4.app` にインストール済みであること）
- MediaPipe モデルファイル（後述）

---

## セットアップ

```bash
# 依存パッケージのインストール
uv sync

# MediaPipe 手検出モデルのダウンロード（初回のみ）
curl -L -o hand_landmarker.task \
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
```

---

## 使い方

### Step 1: 左右手の分離

```bash
uv run python split_hands.py <映像ファイル> <MIDIファイル>
```

例：
```bash
uv run python split_hands.py a.mkv a.mid
```

**オプション：**

| オプション | 説明 | デフォルト |
|-----------|------|-----------|
| `--output-dir` | 出力先ディレクトリ | `.`（カレント） |
| `--offset` | 映像とMIDIの時刻オフセット（秒）。省略時は自動推定 | 自動 |

**出力ファイル：**

| ファイル | 内容 |
|---------|------|
| `left.mid` | 左手のみのMIDI |
| `right.mid` | 右手のみのMIDI |
| `piano.mid` | 左右を統合した2トラックMIDI |

---

### Step 2: 楽譜PDF生成

```bash
uv run python make_score.py
```

**オプション：**

| オプション | 説明 | デフォルト |
|-----------|------|-----------|
| `--input` | 入力MIDIファイル | `piano.mid` |
| `--out` | 出力PDFファイル | `piano.pdf` |
| `--max-beats` | 音符の最大長（拍数）。サスティンによる長いタイを抑制 | `1.0`（4分音符） |

例：
```bash
# 8分音符まで（さらにスッキリした楽譜に）
uv run python make_score.py --max-beats 0.5

# タイトルを指定
uv run python make_score.py --title "曲名" --out score.pdf
```

---

## 技術的な仕組み

### 左右手の判別（split_hands.py）

1. **時刻同期** — 映像の音声とMIDIのオンセットをクロス相関で照合し、時刻オフセットを自動推定
2. **鍵盤マッピング** — 映像内の鍵盤領域を検出し、88鍵全体のX座標マップを構築
3. **手の検出** — MediaPipe HandLandmarkerで各フレームの両手を検出
   - 2手検出時のみ位置を更新（1手・0手の場合は前回値を継続使用）
   - MediaPipeのLeft/Rightラベルは使わず、X座標の左右のみで判定
4. **音符の割り当て** — 左手中心X・右手中心Xの中点を境界として、音符の鍵盤位置がどちら側かで判定

### 楽譜生成（make_score.py / fix_mscz.py）

1. MIDIのプログラム番号を変更（右手→Violin 40、左手→Cello 42）してMuseScoreに1段楽器として読み込ませる
2. MuseScoreでmscz形式に変換
3. mscxのXMLを編集して楽器名を「Piano, Right/Left Hand」に修正
4. MuseScoreでPDFに変換

`--max-beats` による音符長の切り詰めはMuseScore変換前のMIDIに適用されます（元のpiano.midは変更されません）。

---

## デバッグツール

`debug_verify.py` — 手の検出・鍵盤マッピング・時刻同期を視覚的に確認するツール。`debug/` フォルダに注釈付き画像を出力します。

```bash
# 50音符おきにサンプリング
uv run python debug_verify.py a.mkv a.mid --every 50 --offset 0.046

# 特定の1音符を確認
uv run python debug_verify.py a.mkv a.mid --note-index 100

# 特定の時間帯（40〜50秒）を確認
uv run python debug_verify.py a.mkv a.mid --time-range 40 50
```

---

## ファイル構成

```
piano_movie2midi/
├── split_hands.py        # 左右手分離メインプログラム
├── make_score.py         # 楽譜PDF生成エントリーポイント
├── fix_mscz.py           # MuseScore連携・mscx修正（make_score.pyが使用）
├── debug_verify.py       # デバッグ・検証ツール
├── hand_landmarker.task  # MediaPipe手検出モデル
├── pyproject.toml        # プロジェクト設定・依存関係
└── uv.lock               # 依存関係ロックファイル
```

---

## 依存ライブラリ

| ライブラリ | 用途 |
|-----------|------|
| mediapipe | 手の検出・追跡 |
| opencv-python | 映像フレームの読み込み・処理 |
| mido | MIDIファイルの読み書き |
| librosa | 音声オンセット検出（時刻同期） |
| numpy / scipy | 数値計算 |
| music21 | MusicXML生成（make_score内部） |
