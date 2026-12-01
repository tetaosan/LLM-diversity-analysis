# LLM Diversity Analysis

大学院で取り組んでいる、LLMの出力多様性に関する研究で使っている分析処理の一部をまとめたリポジトリです。

研究では、LLMにBig Fiveの性格特性を与えることで、出力される連想語の多様性がどのように変わるかを調べています。

実際の研究データは公開できないため、このリポジトリでは公開用に作成したサンプルデータを使っています。

## 研究について

生成AIは同じ質問をしても、似た回答に偏ることがあります。

そこで、LLMに性格の違いを与えたら回答の幅も変わるのではないかと考え、Big Fiveの性格特性をプロンプトに加えて比較しています。

実験では主に、

- 通常のLLM
- 性格条件を変化させたLLM
- Big Fiveの各特性を強くしたLLM
- 人間の自由連想データ

を比較しています。

回答の多様性だけでなく、人間の回答とどれくらい近いのか、意味的にどのくらい広がっているのかも分析しています。

## 今入っているコード

### `entropy.py`

連想語の出現頻度からShannon entropyを計算します。

刺激語（cue）と実験条件（condition）ごとに、

- entropy
- 回答総数
- ユニークな連想語数

を出力します。

```bash
python src/entropy.py sample_data/sample_association_data.csv
```

出力先を指定する場合：

```bash
python src/entropy.py sample_data/sample_association_data.csv \
  --output entropy_results.csv
```

### `precision_recall.py`

人間の自由連想データを基準に、各LLM条件のPrecisionとRecallを計算します。

ざっくり言うと、

- Precision：LLMが出した単語のうち、人間も答えていた割合
- Recall：人間が答えた単語を、LLMがどのくらいカバーできたか

を見ています。

```bash
python src/precision_recall.py sample_data/sample_association_data.csv
```

条件ごとの平均値も表示されます。

### `pca_visualization.py`

連想語をSentence-BERTでベクトル化し、PCAで2次元に落として散布図にします。

数値だけだと分かりにくい「回答が意味的にどのくらい広がっているか」を見るために使っています。

```bash
python src/pca_visualization.py \
  sample_data/sample_association_data.csv \
  --cue 空 \
  --model MODEL_NAME
```

`MODEL_NAME`には使用するSentence-BERTのモデル名を指定します。

結果はデフォルトで、

```text
assets/pca_example.png
```

に保存されます。

## データ形式

サンプルデータはこんな形です。

```csv
cue,word,condition,frequency
空,青,human,40
空,雲,human,30
空,青,default,60
空,宇宙,bigfive,25
```

| 列 | 内容 |
|---|---|
| cue | 刺激語 |
| word | 連想語 |
| condition | 実験条件 |
| frequency | 出現回数 |

現在は `空` と `海` を使ったダミーデータを置いています。

## 構成

```text
LLM-diversity-analysis/
├── README.md
├── requirements.txt
├── sample_data/
│   └── sample_association_data.csv
└── src/
    ├── entropy.py
    ├── precision_recall.py
    └── pca_visualization.py
```

PCAを実行すると `assets/` が作成され、グラフが保存されます。

## 環境

Pythonで動かしています。

主に使っているライブラリは以下です。

```text
numpy
pandas
matplotlib
scikit-learn
sentence-transformers
torch
transformers
```

インストール：

```bash
pip install -r requirements.txt
```

## 現在の研究状況

これまでの実験では、LLMに与える性格条件によって出力の多様性が変わる傾向が見えています。

特に、一部のBig Five条件では通常条件より多様性が高くなる結果が得られています。

一方で、人間に近い条件設定にすれば単純に人間らしい多様性になるわけではなく、性格特性そのものが出力に与える影響について現在も分析しています。

今後はデータを増やしながら、エントロピーだけでなく意味的な距離なども含めて考察を深める予定です。

## この研究をどう活かしたいか

将来的には、単純に「いろいろな答えを出すAI」ではなく、複数の視点から物事を考えられるAIにつなげたいと考えています。

例えばSNS投稿について、

「この表現は別の立場の人にはどう見えるか」

「誤解や反発につながる可能性はないか」

といったリスクを複数の視点から確認する用途にも応用できるのではないかと考えています。

## 注意

実際の研究で使用している人間データや生成データは、このリポジトリでは公開していません。

また、APIキーなどの認証情報もGitHubには置かないようにしています。

## Author

Tetsuhiro Ota  
Graduate Student, Fukuoka Institute of Technology
