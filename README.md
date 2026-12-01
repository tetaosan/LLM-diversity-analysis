# LLM Output Diversity Analysis

大規模言語モデル（LLM）に性格特性を与えることで、生成される回答の多様性がどのように変化するかを分析する研究プロジェクト。

## Overview

現在の生成AIは高い性能を持つ一方で、同じような質問に対して似た回答に偏ることがあります。

本研究では、人間の性格を5つの特性で表す **Big Five** をプロンプトとしてLLMに与え、性格条件によって回答の多様性がどのように変化するかを検証しています。

評価には、人間を対象とした自由連想データとの比較を用いています。

## Research Question

主に以下の問いを検証しています。

- 性格特性を与えることでLLMの出力多様性は向上するか
- Big Fiveの各性格特性によって出力傾向は変化するか
- LLMの回答は人間の自由連想とどの程度近いか
- 回答数だけでなく、意味的にも多様な回答が生成されているか

## Experimental Conditions

主に以下の条件を比較しています。

- Default  
  性格特性を与えない通常のLLM

- Random  
  性格条件をランダムに設定したLLM

- O5~N5
  Big Fiveのそれぞれの因子を際立たせた性格設定を与えたLLM

- Human  
  人間による自由連想データ

## Analysis Methods

### Information Entropy

生成された回答の頻度分布から、回答が特定の単語に偏っているかを評価します。

エントロピーが高いほど、さまざまな回答が生成されていることを示します。

### Precision / Recall

人間の自由連想データを基準として、LLMの回答との一致度を評価します。

- Precision：LLMの回答のうち、人間にも見られる回答の割合
- Recall：人間の回答をLLMがどの程度カバーしているか

### Sentence-BERT

回答された単語を意味情報を持つベクトルへ変換し、単語同士の意味的な距離を分析します。

### PCA

Sentence-BERTによって得られた高次元ベクトルを2次元に削減し、各実験条件における回答の意味的な広がりを可視化します。

## Current Findings

現在の分析では、LLMに与える性格特性によって回答の多様性が変化する傾向を確認しています。

特に、一部の性格条件では通常条件よりも回答の広がりが大きくなることが確認されています。

一方で、人間の回答方法に近い条件を設定した場合でも、必ずしも最も高い多様性が得られるわけではなく、性格特性そのものがLLMの出力に影響している可能性があります。

現在はデータを追加しながら、その原因についてさらに分析を進めています。

## Technologies

- Python
- pandas
- NumPy
- scikit-learn
- matplotlib
- PyTorch
- Transformers
- sentence-transformers
- OpenAI API
- Jupyter Notebook / Google Colab

## Repository Structure

```text
LLM-diversity-analysis/
│
├── README.md
├── requirements.txt
│
├── src/
│   ├── preprocessing.py
│   ├── entropy.py
│   ├── precision_recall.py
│   ├── embedding.py
│   └── pca_visualization.py
│
├── notebooks/
│   └── demo_analysis.ipynb
│
├── sample_data/
│   └── sample_association_data.csv
│
└── assets/
    └── pca_example.png
```

## Example Workflow

```text
Raw Data
   ↓
Data Preprocessing
   ↓
Entropy / Precision / Recall
   ↓
Sentence-BERT Embedding
   ↓
PCA Visualization
   ↓
Comparison between LLM conditions and Human data
```

## Data

実際の研究で使用しているデータには、研究目的で提供・収集されたデータが含まれるため、本リポジトリでは公開していません。

公開用には、実際のデータ構造を再現したサンプルデータを使用します。

## Security

APIキーなどの秘密情報はGitHub上には保存していません。

環境変数を利用し、以下のようなファイルは `.gitignore` で管理対象外としています。

```text
.env
data/
*.pkl
__pycache__/
.ipynb_checkpoints/
```

## Future Work

- 実験データの追加
- Big Fiveの性格特性間の関係を考慮した分析
- Sentence-BERTを用いた意味的多様性の詳細な評価
- 人間の自由連想データとの比較
- 生成AIの安全性やリスク評価への応用

## Motivation / Application

将来的には、生成AIが一つの視点だけではなく、複数の観点から回答を生成できる仕組みにつなげたいと考えています。

例えば、企業がSNSへ投稿する文章について、さまざまな受け取られ方や誤解・反発の可能性をAIが多角的に検討することで、投稿前のリスク検知などへの応用が期待できます。

## Author

Tetsuhiro Ota  
Graduate Student, Fukuoka Institute of Technology# LLM-diversity-analysis
Analysis of LLM output diversity using Big Five personality prompts
