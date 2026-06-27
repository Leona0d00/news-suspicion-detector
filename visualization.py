import pandas as pd
import numpy as np
import jieba
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 辅助方法
def filter_outliers(df, cols):
    df_clean = df.copy()
    mask = pd.Series([True] * len(df_clean), index=df_clean.index)
    for col in cols:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        col_mask = (df_clean[col] >= lower) & (df_clean[col] <= upper)
        mask &= col_mask
    return df_clean[mask]

# 辅助方法
def get_stopwords():
    with open("ChineseStopWords.txt", 'r', encoding='utf-8') as f:
        stopwords = set([line.strip() for line in f])
    
    return stopwords

def get_hist(datas, x_names: list, x_islog: list, 
         bins=30, edgecolor='black'):
    ax_nums = len(x_names)
    assert ax_nums <= 9

    rows = int(np.ceil(np.sqrt(ax_nums)))
    cols = int(np.ceil(ax_nums / rows))
    
    fig = plt.figure(figsize=(5*cols, 4*rows))

    for i in range(len(x_names)):
        ax = fig.add_subplot(rows, cols, i+1)
        ax.hist(datas[x_names[i]], bins=bins, log=x_islog[i])
        plt.xlabel(x_names[i])
        plt.ylabel("Counts")
        plt.title(f"{x_names[i]}分布")

    plt.tight_layout()
    return fig

def get_scatter(datas, x_names: list, y_names: list, x_islog: list):
    ax_nums = len(x_names)
    assert ax_nums <= 9

    rows = int(np.ceil(np.sqrt(ax_nums)))
    cols = int(np.ceil(ax_nums / rows))
    
    fig = plt.figure(figsize=(5*cols, 4*rows))

    for i in range(len(x_names)):
        ax = fig.add_subplot(rows, cols, i+1)
        ax.scatter(datas[x_names[i]], datas[y_names[i]], alpha=0.5)
        if x_islog[i]:
            plt.xscale("log")
            plt.xlabel(x_names[i]+"_log")
        else:
            plt.xlabel(x_names[i])
        plt.ylabel(y_names[i])
        plt.title(f"{x_names[i]} VS {y_names[i]}")

    plt.tight_layout()
    return fig

def get_plot(datas, x_names: list, y_names: list, x_islog: list):
    ax_nums = len(x_names)
    assert ax_nums <= 9

    rows = int(np.ceil(np.sqrt(ax_nums)))
    cols = int(np.ceil(ax_nums / rows))
    
    fig = plt.figure(figsize=(5*cols, 4*rows))

    for i in range(len(x_names)):
        ax = fig.add_subplot(rows, cols, i+1)
        ax.plot(datas[x_names[i]], datas[y_names[i]], alpha=0.5)
        if x_islog[i]:
            plt.xscale("log")
            plt.xlabel(x_names[i]+"_log")
        else:
            plt.xlabel(x_names[i])
        plt.ylabel(y_names[i])
        plt.title(f"{x_names[i]} VS {y_names[i]}")

    plt.tight_layout()
    return fig

def get_mulheatMaps(datas, cols_names: list, annot, cmap='coolwarm'):
    fig = plt.figure()
    sns.heatmap(datas[cols_names].corr(), annot=annot, cmap=cmap)
    plt.title("特征相关性矩阵")
    return fig

def get_WCG(datas):
    stopwords = get_stopwords()

    def tokenize(text):
        words = jieba.lcut(text)
        return ' '.join([word for word in words if word not in stopwords and len(word) > 1])
    
    texts = []
    for i in range(len(datas)):
        data = datas.iloc[i]
        text = data["正文"]
        if not text:
            text = data["标题"]
        text = tokenize(text)
        texts.append(text)

    all_text = ' '.join(texts)

    font_path = "C:\Windows\Fonts\simhei.ttf"
    word_cloud = WordCloud(
        font_path=font_path,
        width=800,
        height=400,
        background_color='white',
        max_words=200,
        contour_color='steelblue',
    ).generate(all_text)

    fig = plt.figure(figsize=(10, 5))
    plt.imshow(word_cloud, interpolation='bilinear')
    plt.axis('off')
    plt.title("所有新闻词云图")
    return fig
