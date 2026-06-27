import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
WORK_PATH = str(Path(__file__).parent.parent)

def concat_title_content(df):
    title = df["title"] if pd.notna(df["title"]) else "无"
    content = df["content"] if pd.notna(df["content"]) else "无"
    return f"标题: {title} [SEP] 正文: {content}"

def solve():
    df = pd.read_csv(WORK_PATH + r"/discriminator/data/MCFEND/news.csv")
    df = df[df["label"] != "尚无定论"]
    df["label"] = df["label"].map({"谣言": 1, "事实": 0})

    df["text"] = df.apply(concat_title_content, axis=1)
    df = df[["label", "text", "title", "content"]]
    df.to_csv(WORK_PATH + r"/discriminator/data/solved_news.csv", index=False)

def get_data():
    df = pd.read_csv(WORK_PATH + r"/discriminator/data/solved_news.csv")

    df_tv, df_calib = train_test_split(
        df, test_size=0.1, stratify=df["label"], random_state=42
    )

    df_train, df_valid = train_test_split(
        df_tv, test_size=0.2/0.9, stratify=df_tv["label"], random_state=42
    )

    train_labels = list(df_train["label"])
    valid_labels = list(df_valid["label"])
    calib_labels = list(df_calib["label"])

    train_texts = list(df_train["text"])
    valid_texts = list(df_valid["text"])
    calib_texts = list(df_calib["text"])

    return (train_labels, valid_labels,
            train_texts, valid_texts,
            calib_labels, calib_texts,
            df)

if __name__ == "__main__":
    solve()