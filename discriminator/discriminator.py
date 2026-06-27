import numpy as np
import pandas as pd
import time
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from evaluate import load
from tqdm import tqdm
from scipy.optimize import minimize_scalar
from transformers import BertForSequenceClassification, BertTokenizerFast
from transformers import Trainer, TrainingArguments
from data_solve import get_data, concat_title_content

from pathlib import Path
WORK_PATH = str(Path(__file__).parent.parent)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
train_labels, valid_labels, train_texts, valid_texts, calib_labels, calib_tests, _ = get_data()

class NewsDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx])
                for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)
    
def train():

    tokenizer = BertTokenizerFast.from_pretrained(
        WORK_PATH + r"/model/bert-base-chinese"
    )
    train_encodings = tokenizer(train_texts, truncation=True, padding='max_length', max_length=512)
    valid_encodings = tokenizer(valid_texts, truncation=True, padding='max_length', max_length=512)

    train_dataset = NewsDataset(train_encodings, train_labels)
    valid_dataset = NewsDataset(valid_encodings, valid_labels)


    model = BertForSequenceClassification.from_pretrained(
        WORK_PATH + r"/model/bert-base-chinese"
    )
    model.to(DEVICE)
    model.train()

    optim = torch.optim.Adam(model.parameters(), lr=5e-5)

    metric = load("accuracy")
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return metric.compute(
            predictions=predictions, references=labels
        )
    
    training_args = TrainingArguments(
        output_dir=WORK_PATH+r"/discriminator/train_result/checkpoints",
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        logging_dir=WORK_PATH+r"/discriminator/train_result/logs",
        logging_steps=10,
        eval_strategy="steps",
        save_strategy="steps",
        save_steps=1000,
        eval_steps=1000,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy"
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        compute_metrics=compute_metrics,
        optimizers=(optim, None)
    )
    start_time = time.time()
    trainer.train()
    print(f'Total Training Time: '
          f'{(time.time() - start_time)/60:.2f} min')
    print(trainer.evaluate())

    output_dir = WORK_PATH + r"/discriminator/train_result/best_model"
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"模型和相应分词器已保存至: {output_dir}")

def find_best_T():
    _, logits = predict(calib_tests)
    logits = logits.detach().cpu()
    labels = torch.tensor(calib_labels, dtype=torch.long)

    def null_loss(T):
        return F.cross_entropy(logits / T, labels)
    
    res = minimize_scalar(null_loss, bounds=(0.1, 10.0), method='bounded')
    best_T = res.x
    print(f"Best Temprature: {best_T:.4f}")

def predict_one(text, T=1.0):
    best_model_dir = WORK_PATH + r"/discriminator/train_result/best_model"
    model = BertForSequenceClassification.from_pretrained(best_model_dir)
    tokenizer = BertTokenizerFast.from_pretrained(best_model_dir)
    model.eval()
    
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        logits = torch.softmax(logits / T, dim=1)
        result = logits[0, 1]
        print(f"文本风格可疑度倾向: {result:.4f}")

def predict(texts, T=1.0, batch_size=32):
    best_model_dir = WORK_PATH + r"/discriminator/train_result/best_model"
    model = BertForSequenceClassification.from_pretrained(best_model_dir)
    tokenizer = BertTokenizerFast.from_pretrained(best_model_dir)
    model.eval()
    model.to(DEVICE)
    
    _results = []
    _logits = []
    for i in tqdm(range(0, len(texts), batch_size), desc="预测进度"):
        batch_texts = texts[i:i+batch_size]
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits / T, dim=1)[:, 1]
        _results.extend(probs.cpu().tolist())
        _logits.append(logits)
    _logits = torch.cat(_logits, dim=0)
    return _results, _logits

def solve():
    datas = pd.read_csv(WORK_PATH + "/result_dropna.csv")
    datas["title"] = datas["标题"]
    datas["content"] = datas["正文"]
    datas["text"] = datas.apply(concat_title_content, axis=1)
    texts = list(datas["text"])

    probs, _ = predict(texts, T=1.5649)
    datas["可疑率"] = pd.Series(probs)
    result_probs = datas.drop(["title", "content", "text"], axis=1)
    result_probs.to_csv(WORK_PATH + "/result_probs.csv", index=False)
    print(f"包含预测的结果已保存至{WORK_PATH}/result_probs.csv")

if __name__ == "__main__":
    train()

