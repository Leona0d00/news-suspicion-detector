# 基于BERT预训练模型的新闻可疑率检测与可视化系统

> 端到端新闻可疑率检测、数据爬取与可视化完整流水线

---

## 📖 项目简介

本项目以今日头条为数据源，搭建了一套**数据采集 → 数据清洗 → BERT模型微调 + 温度概率校准 → 模型推理 → Web可视化**的全流程方案。核心功能包括：

- **爬虫模块**：使用Selenium采集今日头条新闻（标题、正文、点赞、评论等）
- **模型训练**：基于 `bert-base-chinese` 微调二分类模型，判别新闻可疑率
- **温度校准**：采用温度缩放（Temperature Scaling）校准模型输出概率，缓解过度自信
- **可视化看板**：基于Streamlit构建交互式仪表板，支持数据预览、分布图、散点图、热力图、词云图

---

## 📁 项目结构

```
.
├── app.py                      # Streamlit 可视化主程序
├── spider.py                   # 今日头条爬虫
├── visualization.py            # 可视化函数封装
├── requirements.txt            # Python 依赖清单
├── ChineseStopWords.txt        # 中文停用词表
│
├── discriminator/
│   ├── data_solve.py           # 数据清洗与划分
│   ├── discriminator.py        # 模型训练/推理/温度校准
│   ├── data/
│   │   └── MCFEND/
│   │       └── news.csv        # ⚠️ 必需文件（仅需此文件）
│   └── train_result/           # 训练产出（模型运行后自动生成）
│
├── model/
│   └── bert-base-chinese/      # ⚠️ 预训练模型（需自行下载）
│
└── webdriver/
    └── edgedriver_win64/
        └── msedgedriver.exe    # Edge 浏览器驱动
```

> **⚠️ 重要**：`model/bert-base-chinese/` 和 `discriminator/data/MCFEND/news.csv` 为**必需文件**，需按下方指引自行获取。

---

## 🚀 项目完整性部署

### 1. 克隆项目

```bash
git clone https://github.com/Leona0d00/news-suspicion-detector.git
cd news-suspicion-detector
```

### 2. 创建虚拟环境（推荐）

```bash
# 使用 conda
conda create -n news_detect python=3.9
conda activate news_detect

# 或使用 venv
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate
```

### 3. 安装依赖

#### 3.1 基础依赖

```bash
pip install -r requirements.txt
```

#### 3.2 安装 PyTorch（根据硬件选择）

项目 `requirements.txt` 中**不包含** PyTorch，需根据实际环境手动安装。

**GPU 版本（CUDA 12.4）**：
```bash
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
```

**GPU 版本（其他 CUDA 版本）**：
请访问 [PyTorch 官网](https://pytorch.org/get-started/locally/) 获取对应命令，例如 CUDA 11.8：
```bash
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu118
```

**CPU 版本**：
```bash
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cpu
```

> **检查 CUDA 版本**：运行 `nvidia-smi` 查看 CUDA 版本，选择对应的 PyTorch 安装命令。

### 4. 下载 MCFEND 数据集（仅需 news.csv）

项目使用 **MCFEND**（Multi-source Chinese Fake News Detection Benchmark Dataset）作为训练数据集。**当前项目只需其中的 `news.csv` 文件**。

**获取方式**：

- **GitHub 仓库**：访问 [https://github.com/TrustworthyComp](https://github.com/TrustworthyComp) 查找 MCFEND 数据集，下载后解压，找到 `news.csv` 文件。
- **其他平台**：在 [Hyper.ai](https://hyper.ai) 等数据集平台搜索 "MCFEND"。

**放置位置**：
```
discriminator/data/MCFEND/news.csv
```

> **操作步骤**：下载数据集后，将解压得到的 `news.csv` 文件**复制**到 `discriminator/data/MCFEND/` 目录下（如果目录不存在，请手动创建）。其他文件（如 `social_context.csv`、`user.csv`）本项目不需要。

### 5. 下载 bert-base-chinese 预训练模型

项目依赖 Hugging Face 提供的 `bert-base-chinese` 预训练模型作为分词器和基础模型。

#### 方式一：浏览器下载（推荐）

1. 访问 Hugging Face 模型页面：https://huggingface.co/google-bert/bert-base-chinese
2. 点击 "Files and versions" 选项卡
3. 逐个下载以下文件：
   - `config.json`
   - `pytorch_model.bin`（约 400MB）
   - `tokenizer.json`
   - `tokenizer_config.json`
   - `vocab.txt`
4. 将所有文件放入 `model/bert-base-chinese/` 文件夹

#### 方式二：命令行下载（使用 huggingface-cli）

```bash
# 安装 huggingface-hub（如未安装）
pip install huggingface-hub

# 下载模型到指定目录
huggingface-cli download google-bert/bert-base-chinese --local-dir ./model/bert-base-chinese
```

若网络受限，可配置国内镜像：
```bash
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download google-bert/bert-base-chinese --local-dir ./model/bert-base-chinese
```

**放置位置**：
```
model/bert-base-chinese/
├── config.json
├── pytorch_model.bin
├── tokenizer.json
├── tokenizer_config.json
└── vocab.txt
```

> **文件夹名称必须为 `bert-base-chinese`**，否则代码无法正确加载。

---

## ▶️ 运行指南

### 1. 数据爬取（可选）

```bash
python spider.py
```
爬取结果保存为 `result.csv`，经清洗后生成 `result_dropna.csv`。

### 2. 模型训练

```bash
cd discriminator
python discriminator.py
```

训练过程：
- 自动加载 MCFEND 数据集（`discriminator/data/MCFEND/news.csv`）
- 执行数据清洗与分层划分（训练:验证:校准 = 7:2:1）
- 微调 BERT 模型（3 Epochs）
- 计算最优温度参数 T
- 对爬取的新闻进行预测，生成 `result_probs.csv`（位于项目根目录）

### 3. 启动可视化看板

```bash
streamlit run app.py
```

浏览器访问 `http://localhost:8501` 即可查看交互式数据看板。

---

## 📊 模型性能

| 指标 | 结果 |
|------|------|
| 训练轮数 | 3 Epochs |
| 验证集准确率 | **91.05%** |
| 最优温度参数 T | **1.5649** |
| 总训练时长 | ~53 分钟 |

---

## 📦 依赖清单（requirements.txt）

```txt
# 交互式开发（可选）
ipython

# 基础数据处理与可视化
numpy>=1.24.0,<2.0
pandas>=2.0.0
matplotlib>=3.7.0
pillow>=10.0.0
wordcloud>=1.9.3,<2.0
seaborn>=0.13.0,<0.14.0

# 中文分词
jieba>=0.42.1

# 网页爬虫
selenium>=4.15.0
beautifulsoup4>=4.12.0

# 深度学习生态
transformers>=4.36.0
datasets>=2.16.0
evaluate==0.4.3
accelerate>=0.26.0
scipy>=1.13.1,<1.14.0
scikit-learn>=1.3.0

# 进度条
tqdm>=4.65.0

# Web 交互式应用
streamlit>=1.25.0
```

---

## ⚠️ 注意事项

1. **Edge 浏览器驱动**：`webdriver/edgedriver_win64/msedgedriver.exe` 需与本地 Edge 浏览器版本匹配，如不匹配请前往 [Edge Driver 下载页](https://developer.microsoft.com/en-us/microsoft-edge/tools/webdriver/) 替换。
2. **中文字体**：词云图依赖 `C:\Windows\Fonts\simhei.ttf`（Windows 系统字体），其他系统需修改 `visualization.py` 中的 `font_path`。
3. **`.gitignore` 已排除**：`discriminator/data/*`、`discriminator/train_result/*`、`model/*` 等目录内容已被 `.gitignore` 忽略，需按上述指引手动补充。

---

## 📚 参考资料

- MCFEND 数据集：https://github.com/TrustworthyComp
- bert-base-chinese：https://huggingface.co/google-bert/bert-base-chinese
- Hugging Face 镜像站：https://hf-mirror.com

---

## 📝 License

MIT License