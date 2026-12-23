# 中文问题语义匹配

本项目用 AFQMC 金融问题对训练二分类模型。输入两个中文问题，模型判断它们是否表达相近意图。项目包含字符 TF-IDF + 余弦相似度基线、中文 BERT 微调、数据量与多随机种子实验、鲁棒性评估，以及本地双模型演示。

## 实验结果

本地测试使用 AFQMC 官方 `dev.json` 的 4,316 条有标签样本。两个模型使用相同的训练、内部验证和本地测试划分，分类阈值均由内部验证集确定。

| 方法 | 准确率 | 匹配类 F1 | Macro-F1 |
| --- | ---: | ---: | ---: |
| TF-IDF + 余弦相似度 | 60.80% | 40.21% | 55.52% |
| 微调 BERT（种子 42） | **72.52%** | **60.68%** | **69.78%** |

- BERT 使用 10%、30%、100% 训练数据时，Macro-F1 分别为 **63.99%、66.21%、69.78%**。这组实验使用同一随机种子和相同训练轮数，训练数据越多，参数更新步数也越多。
- 完整数据上，种子 42、2024、2025 的平均准确率为 **72.77%**（样本标准差 **0.22 个百分点**），平均 Macro-F1 为 **69.64%**（标准差 **0.41 个百分点**）。三个种子提供了对训练波动的初步估计。
- 交换 4,316 对真实问题的输入顺序，BERT 的判断改变率为 **10.40%–11.86%**，TF-IDF 为 **0%**。另有 160 对、8 类探索性挑战用例，标签由 AI 构造，待独立人工复核。

![TF-IDF 与 BERT 在同一测试集上的指标对比](docs/results/figures/model_comparison.png)

完整的[实验结果索引](docs/results/README.md)包含指标表、训练曲线、混淆矩阵、错误统计和鲁棒性图表。CSV 中的指标按 `0–1` 小数保存。

## 安装

以下命令适用于 Windows PowerShell。在仓库根目录运行，使用 64 位 Python 3.11。

```powershell
py -3.11 -m venv .venv
```

只运行演示，可使用 CPU 版 PyTorch。

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements_bert.txt
```

若要重新训练 BERT，请在新环境中使用下方 CUDA 12.6 安装命令，并确认 NVIDIA 驱动支持该版本。[PyTorch 安装指南](https://pytorch.org/get-started/previous-versions/#v291)

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements_bert.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

最后一条命令应输出 `True`。仅训练 TF-IDF 时，安装 `requirements_tfidf.txt` 即可。`requirements_nlp.lock.txt` 记录原 GPU 环境的完整依赖版本。

## 运行演示

从项目维护者获取训练好的模型包，将文件放到以下位置。完成下节的训练也会生成这两份模型。

```text
artifacts/
├── bert/best_model/      # 整个目录，含权重、分词器、配置和阈值
└── tfidf/model.joblib   # 向量器和阈值
```

双击 `start_demo.bat`，或执行：

```powershell
.\.venv\Scripts\python.exe -u -X utf8 demo_app.py
```

打开 [http://127.0.0.1:8501](http://127.0.0.1:8501)，输入两个中文问题，即可比较两个模型的标签、分数、阈值和耗时。模型在本地加载，演示时无需下载训练数据。

## 复现实验

从 [CLUE 的 AFQMC 数据介绍与下载页](https://github.com/CLUEbenchmark/CLUE#数据集介绍与下载-introduction-of-datasets)下载数据，解压成 `afqmc_public/train.json`、`afqmc_public/dev.json` 和 `afqmc_public/test.json`。文件按行存储 JSON 对象。官方无标签 `test.json` 仅用于生成预测。

从 [google-bert/bert-base-chinese](https://huggingface.co/google-bert/bert-base-chinese/tree/8f23c25b06e129b6c986331a13d8d025a92cf0ea)获取 `config.json`、`tokenizer_config.json`、`tokenizer.json`、`vocab.txt` 和 `model.safetensors`，放到 `models/bert-base-chinese/`。训练使用该本地目录。[文件校验值](docs/results/input_checksums.sha256)记录了本次使用的数据、划分和原始 BERT 权重。

[固定划分表](artifacts/tfidf/split_manifest.csv)随仓库提交。官方训练集去重后分为 **30,898** 条训练样本和 **3,434** 条内部验证样本。复现时保留这份划分，BERT 会直接读取它。原实验完整训练 3 轮，batch size 为 8，梯度累积 2，学习率为 `2e-5`，使用 FP16。每次训练按内部验证集 Macro-F1 选检查点，再在内部验证集上确定分类阈值。

在新克隆的仓库中按顺序执行：

```powershell
.\.venv\Scripts\python.exe -X utf8 train_tfidf.py
.\.venv\Scripts\python.exe -u -X utf8 train_bert.py
.\.venv\Scripts\python.exe -u -X utf8 run_data_experiments.py
.\.venv\Scripts\python.exe -u -X utf8 run_multiseed.py
.\.venv\Scripts\python.exe -X utf8 build_robustness_suite.py
.\.venv\Scripts\python.exe -X utf8 evaluate_robustness.py
.\.venv\Scripts\python.exe -X utf8 analyze_results.py
.\.venv\Scripts\python.exe -X utf8 summarize_stability.py
.\.venv\Scripts\python.exe -X utf8 validate_new_experiments.py
```

脚本将运行结果写入 `artifacts/`。已有模型时，可以用 `train_bert.py --output-dir artifacts/bert_run2` 为新实验指定独立目录。进一步的参数和文件说明见 [TF-IDF](README_TFIDF.md)、[BERT](README_BERT.md)和[鲁棒性实验](README_ROBUSTNESS.md)。

受github上传文件大小限制，具体权重文件请前往hugging face链接https://huggingface.co/zzzzzwb/DSI-BERT-AFQMC 获取
