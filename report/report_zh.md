<div class="titleblock">
<div class="courseline">JC4001 分布式系统 · 编程作业（占总评 30%）</div>
<h1 class="title">在 MNIST 上的联邦学习：<br>FedAvg 的实现及其与集中式基线对比评估</h1>
<div class="authorline">Shuai Zhang · 2026 年 12 月</div>
<div class="authorline small">代码仓库：https://github.com/GR4ffe/JC4001-Federated-Learning-MNIST-GRaf</div>
<div class="authorline small">本文件是英文报告 <code>report.pdf</code> 的中文译本，仅供阅读；图中坐标轴、图例与图题内的文字保持英文，与英文版一致。</div>
</div>

## 1. 引言

机器学习通常以集中式流水线的方式实践：把数据汇总到一处存储，在数据上训练模型，然后部署模型。许多真实系统并不符合这一模式。手机、传感器、医院或分支机构产生的数据分散在众多所有者手中，往往受到隐私法规约束，而且常常大到无法搬运或搬运成本过高。联邦学习（Federated Learning, FL）针对这一矛盾，把训练数据留在产生它的地方，只移动模型参数：客户端在本地训练，服务器汇聚各方的更新，如此循环往复（McMahan et al., 2017）。

本报告记录了在 MNIST 数据集（LeCun et al., 1998）上进行联邦学习仿真的设计、实现与评估。先以全部 60,000 张训练图像训练一个集中式卷积神经网络（CNN）作为参照；再用同一 CNN 在由 *K* 个客户端组成的模拟系统中按 Federated Averaging（FedAvg）训练。每个客户端只持有训练集的一个互不相交的子集，从当前全局模型出发在本地训练，只上传自己的模型权重，服务器按各客户端的样本数加权平均。两组实验分别考察客户端数量（*K* = 5、10、20）与数据分布（IID 与极端非独立同分布 pathological non-IID）的影响，并从最终准确率、收敛所需 epoch / 轮次与通信量三个方面与集中式基线比较。

主要结果如下：集中式基线峰值测试准确率为 99.25%，按收敛规则在第 1 个 epoch 达标。*K* = 10 的 IID 联邦学习准确率略高（99.42%），第 6 轮收敛，代价是约 40 MB 的模型交换。Pathological non-IID 划分要困难得多：测试准确率峰值只有 95.02%，第 60 轮回落到 92.47%（比 IID 低 4.40 个百分点），需要 33 轮才首次达到峰值的 99%，逐轮波动大得多，且始终未达到 99% 的绝对准确率。第 2 节介绍 FL 与 FedAvg，第 3 节系统设计，第 4 节实现，第 5 节结果与分析，第 6 节遇到的问题，第 7 节结论；附录 A 给出原论文约 500 词摘要的中文译文。

## 2. 背景

### 2.1 联邦学习

联邦学习是一种分布式设置：持有私有本地数据集的客户端在中心服务器的协调下协作训练一个共享模型（McMahan et al., 2017; Yan and Liu, 2026）。原始数据永不离开客户端，服务器只接收模型参数或由参数导出的更新。其动机有三：**隐私**（上传击键、照片或病历会形成很大的攻击面，且可能受法规禁止，而模型更新是窄得多的信道）、**通信**（某些数据源产生的数据量超过其链路所能承载）以及**数据所有权**（各方希望共享模型带来的收益，但不愿交出数据）。

FL 与数据中心式分布式训练也不同：后者数据集中存储、打乱成大小相同的 IID 分片，目标是在同构硬件上更快训练。FL 的数据分布由客户端决定（非独立同分布、不均衡），客户端数量可能很大，链路慢或时断时续（Yan and Liu, 2026）；本地计算便宜，通信才是瓶颈。

### 2.2 Federated Averaging 算法

联邦优化的目标是各本地经验风险的加权和。设 *K* 个客户端，客户端 *k* 持有 *n<sub>k</sub>* 个样本（索引集 *P<sub>k</sub>*），*n* = &sum;<sub>k</sub> *n<sub>k</sub>*，则目标为

<div class="eq">min<sub><i>w</i></sub> &nbsp; <i>f</i>(<i>w</i>) = &sum;<sub><i>k</i>=1</sub><sup><i>K</i></sup> (<i>n<sub>k</sub></i> / <i>n</i>) &middot; <i>F<sub>k</sub></i>(<i>w</i>), &nbsp;&nbsp; 其中 &nbsp; <i>F<sub>k</sub></i>(<i>w</i>) = (1 / <i>n<sub>k</sub></i>) &sum;<sub><i>i</i>&isin;<i>P<sub>k</sub></i></sub> &#8467;(<i>x<sub>i</sub></i>, <i>y<sub>i</sub></i>; <i>w</i>).</div>

FedAvg（算法 1）在本地优化与服务器端平均之间交替。第 *t* 轮，服务器选取比例为 *C* 的客户端，把当前全局模型 *w<sub>t</sub>* 发给它们；被选中的客户端用本地数据、以批大小 *B* 和学习率 &eta; 做 *E* 个 epoch 的小批量 SGD；随后服务器以返回模型的样本数加权平均替换全局模型。

<pre class="algorithm"><b>Algorithm 1: FederatedAveraging (FedAvg)</b> (after McMahan et al., 2017)
<b>Server executes:</b>
  initialise w<sub>0</sub>
  for each round t = 1, 2, ..., R do
      m &larr; max(C &middot; K, 1)
      S<sub>t</sub> &larr; random subset of m clients              <span class="cm"># here C = 1.0, so S<sub>t</sub> is all K clients</span>
      for each client k in S<sub>t</sub> do                     <span class="cm"># sequential in the simulation</span>
          w<sup>k</sup> &larr; ClientUpdate(k, w<sub>t</sub>)
      w<sub>t+1</sub> &larr; &sum;<sub>k=1</sub><sup>K</sup> (n<sub>k</sub> / n) &middot; w<sup>k</sup>
<b>ClientUpdate(k, w):</b>                                  <span class="cm"># executed on client k</span>
  for local epoch i = 1 to E do
      for each mini-batch b of D<sub>k</sub> of size B do
          w &larr; w &minus; &eta; &nabla;&#8467;(w; b)
  return w to server</pre>

*C*、*E*、*B* 控制每轮的本地计算量；*B* 取整个本地数据集且 *E* = 1 时退化为 FederatedSGD。McMahan et al. (2017) 表明，额外的本地计算把通信轮次降低 10&ndash;100 倍：其表 2 中 MNIST CNN 在 *E* = 5、*B* = 50 时于 IID 数据上只需 29 轮就达到 99% 测试准确率，而 FedSGD 需要 626 轮。

### 2.3 IID 与非 IID 数据

若每个客户端的数据集都是总体分布的 IID 样本，则 E[*F<sub>k</sub>*(*w*)] = *f*(*w*)，本地更新是全局梯度的无偏估计。真实联邦数据很少满足这一条件：手机键盘反映某个人的用词，医院的影像来自某台设备和某类病人群体。McMahan et al. (2017) 刻意构造了极端偏斜的 *pathological* MNIST 划分：100 个客户端各只拿到两个数字。在这种数据下，各客户端的本地目标指向不同方向；若干本地步使每个客户端走向自己的极小点，平均后的模型只是一个折中。这种**客户端漂移**（client drift；Yan and Liu, 2026）表现为收敛变慢、最终准确率下降、曲线更抖。FedProx（Li et al., 2020）与 SCAFFOLD（Karimireddy et al., 2020）分别用近端项或控制变量来抑制漂移；本作业使用标准 FedAvg，因此 IID 与 non-IID 之间的全部差异都只能归因于数据划分本身。

### 2.4 通信开销

每轮中每个参与的客户端下载一份完整模型并上传一份完整模型。设模型有 *P* 个 32 位浮点参数，一轮交换约 2 &middot; *K* &middot; 4*P* 字节。本文模型 *P* = 87,818，单份模型为 351,272 字节（0.335 MB）。该模型忽略传输协议开销与掉队者，并假定每个客户端每轮都上传模型。

## 3. 系统设计

### 3.1 架构

系统由一个参数服务器和 *K* 个客户端组成（图 1）。服务器持有全局模型 *w<sub>t</sub>* 与测试集；客户端 *k* 持有私有数据集 *D<sub>k</sub>*（*n<sub>k</sub>* 张图像，启动时创建一次并常驻内存）。一个通信轮次分四步：(1) **下行**：服务器把 *w<sub>t</sub>* 广播给全部 *K* 个客户端（*C* = 1.0）；(2) **本地训练**：每个客户端从 *w<sub>t</sub>* 的副本构建本地模型，用全新的 Adam 优化器训练 *E* 个 epoch，把 *w<sub>t+1</sub><sup>k</sup>* 连同 *n<sub>k</sub>* 返回；(3) **聚合**：服务器按样本数加权平均得到 *w<sub>t+1</sub>*；(4) **评估**：在完整的 60,000 张训练集与 10,000 张测试集上评估新全局模型。跨越客户端&ndash;服务器边界的只有参数与样本数。

<figure>
  <img src="figures/architecture.png" alt="System architecture" style="width: 72%;">
  <figcaption><b>图 1.</b> 模拟的联邦学习系统：一个持有全局模型的参数服务器与 <i>K</i> 个持有私有数据的客户端。下行传输 <i>w<sub>t</sub></i>；上行传输 <i>w<sub>t+1</sub><sup>k</sup></i> 与 <i>n<sub>k</sub></i>。原始训练图像永不离开客户端。</figcaption>
</figure>

### 3.2 模型

集中式基线与所有联邦实验共用同一个轻量 CNN（表 1）：两个 5 &times; 5 卷积（16、32 通道），各接 ReLU 与 2 &times; 2 最大池化，再接三层全连接，最后一层输出 10 个原始 logits；损失为交叉熵。网络共有 **87,818 个可训练参数**（416 + 12,832 + 65,664 + 8,256 + 650），以 float32 计为 351,272 字节，即 0.335 MB。

<p class="tabcap"><b>表 1.</b> 集中式基线与所有联邦运行共用的 CNN 结构。</p>

| 层 | 操作 | 输出形状 | 参数量 |
|---|---|---|---|
| 输入 | &mdash; | 1 &times; 28 &times; 28 | 0 |
| Conv1 | Conv2d(1, 16, kernel 5) + ReLU | 16 &times; 24 &times; 24 | 416 |
| Pool1 | MaxPool2d(2) | 16 &times; 12 &times; 12 | 0 |
| Conv2 | Conv2d(16, 32, kernel 5) + ReLU | 32 &times; 8 &times; 8 | 12,832 |
| Pool2 | MaxPool2d(2) | 32 &times; 4 &times; 4 | 0 |
| Flatten | 展平 | 512 | 0 |
| FC1 | Linear(512, 128) + ReLU | 128 | 65,664 |
| FC2 | Linear(128, 64) + ReLU | 64 | 8,256 |
| FC3 | Linear(64, 10)，输出原始 logits | 10 | 650 |
| **合计** | | | **87,818** |

### 3.3 数据与划分

MNIST 提供 60,000 张训练图像与 10,000 张测试图像（28 &times; 28 灰度），经 torchvision（PyTorch, 2026）下载，转为张量后按 MNIST 均值 0.1307、标准差 0.3081 归一化。测试集永不划分，留在服务器上用于全局评估。训练集被划分为两两不相交、且恰好覆盖全部 60,000 张图像的子集，这一性质对每个划分都用断言检查（第 4.2 节）。

**IID 划分。** 用带种子的排列（`numpy.random.default_rng(42)`）打乱 60,000 个索引后均分为 *K* 份：*K* = 5 / 10 / 20 时每客户端 12,000 / 6,000 / 3,000 张，每份都包含全部十个数字（大致符合总体比例）。

**Pathological non-IID 划分（K = 10）。** 索引按标签排序，每个类别分成两半，客户端 *i* 得到类别 *i* 的 half 0 与类别 (*i* + 1) mod 10 的 half 1，故每个客户端恰见两个类别。真实 MNIST 并非类别均衡（每类 5,421&ndash;6,742 张），所以每类尽可能平分（&lfloor;*n<sub>c</sub>*/2&rfloor; 与 &lceil;*n<sub>c</sub>*/2&rceil;），客户端样本数为 5,632&ndash;6,350 而非恰好 6,000；FedAvg 通过 *n<sub>k</sub>*/<i>n</i> 权重处理这种不均衡（第 6.2 节）。图 2 给出两种划分。

<figure>
  <img src="figures/data_distribution.png" alt="Class distribution across clients" style="width: 88%;">
  <figcaption><b>图 2.</b> 各客户端持有的每个数字的训练图像数：(a) IID 划分；(b) pathological non-IID 划分（<i>K</i> = 10）。在 (a) 中每个客户端每个数字各 600 张；在 (b) 中客户端 <i>i</i> 持有两个数字、各约 3,000 张。</figcaption>
</figure>

### 3.4 客户端本地训练

`Client` 对象保存编号、常驻内存的本地张量与 *n<sub>k</sub>*。其 `local_train(global_state_dict, E, B, lr)` 方法：(i) 实例化一个全新 CNN 并载入全局状态的**深拷贝**；(ii) 新建 **Adam 优化器**（Kingma and Ba, 2015），使优化器动量不跨轮保留；(iii) 在打乱的小批量（批大小 64）上迭代 *E* 遍、最小化交叉熵；(iv) 返回分离并克隆的权重及 *n<sub>k</sub>*。所有客户端在单进程的顺序 `for` 循环中依次训练，保证仿真具有确定性。

### 3.5 服务器聚合

聚合权重先归一化，*p<sub>k</sub>* = *n<sub>k</sub>* / &sum;<sub>j</sub> *n<sub>j</sub>*，再逐参数张量加权：

<div class="eq"><i>w</i><sub><i>t</i>+1</sub> = &sum;<sub><i>k</i>=1</sub><sup><i>K</i></sup> (<i>n<sub>k</sub></i> / <i>n</i>) &middot; <i>w</i><sub><i>t</i>+1</sub><sup><i>k</i></sup>, &nbsp;&nbsp; <i>n</i> = &sum;<sub><i>j</i>=1</sub><sup><i>K</i></sup> <i>n<sub>j</sub></i>.</div>

`fedavg_self_check()` 在每个实验前运行，若出现以下任一情况即报错：(i) 把同一模型的 *K* 份副本以不相等的样本数聚合后不能还原该模型（`torch.allclose`，最大绝对误差 1.5 &times; 10<sup>&minus;8</sup>）；(ii) 归一化权重之和不为 1（检验精度 10<sup>&minus;12</sup>）；(iii) 取值 2.0 与 6.0 的两个常量模型以 1:3 聚合后不等于恰好 5.0。

### 3.6 通信轮次循环

<pre class="algorithm"><b>Training protocol</b>
w<sub>0</sub> &larr; initialise CNN with seed 42                 <span class="cm"># identical starting point for every FL experiment</span>
for t = 1 to R do
    states, counts &larr; [], []
    for client in clients (sequentially) do
        state, n<sub>k</sub> &larr; client.local_train(w<sub>t</sub>, E, B, lr)
        states.append(state); counts.append(n<sub>k</sub>)
    w<sub>t+1</sub> &larr; fedavg(states, counts)
    train_loss, train_acc &larr; evaluate(model(w<sub>t+1</sub>), full 60,000-image training set)
    test_loss,  test_acc  &larr; evaluate(model(w<sub>t+1</sub>), 10,000-image test set)
    record row (t, train_loss, train_acc, test_loss, test_acc)</pre>

每轮指标写入固定列的 CSV：`round,train_loss,train_acc,test_loss,test_acc`；基线用 `epoch` 作为同样的列。损失为整个评估集上的样本加权均值，在 `eval()` 模式与推理模式下计算。

### 3.7 超参数

<p class="tabcap"><b>表 2.</b> 超参数与训练协议（所有数值都在 <code>config.py</code> 中）。</p>

| 超参数 | 取值 |
|---|---|
| 优化器（所有设置） | Adam |
| 学习率 &eta; | 1 &times; 10<sup>&minus;3</sup> |
| 小批量大小 *B*（集中式与本地） | 64 |
| 集中式 epoch 数 | 30 |
| 客户端数 *K* | 10（实验 1 另含 5 与 20） |
| 客户端参与率 *C* | 1.0（每轮全部客户端参与） |
| 本地 epoch 数 *E* | 1 |
| 通信轮数 *R* | 60（题面默认 100；统一调低，见注） |
| 服务器初始化 *w<sub>0</sub>* | 以种子 42 创建的一个 CNN；每个 FL 实验都从该 *w<sub>0</sub>* 出发 |
| 客户端优化器 | 每次本地训练新建 Adam |
| 随机种子 | 42（Python、NumPy、PyTorch） |
| 评估批大小 | 2,000 |
| 设备 | 自动：有 CUDA 用 CUDA，否则用 CPU（报告结果均在 CPU 上得到） |

*关于 R 的说明。* 题面规定 *R* 默认取 100，且只允许对所有 FL 实验统一修改并如实报告。在所用的四核笔记本 CPU 上，*K* = 10 的一轮约需 15&ndash;25 秒（对 60,000 张图像做十次本地训练，外加完整的 70,000 张图像评估），因此 *R* = 100 将超过两小时。按题面对运行时间的指引，所有 FL 实验统一取 *R* = 60；第 6.4 节给出这一决定背后的性能剖析，第 7 节将其列为局限。

### 3.8 通信与计算开销

<p class="tabcap"><b>表 3.</b> 协议隐含的每轮通信与计算开销（<i>C</i> = 1.0，<i>E</i> = 1，<i>B</i> = 64，87,818 个 float32 参数，单份模型 0.335 MB）。</p>

| 设置 | 每客户端样本数 *n<sub>k</sub>* | 每客户端每轮本地小批量数 | 每轮通信量 (MB) | 60 轮通信量 (MB) |
|---|---|---|---|---|
| FL, *K* = 5 | 12,000 | 188 | 3.35 | 201.1 |
| FL, *K* = 10 | 6,000 | 94 | 6.70 | 402.2 |
| FL, *K* = 20 | 3,000 | 47 | 13.40 | 804.4 |

每轮每客户端交换 2 &times; 0.335 MB，故每轮通信量为 0.670 &times; *K* MB。增加客户端并不改变每轮的总训练量（60,000 张图像、938 个小批量），但把它拆成更短的本地训练——每客户端 188、94、47 个小批量——而通信量随 *K* 翻倍而翻倍。另外，每轮评估还要跑 70,000 次前向传播，差不多占一轮时间的四分之一。

## 4. 实现

### 4.1 仓库结构

项目用 Python 与 PyTorch（Paszke et al., 2019）编写，绘图用 matplotlib，CSV 处理用 pandas。

<pre class="tree">/
├── README.md            overview, install/run instructions, results summary, figure ↔ CSV map
├── requirements.txt     torch, torchvision, numpy, matplotlib, pandas
├── .gitignore           data/, __pycache__/, .venv/, *.pt, smoke-test outputs, course materials
├── main.py              one-click entry point (--quick, --stage)
├── config.py            all hyper-parameters and output paths
├── src/
│   ├── data.py          MNIST loading, IID and non-IID partitions, validation
│   ├── model.py         the CNN (87,818 parameters)
│   ├── client.py        Client class: deep-copied local model, fresh Adam, local training
│   ├── server.py        FedAvg aggregation, weight normalisation, self-checks
│   ├── centralized.py   centralised baseline training loop
│   ├── federated.py     client construction and the communication-round loop
│   └── utils.py         seeding, device, evaluation, CSV helpers, all plots
├── results/             CSV files and run_metadata.json produced by the reported run
├── figures/             PNG figures (200 dpi) produced by the reported run
└── report/              report.md (source), report.pdf, build_pdf.py, figures/ (copies)</pre>

### 4.2 关键实现细节

**张量独立性。** 每个客户端用 `copy.deepcopy(global_state_dict)` 构建本地模型，返回 `{k: v.detach().cpu().contiguous().clone() for ...}`；`fedavg()` 为每个参数分配新的零张量并把加权后的客户端张量累加进去，因此任何状态都不会被原地修改或在模型之间共享。`.contiguous()` 调用很关键：模型为了速度使用 channels-last 内存格式，而 channels-last 的卷积权重在标准布局下并不连续，若不转换，该布局会泄漏进服务器的 state dict。

**加权平均。** `fedavg_weights()` 用 float64 一次性归一化样本数并检查权重之和为 1；`fedavg()` 校验参数键与形状，逐张量累加 &sum;<sub>k</sub> *p<sub>k</sub>w<sub>k</sub>*。第 3.5 节的自检在训练前运行并打印结果。

**随机种子与可复现性。** `set_seed(42)` 为 Python、NumPy 与 PyTorch 设种子；每个实验都会重设种子，`run_federated()` 在该种子下创建初始 CNN，因此每个 FL 实验都从相同的 *w<sub>0</sub>* 与相同的随机数状态出发（第 6.5 节）。

**划分校验。** `validate_partition()` 检查 60,000 个训练索引是否恰好各被覆盖一次且无重复、客户端样本数是否符合预期、IID 客户端是否都见到十类，以及 non-IID 客户端 *i* 是否恰好持有类别 {*i*, (*i* + 1) mod 10} 且半份计数符合预期。每个划分都会打印一行摘要：

<pre class="log">[check] IID (exp1), K=10   K=10  union=60000 (each training index covered exactly once, no overlap)
        n_k=[6000, ..., 6000]  classes/client=[10, ..., 10]  -> PASS
[check] non-IID (pathological), K=10  union=60000  n_k=[6332, 6350, 6045, 5986, 5632, 5669, 6092, 6058, 5900, 5936]
        classes/client=[2, 2, 2, 2, 2, 2, 2, 2, 2, 2]  -> PASS</pre>

**设备与输出。** `get_device()` 有 CUDA 时选 CUDA，否则回退 CPU；报告结果在 CPU 上以四线程、channels-last 布局与 2,000 的评估批大小得到（第 6.4 节）。每个阶段都立即写出 CSV，最后阶段通过重新读取这些 CSV 重建全部图表与对比表，因此报告中的数字不会偏离已保存的结果。

### 4.3 运行方式

执行 `pip install -r requirements.txt` 后，一条命令即可复现全部研究：

<pre class="cmd">python main.py                # full run: download -> baseline -> Exp1 -> Exp2 -> comparison -> figures
python main.py --quick        # smoke test (2 epochs, 3 rounds); writes to results_quick/ and figures_quick/
python main.py --stage exp1   # one stage: centralized | exp1 | exp2 | compare | figures
python main.py --stage figures  # rebuild all PNG figures from results/*.csv</pre>

`--quick` 不会触碰 `results/` 或 `figures/`。在 PyCharm 中对 `main.py` 点 Run 即运行完整流程；程序会打印划分检查、FedAvg 自检、逐 epoch / 逐轮进度以及 Part 5 对比表。

### 4.4 实测运行时间

完整运行（30 个集中式 epoch、实验 1 的三个客户端数、实验 2 的 non-IID 臂，各 60 轮）在第 6.4 节所述笔记本（四线程 CPU，无 GPU）上耗时 **94.3 分钟**：集中式基线 13.3 分钟；实验 1 在 *K* = 5、10、20 时分别 21.4、20.9、18.9 分钟；实验 2 的 non-IID 臂 19.4 分钟；数据加载、对比与作图合计约半分钟（共 5,659 秒，记录在 `results/run_metadata.json`）。*K* = 10 的联邦轮次约 20 秒（约 15 秒本地训练、5 秒评估）；集中式 epoch 约 27 秒。

## 5. 结果与分析

### 5.1 协议、指标与收敛规则

研究共六次运行：集中式基线（30 epochs）；实验 1 在 IID 数据上取 *K* = 5、10、20（各 60 轮）；实验 2 在 *K* = 10 下比较 IID 与 pathological non-IID（各 60 轮，其中 IID 臂即实验 1 的 *K* = 10 运行）。每个 epoch 或每轮之后，都在完整的 60,000 张训练集与 10,000 张测试集上评估全局模型。按题面约定，收敛相对于各次运行自身的峰值测试准确率定义：收敛步是测试准确率首次达到该峰值 99% 的 epoch 或轮次。Part 5 表的“Final test accuracy”列给出的就是该峰值；若最后一个 epoch 或轮次低于峰值，正文同时给出末值。“Equivalent full-data passes”把集中式每个 epoch 计为 1 遍、联邦每轮计为 *E* 遍；“Approx. communication (MB)”按 87,818 &times; 4 &times; *K* &times; 2 &times; 轮数 / 1024<sup>2</sup> 计算。

### 5.2 集中式基线

<figure>
  <img src="figures/centralized_curves.png" alt="Centralised baseline curves" style="width: 75%;">
  <figcaption><b>图 3.</b> 在全部 60,000 张训练图像上训练的集中式 CNN：训练集与测试集的准确率（左）和交叉熵损失（右）随 epoch 的变化（数据：<code>results/centralized.csv</code>）。</figcaption>
</figure>

训练准确率从第 1 个 epoch 的 98.50% 升到第 30 个 epoch 的 99.89%；测试准确率第 4 个 epoch 即升至 99.08%，此后在 98.88%&ndash;99.25% 之间波动，**第 23 个 epoch 达到峰值 99.25%**，最后为 99.10%。损失子图解释了准确率曲线的形状：测试损失在第 4 个 epoch 达到最小值 0.027，随后一路上升到第 30 个 epoch 的 0.058，而训练损失从 0.014 降到 0.004。大约从第 5 个 epoch 起，模型拟合的是训练集而不是数据分布，再多的 epoch 对测试集已无收益。按收敛规则，基线在第 1 个 epoch（98.59%）就达到了峰值的 99%（98.26%），所以记录的收敛步为 1；按绝对标准，它第 4 个 epoch 首次超过 99.0%（99.08%），30 个 epoch 中有 22 个高于 99.0%。第 1 个 epoch 即“收敛”反映的是规则而非模型：以自身峰值的相对距离为标准的规则，会偏爱起点就接近最终准确率的模型。

### 5.3 实验 1：客户端数量

<div class="figgrid">
  <div class="subfig"><img src="figures/exp1_accuracy.png" alt="Exp1 training accuracy"><div class="subcap">(a) 训练准确率</div></div>
  <div class="subfig"><img src="figures/exp1_loss.png" alt="Exp1 training loss"><div class="subcap">(b) 训练损失</div></div>
  <div class="subfig"><img src="figures/exp1_test_accuracy.png" alt="Exp1 test accuracy"><div class="subcap">(c) 测试准确率</div></div>
  <div class="subfig"><img src="figures/exp1_test_loss.png" alt="Exp1 test loss"><div class="subcap">(d) 测试损失</div></div>
</div>
<p class="figcap"><b>图 4.</b> 实验 1（IID，<i>E</i> = 1，<i>R</i> = 60）：<i>K</i> = 5、10、20 时训练与测试准确率、损失随通信轮次的变化（数据：<code>results/exp1_k5.csv</code>、<code>exp1_k10.csv</code>、<code>exp1_k20.csv</code>）。</p>

<p class="tabcap"><b>表 4.</b> 实验 1（IID，<i>E</i> = 1，<i>R</i> = 60）：各客户端数在若干轮次的测试准确率、峰值准确率、收敛与通信开销。</p>

| *K* | *n<sub>k</sub>* | 第 1 轮测试准确率 | 第 10 轮测试准确率 | 第 30 轮测试准确率 | 峰值测试准确率（轮次） | 收敛轮数 | 收敛前通信量 (MB) | 60 轮通信量 (MB) |
|---|---|---|---|---|---|---|---|---|
| 5 | 12,000 | 94.79% | 99.23% | 99.34% | 99.45% (40) | 3 | 10.05 | 201.00 |
| 10 | 6,000 | 88.08% | 98.96% | 99.30% | 99.42% (54) | 6 | 40.20 | 402.00 |
| 20 | 3,000 | 78.75% | 98.57% | 99.25% | 99.35% (47) | 9 | 120.60 | 804.00 |

三个系统到第 60 轮时的测试准确率基本相同——*K* = 5、10、20 分别为 99.34%、99.31%、99.35%，相差仅 0.04 个百分点——但到达的速度与通信代价差别很大。顺序在第 1 轮就已显现：*K* = 5 为 94.79%，*K* = 10 为 88.08%，*K* = 20 为 78.75%（图 4a、表 4）。在 *E* = 1、*C* = 1.0 下，每轮都处理同样的 60,000 张图像（938 个大小为 64 的小批量），但分工不同：*K* = 5 时每个客户端在 12,000 个样本上做 188 步本地 Adam，*K* = 10 时在 6,000 个样本上做 94 步，*K* = 20 时在 3,000 个样本上做 47 步。本地步数越少，单个客户端的模型在一轮内离开 *w<sub>t</sub>* 的距离越短；平均 20 个这样的模型，不如平均 5 个各走了四倍步数的模型前进得多。

收敛轮数也按同一顺序——3、6、9——而每轮通信量随 *K* 线性增长（3.35、6.70、13.40 MB）。于是达到自身峰值的 99% 所需通信量：*K* = 5 为 10.05 MB，*K* = 10 为 40.20 MB，*K* = 20 为 120.60 MB——同样的最终准确率，通信量相差十二倍；跑满 60 轮的故事相同（201、402、804 MB）。另有两个补充观察。其一，第 60 轮时训练准确率分别为 99.98%、99.93%、99.72%，说明剩余误差主要来自泛化而非优化。其二，*K* = 5 的测试损失（0.043）高于 *K* = 10（0.030）与 *K* = 20（0.022），尽管准确率几乎相同：每客户端本地步数越多，模型越贴合本地数据，而只平均五个模型带来的平滑作用更弱。可见在 IID 数据上，*K* 不改变 FedAvg 能达到的准确率，却强烈改变达到它所需的通信量。

### 5.4 实验 2：IID 与 pathological non-IID 数据

<div class="figgrid">
  <div class="subfig"><img src="figures/exp2_accuracy.png" alt="Exp2 training accuracy"><div class="subcap">(a) 训练准确率</div></div>
  <div class="subfig"><img src="figures/exp2_loss.png" alt="Exp2 training loss"><div class="subcap">(b) 训练损失</div></div>
  <div class="subfig"><img src="figures/exp2_test_accuracy.png" alt="Exp2 test accuracy"><div class="subcap">(c) 测试准确率</div></div>
  <div class="subfig"><img src="figures/exp2_test_loss.png" alt="Exp2 test loss"><div class="subcap">(d) 测试损失</div></div>
</div>
<p class="figcap"><b>图 5.</b> 实验 2（<i>K</i> = 10，<i>E</i> = 1，<i>R</i> = 60）：IID 与 pathological non-IID 数据下训练与测试准确率、损失随通信轮次的变化（数据：<code>results/exp2_iid.csv</code>、<code>results/exp2_noniid.csv</code>）。</p>

<p class="tabcap"><b>表 5.</b> 实验 2（<i>K</i> = 10，<i>R</i> = 60）：IID 与 pathological non-IID 数据。</p>

| 指标 | IID（*K* = 10） | non-IID（*K* = 10） |
|---|---|---|
| 第 1 轮测试准确率 | 88.08% | 37.72% |
| 第 10 轮测试准确率 | 98.96% | 79.51% |
| 第 20 轮测试准确率 | 99.28% | 89.88% |
| 第 40 轮测试准确率 | 99.38% | 94.87% |
| 峰值测试准确率（轮次） | 99.42% (54) | 95.02% (57) |
| 末轮测试准确率（第 60 轮） | 99.31% | 92.47% |
| 收敛轮数（峰值的 99%） | 6 | 33 |
| 第 21&ndash;60 轮测试准确率平均绝对变化 | 0.04 pp | 1.17 pp |
| 最大单轮跌幅 | &minus;0.11 pp | &minus;14.33 pp |
| 第 41&ndash;60 轮测试准确率极差 | 0.14 pp | 4.44 pp |

IID 曲线重复第 5.3 节的行为：准确率从第 1 轮的 88.08% 平滑上升到第 9 轮的 99.0%，第 54 轮达到峰值 99.42%，末轮 99.31%，测试损失稳定在 0.02&ndash;0.03 左右。non-IID 曲线形状完全不同：第 1 轮 37.72%，第 2 轮先*跌*到 23.39%——十个刚专精于两个数字的模型平均之后，反而不如它们的出发点——随后以锯齿状攀升：第 10 轮 79.51%，第 20 轮 89.88%，第 40 轮 94.87%。第 57 轮达到峰值 95.02%，第 60 轮回落到 92.47%，始终未达到 99% 的绝对准确率，最终比 IID 低 4.40 个百分点，比集中式基线低 4.23 个百分点。

不稳定性与差距同样说明问题。第 21&ndash;60 轮中，IID 测试准确率平均每轮变化 0.04 个百分点，最后 20 轮始终落在 0.14 个百分点的带宽内；non-IID 平均每轮变化 1.17 个百分点——约为前者的三十倍——最后 20 轮在 4.44 个百分点的范围内摆动，其中第 49&ndash;50 轮下跌 3.8 个百分点，第 57&ndash;60 轮下跌 2.3 个百分点。训练准确率（图 5a）与训练损失（图 5b）出现同样的起伏，可见这不是评估造成的假象，而是优化过程本身在振荡。

其机制是客户端漂移。每个客户端只见到两个数字，以 1 &times; 10<sup>&minus;3</sup> 的学习率在约 6,000 个样本上做 94 步本地 Adam，会把模型强烈地推向“两数字专家”。服务器把十个专家平均时，每个数字由拥有它的两个客户端代表，但共享的卷积特征被拉向十个不同方向，平均结果只能是折中。下一轮各客户端从这个折中出发，再次奔向自己的两个数字，抵消上一轮在其余八个数字上取得的部分进展。因此每轮净进展小而嘈杂：它仍会积累，但带有一个随划分异质性增大而增大的负向分量。在 IID 情况下，每个客户端的更新是全局梯度的无偏（虽然嘈杂）估计，平均十个会抵消噪声而不是放大噪声。这一模式与课程课件对客户端漂移的讨论一致（Yan and Liu, 2026），也与 McMahan et al. (2017) 在 pathological MNIST 划分上报告的长得多的训练安排相符（其 CNN 上 334 轮对 29 轮）。

non-IID 运行也暴露了收敛规则的局限：它的峰值（第 57 轮 95.02%）是一条振荡曲线上的有利尖峰，峰值的 99%（94.07%）在第 33 轮（94.27%）首次达到，而末轮只有 92.47%。第 33 轮“收敛”更多说明曲线何时第一次碰到它后来的最大值，而非形成了稳定平台；因此峰值与收敛轮都应视为乐观估计：到第 60 轮模型仍未收敛，而在运行时间预算内延长 *R* 并不可行（第 6.4 节）。

### 5.5 Part 5：与集中式基线的比较

<p class="tabcap"><b>表 6.</b> 三种设置的对比（与 <code>results/comparison.csv</code> 完全一致，由 <code>main.py</code> 从结果 CSV 生成）。</p>

| 设置 | Final test accuracy | 收敛所需 epoch / 轮数 | 等效全量数据遍数 | 近似通信量 (MB) |
|---|---|---|---|---|
| Centralized | 99.25% | 1 | 1 | 0.00 |
| FL-IID (K=10) | 99.42% | 6 | 6 | 40.20 |
| FL-non-IID (K=10) | 95.02% | 33 | 33 | 221.10 |

*收敛规则：各次运行峰值测试准确率的 99%，首个达到的 epoch / 轮次。“Final test accuracy”取峰值测试准确率；末 epoch / 末轮的值分别为 99.10%（集中式）、99.31%（FL-IID）、92.47%（FL-non-IID）。*

<figure>
  <img src="figures/comparison_bar.png" alt="Comparison of final test accuracy" style="width: 45%;">
  <figcaption><b>图 6.</b> 集中式基线、IID 数据 FedAvg 与 pathological non-IID 数据 FedAvg 的最终（峰值）测试准确率（<i>K</i> = 10）。数据：<code>results/comparison.csv</code>。</figcaption>
</figure>

**准确率。** 在 IID 数据上，*K* = 10 的 FedAvg 与集中式基线相当：峰值测试准确率 99.42% 对 99.25%（+0.17 个百分点），末轮值（99.31%）也高于基线的末 epoch 值（99.10%）。这与 McMahan et al. (2017) 的观察一致——模型平均可以起到正则化作用：联邦运行结束时的测试损失更低（0.030 对 0.058），而集中式模型从第 4 个 epoch 起就已在过拟合（第 5.2 节）。不过两者的计算量并不对等：30 个集中式 epoch 是 30 遍全量数据，60 个联邦轮是 60 遍，联邦模型见到的数据也更多。在 non-IID 数据上，联邦模型比基线低 4.23 个百分点，比自己的 IID 版本低 4.40 个百分点；既然同一协议在 IID 上并无损失，这一差距应归因于划分的异质性而非联邦本身。

**速度。** 按约定规则，基线在 epoch 1 收敛，FedAvg-IID 在第 6 轮，FedAvg-non-IID 在第 33 轮；换算成全量数据遍数是 1、6、33（*E* = 1）。第一个数字对基线有利（第 5.2 节）：按绝对准确率，基线第 4 个 epoch 首次超过 99.0%，IID 联邦模型在第 9 轮。两种读法下，IID 联邦系统都比集中式需要更多遍数，因为联邦的一轮把同样的 938 个小批量分散到十个模型上再平均，而不是对单个模型顺序做 938 步。non-IID 系统要慢得多：33 遍才到峰值的 99%，超过 60 遍仍未达到 99% 的绝对准确率。

**通信。** 基线训练过程中不交换任何东西。FedAvg-IID 满足收敛判据需 40.20 MB（6 轮），跑满 60 轮需 402.00 MB；FedAvg-non-IID 需 221.10 MB（33 轮）。单份模型只有 0.335 MB，因此总量在绝对意义上不大，但它换来 FL 的定义性属性：没有任何训练图像离开其客户端。在偏斜数据上，这一属性是否值得 4.23 个百分点的准确率损失和明显不稳定的曲线，正是这些实验提出的实际问题，也正是 FedProx 与 SCAFFOLD 试图回答的问题。

## 6. 挑战与反思

搭建这套仿真时遇到了一些伪代码里看不到的问题；本节记录耗时最多的五个，以及暴露它们的证据和所采取的修正。

### 6.1 没有 PyTorch 的 Python 环境

笔记本默认解释器是 Python 3.14，其中没有安装 PyTorch。与其改动系统安装，不如在项目内创建一个 Python 3.12 虚拟环境，并在其中安装 CPU 版 PyTorch（torch 2.16.0+cpu、torchvision 0.29.2+cpu），解释器位于仓库之外。README 记录了经过测试的版本与安装命令；代码在有 CUDA 时使用 CUDA，否则回退 CPU。

### 6.2 按题面无法构造出 non-IID 划分

题面规定：把 60,000 张训练图像按标签排序，每个“6,000 张”的类别平分成两个 3,000 的半份，客户端 *i* 得到类别 *i* 的 half 0 与类别 (*i* + 1) mod 10 的 half 1，使每个客户端恰好持有 2 &times; 3,000 = 6,000 张。最初的实现严格断言这一点——结果第一次运行就失败，客户端样本数为 [6332, 6350, 6045, 5986, 5632, ...]。问题不在划分代码：统计 MNIST 训练标签发现，十个类别并非各 6,000 张，而是在 5,421（数字 5）到 6,742（数字 1）之间，总计 60,000 张。因此在不丢弃图像（破坏全覆盖）或不跨类挪动图像（破坏“恰两类”）的前提下，类别无法被分成两个恰好 3,000 的半份。

最终按最接近的算术实现：每个类别分为 &lfloor;*n<sub>c</sub>*/2&rfloor; 与 &lceil;*n<sub>c</sub>*/2&rceil; 张，类别 *i* 的 half 0 与类别 (*i* + 1) mod 10 的 half 1 分给客户端 *i*，全部 60,000 张恰好各用一次。客户端样本数于是在 5,632&ndash;6,350 之间变化——这其实是更真实的联邦场景（真实客户端很少均衡），FedAvg 的 *n<sub>k</sub>*/<i>n</i> 加权正是为此设计。校验器改为断言结构契约（恰好覆盖一次、无重叠、客户端 *i* 恰持类别 {*i*, (*i* + 1) mod 10} 且半份计数符合预期），而不再断言一个常数样本数。教训是：题面里的算术是对数据的假设，在把它变成断言之前应先拿数据核对。

### 6.3 保持“同起点、无别名”不变量

FedAvg 仿真可能悄无声息地出错：若服务器把 state dict 交给客户端、客户端又原地训练这些张量，则在聚合开始前“全局”模型就已经变了；若各客户端模型共享存储，顺序循环的次序会改变结果。三条措施杜绝了这些问题：每次客户端调用都用 `copy.deepcopy(global_state_dict)` 构建全新模型并配新 Adam 优化器；返回的 state dict 是分离、克隆、标准布局的张量；服务器为每个平均后的参数分配新的零张量。该不变式在每次运行前都被构造性地检验：五份不相等样本数的相同副本聚合后须还原为同一模型，误差 1.5 &times; 10<sup>&minus;8</sup>（float32 舍入）；权重之和在 10<sup>&minus;12</sup> 内为 1；手算的加权均值精确成立。

### 6.4 CPU 性能剖析与下调 R 的决定

四核笔记本 CPU（Intel i7-1165G7，4 核 8 线程，16 GB 内存）上的训练开销是主要成本。第一个端到端版本使用 PyTorch 默认的 8 线程与标准内存布局；早期冒烟测试中单个 *K* = 10 轮耗时 23&ndash;49 秒，推算整套矩阵要两个半小时以上，*R* = 100 不现实。对单个客户端的一次遍历（6,000 个样本、94 个大小为 64 的小批量）做剖析，定位了原因：在这种小网络上 8 线程反而比 4 线程慢（约 2.6 秒对约 1.6&ndash;1.7 秒），改用 channels-last 后同一次遍历降到约 1.2 秒；评估用 2,000 的批大小配合 `torch.inference_mode()`，对全部 70,000 张图像耗时约 4&ndash;6 秒。线程数固定为 4、各划分常驻内存后，一个 *K* = 10 轮通常在 15&ndash;25 秒，其中约四分之一是评估。

按这个速度，*R* = 100 的完整矩阵仍会超过两小时（五个 FL 运行；按题面允许把 *K* = 10 的 IID 运行复用于实验 2 后是四个）。按题面对运行时间的指引，所有联邦运行统一把 *R* 降为 60。这一取舍记录在表 2 与第 7 节：到第 60 轮 IID 运行早已收敛，而 non-IID 运行仍在缓慢改善，因此它的最终准确率与收敛轮应视为“再多通信能换来什么”的下界。还有一条题面没写的实际经验：对批大小 64 的小 CNN，CPU 线程并非越多越快；把本地训练时间与评估时间分开计时，才让瓶颈显现出来。

### 6.5 可复现性与实验之间的精确一致

Python 的 `random`、NumPy 与 PyTorch 都以 42 为种子；每个实验在构建 *w<sub>0</sub>* 之前重设种子，因此每个 FL 运行从相同权重出发、以相同顺序消耗 torch 随机流（包括 DataLoader 的打乱）。IID 划分使用独立的 `numpy.random.default_rng(42)`，与此前消耗了多少 torch 随机数无关。这套做法由协议本身检验：实验 2 的 IID 臂与实验 1 的 *K* = 10 臂配置、划分与种子完全相同，而题面允许二者是同一次运行；`main.py` 从 *K* = 10 运行写出 `exp2_iid.csv`，并检查两个文件数值完全相同（零容差 `allclose`），打印 `PASS`。仍有一点保留：CPU 浮点归约可能依赖线程数，核数不同的机器在末几位上可能有差异；为此线程设置在 `config.py` 中固定。

## 7. 结论与局限

### 7.1 结论

本作业在 MNIST 上完整实现了 FedAvg 联邦学习仿真，并在相同模型、优化器与评估设置下与集中式基线比较。协议不变量由构造保证（不相交的划分恰好覆盖 60,000 张图像、深拷贝的客户端模型、每轮新建优化器、通过自检的逐参数加权平均），整套研究可在四核 CPU 上用 `python main.py` 在 94 分钟内复现。结果支持三点结论。第一，在 IID 数据上 FedAvg 达到与集中式相同的准确率：*K* = 10 时峰值 99.42% 对 99.25%，代价是 40 MB 的模型交换。第二，客户端数量改变的是收敛成本而非能达到的准确率：*K* = 5、10、20 最终都在 99.31%&ndash;99.35% 之间，但达到峰值 99% 所需轮数从 3 增至 6 再到 9，所需通信量增长十二倍（10.05 MB 到 120.60 MB）。第三，pathological non-IID 数据才是难点：每客户端只持两个数字时，模型峰值 95.02%（比 IID 低 4.40 个百分点），到第 60 轮准确率仍会逐轮摆动数个百分点，且始终无法接近 IID 曲线——这是客户端漂移的清晰例证。客户端数据较同质时 FedAvg 的承诺成立；付出准确率、稳定性与通信代价的是异质性，而非联邦本身。

### 7.2 局限

有若干局限限制以上结论。客户端在单进程内以同步轮次、*C* = 1.0 仿真：没有网络延迟、客户端抽样、掉队者、故障或硬件异质性。考察的 non-IID 只有 pathological 两类划分；更平滑的异质划分（如 Dirichlet(*&alpha;*) 分配，McMahan et al., 2017）未测试，本地步数 *E* 也未做扫描。所有运行只用单一随机种子（42），因此最终准确率上零点几个百分点的差异不具备统计稳健性；多次种子才能把真实信号与运行间波动分开。由于 *R* 降到 60，non-IID 运行尚未完全进入平台，其收敛轮与最终准确率低估了更长训练的结果，而机械的“峰值 99%”规则对抖动曲线上的瞬时尖峰很敏感。优化设置（Adam、恒定学习率 1 &times; 10<sup>&minus;3</sup>、*E* = 1、*B* = 64）由题面固定，未尝试学习率衰减、FedProx 或 SCAFFOLD 修正。最后，本系统只在“原始数据不离开客户端”这一狭窄意义上是私密的：没有实现安全聚合、差分隐私或梯度压缩，通信模型也只计入模型有效载荷。

### 7.3 未来工作

由上述局限可自然得到下一步：对每种配置用多个种子重复并报告均值 &plusmn; 标准差；在同一 pathological 划分下比较 FedAvg 与 FedProx 或 SCAFFOLD；用 Dirichlet(*&alpha;*) 扫描替代两类划分；每轮只让比例 *C* &lt; 1 的客户端参与；以及加入安全聚合或差分隐私以量化隐私&ndash;效用&ndash;通信的取舍。若能使用 GPU 或编译加速，同样的时间预算可承担 *R* = 100&ndash;200；逐客户端准确率则能展示全局模型服务不同客户端的不均衡程度。

## 参考文献

<div class="refs">
<p>Karimireddy, S.P., Kale, S., Mohri, M., Reddi, S., Stich, S. and Suresh, A.T. (2020) &lsquo;SCAFFOLD: Stochastic controlled averaging for federated learning&rsquo;, <i>Proceedings of the 37th International Conference on Machine Learning (ICML)</i>, PMLR 119, pp. 5132&ndash;5143.</p>
<p>Kingma, D.P. and Ba, J. (2015) &lsquo;Adam: A method for stochastic optimization&rsquo;, <i>Proceedings of the 3rd International Conference on Learning Representations (ICLR)</i>, San Diego, CA.</p>
<p>LeCun, Y., Cortes, C. and Burges, C.J.C. (1998) <i>The MNIST database of handwritten digits</i>. Available at: http://yann.lecun.com/exdb/mnist/ (Accessed: December 2026).</p>
<p>Li, T., Sahu, A.K., Zaheer, M., Sanjabi, M., Talwalkar, A. and Smith, V. (2020) &lsquo;Federated optimization in heterogeneous networks&rsquo;, <i>Proceedings of Machine Learning and Systems (MLSys)</i>, 2, pp. 429&ndash;450.</p>
<p>McMahan, H.B., Moore, E., Ramage, D., Hampson, S. and Ag&uuml;era y Arcas, B. (2017) &lsquo;Communication-efficient learning of deep networks from decentralized data&rsquo;, <i>Proceedings of the 20th International Conference on Artificial Intelligence and Statistics (AISTATS)</i>, PMLR 54, pp. 1273&ndash;1282.</p>
<p>Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., K&ouml;pf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., Bai, J. and Chintala, S. (2019) &lsquo;PyTorch: An imperative style, high-performance deep learning library&rsquo;, <i>Advances in Neural Information Processing Systems 32 (NeurIPS)</i>, pp. 8024&ndash;8035.</p>
<p>PyTorch (2026) <i>torchvision.datasets.MNIST</i>. Available at: https://pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html (Accessed: December 2026).</p>
<p>Yan, Z. and Liu, X. (2026) <i>JC4001 Distributed Systems: Federated Learning</i> [Lecture slides]. University of Aberdeen, School of Natural and Computing Sciences.</p>
</div>

## 附录 A. McMahan et al. (2017) 摘要（中文译文）

<p class="small"><i>说明：英文版 Appendix A 保留 480 词的英文摘要（要求 480&ndash;520 词，文末标注 Word count: 480），以下为其中文译文，供阅读参考。</i></p>

现代移动设备产生了大量可用于改进端侧模型的数据，但这些数据往往是隐私敏感的，或大到无法上传，从而排除了传统的集中式训练。McMahan et al. (2017) 提出联邦学习（FL）：一种客户端&ndash;服务器范式，训练数据留在产生它的设备上。中心服务器维护一个共享的全局模型；每个参与的客户端用自身数据计算一次本地更新，只把该更新发回，服务器据此修正全局模型。由于原始数据永不离开设备，FL 遵循数据最小化原则，相较把数据存到数据中心，降低了隐私与安全暴露面——不过作者指出，隐私收益取决于更新所包含的信息。

论文的算法贡献是 FederatedAveraging（FedAvg）。每轮中服务器选取 *K* 个客户端中的比例 *C*，广播当前模型；被选中的客户端在本地数据上以批大小 *B* 做 *E* 个 epoch 的小批量 SGD。随后服务器把各客户端返回的模型加权平均作为新的全局模型，权重与各客户端本地样本数成正比。令 *B* 取整个本地数据集、*E* = 1，即退化为 FederatedSGD；增大 *E* 或减小 *B* 会增加每轮本地计算，作者证明在每个客户端上增加计算，可将通信轮次相比同步 SGD 减少 10 到 100 倍。因此通信效率是核心设计目标：移动设备的上行带宽有限且昂贵，而本地计算相对便宜。

论文还指出使联邦优化困难、且区别于数据中心式分布式训练的若干性质：客户端数据是非 IID 的、不均衡的、大规模分布的，并通过缓慢或时断时续的链路相连。其实验覆盖五种模型结构与四个数据集，包括两种 MNIST 模型族（两层隐藏层的感知机与卷积网络）、一个 CIFAR-10 卷积网络，以及按戏剧角色划分莎士比亚文本训练的字级 LSTM。对 MNIST，作者按数字标签排序、分成 200 个大小为 300 的分片、让 100 个客户端各拿两片的方式定义了 pathological 非 IID 划分，使大多数客户端只见到两个数字。FedAvg 对这种极端偏斜很稳健：在 MNIST CNN 上取 *E* = 5、*B* = 50 时，IID 数据 29 轮、pathological 划分 334 轮即达到 99% 测试准确率，而 FedSGD 在 IID 上需要 626 轮；在天然非 IID 且不均衡的莎士比亚数据上，其收敛甚至快于 IID 版本。作者还提醒，非常大的 *E* 可能拖慢甚至破坏训练，并指出安全聚合与差分隐私是自然的扩展方向。这些发现正是本作业实现 FedAvg 仿真并进行 IID / non-IID 对比的出发点。

<p class="wordcount"><i>（中文译文，非英文 Word count 统计对象）</i></p>
