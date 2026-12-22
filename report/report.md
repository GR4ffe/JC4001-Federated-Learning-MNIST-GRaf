<div class="titleblock">
<div class="courseline">JC4001 Distributed Systems &middot; Programming Assignment (30%)</div>
<h1 class="title">Federated Learning on MNIST: Implementing and Evaluating FedAvg against a Centralised Baseline</h1>
<div class="authorline">Shuai Zhang &middot; December 2026</div>
<div class="authorline small">Code repository: https://github.com/GR4ffe/JC4001-Federated-Learning-MNIST-GRaf</div>
</div>

## 1. Introduction

Machine learning is usually practised as a centralised pipeline: data is gathered into one store, a model is trained on it, and the trained model is deployed. Many real systems do not fit this pattern. Data produced by phones, sensors, hospitals or branch offices is spread across many owners, is often subject to privacy regulation, and is frequently too large or expensive to move. Federated learning (FL) addresses this mismatch by leaving the training data where it was produced and moving only model parameters: clients train locally, a server combines their updates, and the cycle repeats (McMahan et al., 2017).

This report documents the design, implementation and evaluation of an FL simulation on MNIST (LeCun et al., 1998). A centralised convolutional neural network (CNN) trained on all 60,000 training images serves as the reference. The same CNN is then trained with Federated Averaging (FedAvg) in a simulated system of *K* clients that each hold a disjoint share of the training data, train locally from the current global model and upload only their weights, which the server averages with weights proportional to each client's sample count. Two experiments isolate the effect of the number of clients (*K* = 5, 10, 20) and of the data distribution (IID versus pathological non-IID), and the federated models are compared with the baseline in final accuracy, epochs or rounds to converge, and communication volume.

The centralised baseline reaches a peak test accuracy of 99.25% and satisfies the convergence rule at epoch 1. FedAvg with *K* = 10 on IID data does slightly better on accuracy (99.42%) and converges at round 6, at a cost of about 40 MB of model exchange. The pathological non-IID partition is much harder: accuracy peaks at 95.02%, falls back to 92.47% at round 60 (4.40 percentage points below the IID run), needs 33 rounds before 99% of its peak is reached, fluctuates far more from round to round, and never reaches 99% absolute accuracy. Section 2 introduces FL and FedAvg, Section 3 the system design, Section 4 the implementation, Section 5 the results, Section 6 the difficulties encountered and Section 7 the conclusions; Appendix A summarises the source paper in about 500 words.

## 2. Background

### 2.1 Federated learning

Federated learning is a distributed setting in which clients holding private local datasets cooperate to train a shared model under the coordination of a central server (McMahan et al., 2017; Yan and Liu, 2026). Raw data never leaves the client: the server receives only model parameters or updates derived from them. The motivation is threefold: privacy (uploading keystrokes, photos or medical records creates a large attack surface and may be prohibited by regulation, whereas model updates are a narrower channel), communication (some sources produce more data than their links can carry), and data ownership (parties may share the benefit of a model without handing over their data).

FL also differs from data-centre distributed training, where data is stored centrally, shuffled into IID shards and the goal is to train faster on homogeneous hardware. In FL the distribution is determined by the clients (non-IID, unbalanced), the number of clients can be large, and links are slow or intermittent (Yan and Liu, 2026); local computation is cheap, communication is the bottleneck.

### 2.2 The Federated Averaging algorithm

The federated objective is a weighted sum of local empirical risks. With *K* clients, client *k* holding *n<sub>k</sub>* samples (set *P<sub>k</sub>*) and *n* = &sum;<sub>k</sub> *n<sub>k</sub>*, the goal is

<div class="eq">min<sub><i>w</i></sub> &nbsp; <i>f</i>(<i>w</i>) = &sum;<sub><i>k</i>=1</sub><sup><i>K</i></sup> (<i>n<sub>k</sub></i> / <i>n</i>) &middot; <i>F<sub>k</sub></i>(<i>w</i>), &nbsp;&nbsp; where &nbsp; <i>F<sub>k</sub></i>(<i>w</i>) = (1 / <i>n<sub>k</sub></i>) &sum;<sub><i>i</i>&isin;<i>P<sub>k</sub></i></sub> &#8467;(<i>x<sub>i</sub></i>, <i>y<sub>i</sub></i>; <i>w</i>).</div>

FedAvg (Algorithm 1) alternates local optimisation and server-side averaging. In round *t* the server selects a fraction *C* of the clients, sends them the current global model *w<sub>t</sub>*, and each selected client runs *E* epochs of mini-batch SGD with batch size *B* and learning rate &eta; on its own data. The server then replaces the global model with the sample-weighted average of the returned client models.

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

*C*, *E* and *B* control the computation per round; *B* equal to the full local dataset with *E* = 1 recovers FederatedSGD. McMahan et al. (2017) show that the extra local computation cuts communication rounds by 10&ndash;100&times;: their Table 2 needs 29 rounds for the MNIST CNN at *E* = 5, *B* = 50 to reach 99% test accuracy on IID data, against 626 for FedSGD.

### 2.3 IID versus non-IID data

If each client's dataset is an IID sample of the overall distribution then E[*F<sub>k</sub>*(*w*)] = *f*(*w*), and local updates are unbiased estimates of the global gradient. Real federated data rarely satisfies this: a phone keyboard reflects one person's vocabulary, a hospital's images come from one scanner and patient population. McMahan et al. (2017) make the skew deliberately extreme with a *pathological* MNIST partition in which each of 100 clients receives only two digits. Under such data the local objectives point in different directions; several local steps move each client to its own minimiser, so the averaged model is a compromise. This *client drift* (Yan and Liu, 2026) appears as slower convergence, lower final accuracy and a noisier curve. FedProx (Li et al., 2020) and SCAFFOLD (Karimireddy et al., 2020) add proximal terms or control variates to limit it; this coursework uses plain FedAvg, so any gap between the IID and non-IID runs is attributable to the partition alone.

### 2.4 Communication cost

Every round each participating client downloads one full model and uploads one full model. With *P* parameters stored as 32-bit floats, one round exchanges about 2 &middot; *K* &middot; 4*P* bytes. For the model used here *P* = 87,818, so one full-model transfer is 351,272 bytes (0.335 MB). The model ignores transport overhead and stragglers, and assumes that every client uploads a model every round.

## 3. System Design

### 3.1 Architecture

The system consists of one parameter server and *K* clients (Figure 1). The server owns the global model *w<sub>t</sub>* and the test set; client *k* owns a private dataset *D<sub>k</sub>* of *n<sub>k</sub>* images created once at start-up and kept in memory. A communication round has four steps. (1) **Downlink**: the server broadcasts *w<sub>t</sub>* to all *K* clients (*C* = 1.0). (2) **Local training**: each client builds a local model from a copy of *w<sub>t</sub>*, trains it for *E* epochs with a fresh Adam optimiser and returns *w<sub>t+1</sub><sup>k</sup>* together with *n<sub>k</sub>*. (3) **Aggregation**: the server forms the sample-weighted average *w<sub>t+1</sub>*. (4) **Evaluation**: the new global model is evaluated on the complete 60,000-image training set and on the 10,000-image test set. Only parameters and sample counts cross the client&ndash;server boundary.

<figure>
  <img src="figures/architecture.png" alt="System architecture" style="width: 72%;">
  <figcaption><b>Figure 1.</b> Simulated federated learning system: a parameter server holding the global model and <i>K</i> clients holding private data. The downlink carries <i>w<sub>t</sub></i>; the uplink carries <i>w<sub>t+1</sub><sup>k</sup></i> and <i>n<sub>k</sub></i>. Raw training images never leave a client.</figcaption>
</figure>

### 3.2 Model

A single lightweight CNN is used for the baseline and every federated run (Table 1): two 5 &times; 5 convolutions (16 and 32 channels), each followed by ReLU and 2 &times; 2 max-pooling, then three fully connected layers whose last one outputs ten raw logits; the loss is cross-entropy. The network has **87,818 trainable parameters** (416 + 12,832 + 65,664 + 8,256 + 650), i.e. 351,272 bytes = 0.335 MB in float32.

<p class="tabcap"><b>Table 1.</b> CNN architecture shared by the centralised baseline and all federated runs.</p>

| Layer | Operation | Output shape | Parameters |
|---|---|---|---|
| Input | &mdash; | 1 &times; 28 &times; 28 | 0 |
| Conv1 | Conv2d(1, 16, kernel 5) + ReLU | 16 &times; 24 &times; 24 | 416 |
| Pool1 | MaxPool2d(2) | 16 &times; 12 &times; 12 | 0 |
| Conv2 | Conv2d(16, 32, kernel 5) + ReLU | 32 &times; 8 &times; 8 | 12,832 |
| Pool2 | MaxPool2d(2) | 32 &times; 4 &times; 4 | 0 |
| Flatten | &mdash; | 512 | 0 |
| FC1 | Linear(512, 128) + ReLU | 128 | 65,664 |
| FC2 | Linear(128, 64) + ReLU | 64 | 8,256 |
| FC3 | Linear(64, 10), raw logits | 10 | 650 |
| **Total** | | | **87,818** |

### 3.3 Data and partitioning

MNIST provides 60,000 training and 10,000 test images of 28 &times; 28 greyscale pixels, downloaded through torchvision (PyTorch, 2026), converted to tensors and normalised with the MNIST mean 0.1307 and standard deviation 0.3081. The test set is never partitioned: it stays on the server for global evaluation. The training set is split so that the partitions are pairwise disjoint and cover exactly the 60,000 images, a property asserted for every partition (Section 4.2).

**IID partition.** A seeded permutation (`numpy.random.default_rng(42)`) of the 60,000 indices is cut into *K* equal chunks: 12,000 / 6,000 / 3,000 images per client for *K* = 5 / 10 / 20, each containing all ten digits in roughly their population proportions.

**Pathological non-IID partition (K = 10).** The indices are sorted by label, each class is split into two halves, and client *i* receives half 0 of class *i* plus half 1 of class (*i* + 1) mod 10, so each client sees exactly two classes. Real MNIST is not class-balanced (5,421&ndash;6,742 images per class), so each class is halved as evenly as possible (&lfloor;*n<sub>c</sub>*/2&rfloor; and &lceil;*n<sub>c</sub>*/2&rceil;) and client sizes are 5,632&ndash;6,350 instead of exactly 6,000; FedAvg handles the imbalance through the *n<sub>k</sub>*/<i>n</i> weights (Section 6.2). Figure 2 shows both partitions.

<figure>
  <img src="figures/data_distribution.png" alt="Class distribution across clients" style="width: 88%;">
  <figcaption><b>Figure 2.</b> Number of training images of each digit held by every client for (a) the IID partition and (b) the pathological non-IID partition (<i>K</i> = 10). In (a) each client holds 600 images of each digit; in (b) client <i>i</i> holds two digits of roughly 3,000 images each.</figcaption>
</figure>

### 3.4 Client local training

A `Client` object stores its identifier, its local tensors in memory and *n<sub>k</sub>*. Its `local_train(global_state_dict, E, B, lr)` method (i) instantiates a fresh CNN and loads a **deep copy** of the global state, (ii) creates a **new Adam optimiser** (Kingma and Ba, 2015) so no optimiser moments survive across rounds, (iii) iterates *E* times over shuffled mini-batches of size 64 minimising cross-entropy, and (iv) returns detached, cloned weights together with *n<sub>k</sub>*. Clients are processed in a sequential `for` loop in one process, which keeps the simulation deterministic.

### 3.5 Server aggregation

The aggregation weights are normalised once, *p<sub>k</sub>* = *n<sub>k</sub>* / &sum;<sub>j</sub> *n<sub>j</sub>*, and applied parameter tensor by tensor:

<div class="eq"><i>w</i><sub><i>t</i>+1</sub> = &sum;<sub><i>k</i>=1</sub><sup><i>K</i></sup> (<i>n<sub>k</sub></i> / <i>n</i>) &middot; <i>w</i><sub><i>t</i>+1</sub><sup><i>k</i></sup>, &nbsp;&nbsp; <i>n</i> = &sum;<sub><i>j</i>=1</sub><sup><i>K</i></sup> <i>n<sub>j</sub></i>.</div>

`fedavg_self_check()` runs before every experiment and raises an error if (i) aggregating *K* identical copies of one model with unequal sample counts does not reproduce the model (`torch.allclose`; maximum absolute difference 1.5 &times; 10<sup>&minus;8</sup>), (ii) the normalised weights do not sum to 1 (checked to 10<sup>&minus;12</sup>), or (iii) two constant models holding 2.0 and 6.0 aggregated with counts 1 and 3 do not return exactly 5.0.

### 3.6 Communication-round loop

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

Per-round metrics are written to CSV with the fixed columns `round,train_loss,train_acc,test_loss,test_acc`; the baseline writes the same columns keyed by `epoch`. Losses are sample-weighted means over the whole evaluation set, computed in `eval()` mode under inference mode.

### 3.7 Hyper-parameters

<p class="tabcap"><b>Table 2.</b> Hyper-parameters and training protocol (all values live in <code>config.py</code>).</p>

| Hyper-parameter | Value |
|---|---|
| Optimiser (all settings) | Adam |
| Learning rate &eta; | 1 &times; 10<sup>&minus;3</sup> |
| Mini-batch size *B* (centralised and local) | 64 |
| Centralised epochs | 30 |
| Number of clients *K* | 10 (Experiment 1 also 5 and 20) |
| Client participation rate *C* | 1.0 (all clients every round) |
| Local epochs *E* | 1 |
| Communication rounds *R* | 60 (brief default 100; reduced uniformly, see note) |
| Server initialisation *w<sub>0</sub>* | One CNN created under seed 42; every FL run starts from this *w<sub>0</sub>* |
| Client optimiser | New Adam created for every local training call |
| Random seed | 42 (Python, NumPy, PyTorch) |
| Evaluation batch size | 2,000 |
| Device | Automatic: CUDA if available, otherwise CPU (CPU used for the reported results) |

*Note on R.* The brief fixes *R* = 100 as the default and allows it to be changed only uniformly for all FL experiments and reported honestly. On the available four-core laptop CPU a *K* = 10 round costs roughly 15&ndash;25 s (ten local training passes over 60,000 images plus a full 70,000-image evaluation), so *R* = 100 would have taken well over two hours. Following the runtime guidance in the brief, *R* = 60 was used for every FL run; Section 6.4 gives the profiling behind this decision and Section 7 lists it as a limitation.

### 3.8 Communication and computation cost

<p class="tabcap"><b>Table 3.</b> Communication and computation cost per round implied by the protocol (<i>C</i> = 1.0, <i>E</i> = 1, <i>B</i> = 64, 87,818 float32 parameters, 0.335 MB per model).</p>

| Setting | Samples per client *n<sub>k</sub>* | Local mini-batches per client per round | Traffic per round (MB) | Traffic for 60 rounds (MB) |
|---|---|---|---|---|
| FL, *K* = 5 | 12,000 | 188 | 3.35 | 201.1 |
| FL, *K* = 10 | 6,000 | 94 | 6.70 | 402.2 |
| FL, *K* = 20 | 3,000 | 47 | 13.40 | 804.4 |

A round exchanges 2 &times; 0.335 MB per client, so traffic per round is 0.670 &times; *K* MB. Adding clients leaves the training work per round unchanged (60,000 images, 938 mini-batches) but splits it into shorter local runs &mdash; 188, 94 and 47 mini-batches per client &mdash; while traffic doubles with every doubling of *K*. Evaluation adds another 70,000 forward passes per round, roughly a quarter of the time a round takes.

## 4. Implementation

### 4.1 Repository structure

The project is written in Python with PyTorch (Paszke et al., 2019); plotting uses matplotlib and CSV handling pandas.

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

### 4.2 Key implementation details

**Tensor independence.** Each client builds its local model from `copy.deepcopy(global_state_dict)` and returns `{k: v.detach().cpu().contiguous().clone() for ...}`, while `fedavg()` allocates a new zero tensor per parameter and accumulates weighted client tensors into it, so no state is modified in place or shared between models. The `.contiguous()` call matters because the model runs in the channels-last format for speed: channels-last convolution weights are not contiguous in the standard layout, and returning them unchanged would leak that layout into the server's state dict.

**Weighted averaging.** `fedavg_weights()` normalises the sample counts once in float64 and checks that the weights sum to 1; `fedavg()` validates parameter keys and shapes and accumulates each tensor as &sum;<sub>k</sub> *p<sub>k</sub>w<sub>k</sub>*. The self-check of Section 3.5 runs before training and prints its results.

**Seeding and reproducibility.** `set_seed(42)` seeds Python, NumPy and PyTorch; every experiment resets the seed and `run_federated()` creates the initial CNN under it, so every FL run starts from the same *w<sub>0</sub>* and the same RNG state (Section 6.5).

**Partition validation.** `validate_partition()` checks that every one of the 60,000 training indices is covered exactly once with no duplicates, the expected client sizes, that IID clients see all ten classes, and that non-IID client *i* holds exactly classes {*i*, (*i* + 1) mod 10} in the expected half counts. A summary line is printed for each partition:

<pre class="log">[check] IID (exp1), K=10   K=10  union=60000 (each training index covered exactly once, no overlap)
        n_k=[6000, ..., 6000]  classes/client=[10, ..., 10]  -> PASS
[check] non-IID (pathological), K=10  union=60000  n_k=[6332, 6350, 6045, 5986, 5632, 5669, 6092, 6058, 5900, 5936]
        classes/client=[2, 2, 2, 2, 2, 2, 2, 2, 2, 2]  -> PASS</pre>

**Device and outputs.** `get_device()` selects CUDA when available and falls back to CPU; the reported results were produced on CPU with four threads, channels-last layout and evaluation batches of 2,000 (Section 6.4). Every stage writes its CSV immediately, and the last stage rebuilds every figure and the comparison table by reading the CSVs back, so reported numbers cannot drift from the stored results.

### 4.3 Running the code

After `pip install -r requirements.txt`, the whole study is reproduced with one command:

<pre class="cmd">python main.py                # full run: download -> baseline -> Exp1 -> Exp2 -> comparison -> figures
python main.py --quick        # smoke test (2 epochs, 3 rounds); writes to results_quick/ and figures_quick/
python main.py --stage exp1   # one stage: centralized | exp1 | exp2 | compare | figures
python main.py --stage figures  # rebuild all PNG figures from results/*.csv</pre>

`--quick` never touches `results/` or `figures/`. In PyCharm, pressing Run on `main.py` executes the full pipeline; the run prints the partition checks, the FedAvg self-check, per-epoch or per-round progress and the Part 5 comparison table.

### 4.4 Measured runtime

The reported full run took **94.3 minutes** of wall-clock time on the laptop described in Section 6.4 (four CPU threads, no GPU): 13.3 minutes for the 30-epoch centralised baseline, 21.4, 20.9 and 18.9 minutes for Experiment 1 with *K* = 5, 10 and 20, 19.4 minutes for Experiment 2's non-IID arm, and about half a minute for data loading, comparison and figures (5,659 s in total, recorded in `results/run_metadata.json`). A federated round with *K* = 10 took about 20 s (roughly 15 s of local training and 5 s of evaluation); a centralised epoch took about 27 s.

## 5. Results and Analysis

### 5.1 Protocol, metrics and the convergence rule

Six runs make up the study: the centralised baseline (30 epochs), Experiment 1 with *K* = 5, 10 and 20 on IID data (60 rounds each), and Experiment 2 comparing IID with pathological non-IID data at *K* = 10 (60 rounds each; the IID arm is the Experiment 1 *K* = 10 run). After every epoch or round the global model is evaluated on the complete 60,000-image training set and the 10,000-image test set. Following the brief, convergence is defined relative to each run's own peak test accuracy: the convergence step is the first epoch or round at which test accuracy reaches 99% of that peak. The Part 5 table reports the peak itself in the "Final test accuracy" column; where the last epoch or round lies below the peak, the last value is also given in the text. "Equivalent full-data passes" counts one pass per centralised epoch and *E* passes per federated round; "Approx. communication (MB)" applies 87,818 &times; 4 &times; *K* &times; 2 &times; rounds / 1024<sup>2</sup>.

### 5.2 Centralised baseline

<figure>
  <img src="figures/centralized_curves.png" alt="Centralised baseline curves" style="width: 75%;">
  <figcaption><b>Figure 3.</b> Centralised CNN trained on the full 60,000-image training set: accuracy (left) and cross-entropy loss (right) for the training and test sets against epoch (data: <code>results/centralized.csv</code>).</figcaption>
</figure>

Training accuracy rises from 98.50% after the first epoch to 99.89% at epoch 30, while test accuracy climbs quickly to 99.08% by epoch 4 and then fluctuates between 98.88% and 99.25%, peaking at **99.25% at epoch 23** and ending at 99.10%. The loss panel explains the shape of the accuracy curve: test loss reaches its minimum of 0.027 at epoch 4 and then drifts upward to 0.058 by epoch 30, while training loss falls from 0.014 to 0.004. From about epoch 5 onward the model is fitting the training set rather than the distribution, and further epochs buy nothing on the test set. Under the convergence rule the baseline reaches 99% of its peak (98.26%) in the very first epoch (98.59%), so its recorded convergence step is 1; in absolute terms it first exceeds 99.0% at epoch 4 (99.08%) and stays above 99.0% in 22 of the 30 epochs. The first-epoch point reflects the rule rather than the model: a relative-distance rule flatters a model that starts close to its final accuracy.

### 5.3 Experiment 1: the number of clients

<div class="figgrid">
  <div class="subfig"><img src="figures/exp1_accuracy.png" alt="Exp1 training accuracy"><div class="subcap">(a) Training accuracy</div></div>
  <div class="subfig"><img src="figures/exp1_loss.png" alt="Exp1 training loss"><div class="subcap">(b) Training loss</div></div>
  <div class="subfig"><img src="figures/exp1_test_accuracy.png" alt="Exp1 test accuracy"><div class="subcap">(c) Test accuracy</div></div>
  <div class="subfig"><img src="figures/exp1_test_loss.png" alt="Exp1 test loss"><div class="subcap">(d) Test loss</div></div>
</div>
<p class="figcap"><b>Figure 4.</b> Experiment 1 (IID, <i>E</i> = 1, <i>R</i> = 60): training and test accuracy and loss against communication round for <i>K</i> = 5, 10 and 20 clients (data: <code>results/exp1_k5.csv</code>, <code>exp1_k10.csv</code>, <code>exp1_k20.csv</code>).</p>

<p class="tabcap"><b>Table 4.</b> Experiment 1 (IID, <i>E</i> = 1, <i>R</i> = 60): test accuracy at selected rounds, peak accuracy, convergence and communication cost for each client count.</p>

| *K* | *n<sub>k</sub>* | Test acc. round 1 | Test acc. round 10 | Test acc. round 30 | Peak test acc. (round) | Rounds to converge | Traffic to converge (MB) | Traffic, 60 rounds (MB) |
|---|---|---|---|---|---|---|---|---|
| 5 | 12,000 | 94.79% | 99.23% | 99.34% | 99.45% (40) | 3 | 10.05 | 201.00 |
| 10 | 6,000 | 88.08% | 98.96% | 99.30% | 99.42% (54) | 6 | 40.20 | 402.00 |
| 20 | 3,000 | 78.75% | 98.57% | 99.25% | 99.35% (47) | 9 | 120.60 | 804.00 |

All three systems reach essentially the same test accuracy by round 60 &mdash; 99.34%, 99.31% and 99.35% for *K* = 5, 10 and 20, a spread of 0.04 percentage points &mdash; but they get there at different speeds and at very different communication cost. The ordering is visible from the first round: 94.79% for *K* = 5, 88.08% for *K* = 10 and 78.75% for *K* = 20 (Figure 4a, Table 4). With *E* = 1 and *C* = 1.0 every round processes the same 60,000 images (938 mini-batches of 64), but the work is divided differently: each client performs 188 local Adam steps on 12,000 samples for *K* = 5, 94 steps on 6,000 samples for *K* = 10 and 47 steps on 3,000 samples for *K* = 20. Fewer local steps mean that each client's model moves less far from *w<sub>t</sub>* in one round, and averaging 20 such models moves the global model less than averaging 5 models that have each taken four times as many steps.

The convergence rounds follow the same order &mdash; 3, 6 and 9 &mdash; while traffic per round grows linearly with *K* (3.35, 6.70 and 13.40 MB). Reaching 99% of its own peak therefore costs 10.05 MB at *K* = 5, 40.20 MB at *K* = 10 and 120.60 MB at *K* = 20, a twelve-fold increase for the same final accuracy; all 60 rounds tell the same story (201, 402 and 804 MB). Two secondary observations complete the picture. Training accuracy reaches 99.98%, 99.93% and 99.72% by round 60, so the residual error is dominated by generalisation rather than optimisation. And *K* = 5 ends with a higher test loss (0.043) than *K* = 10 (0.030) and *K* = 20 (0.022) despite almost identical accuracy: more local steps per client give more locally fitted models, and averaging only five provides less smoothing. On IID data, then, *K* does not change the accuracy FedAvg can reach, but it strongly changes the communication needed to reach it.

### 5.4 Experiment 2: IID versus pathological non-IID data

<div class="figgrid">
  <div class="subfig"><img src="figures/exp2_accuracy.png" alt="Exp2 training accuracy"><div class="subcap">(a) Training accuracy</div></div>
  <div class="subfig"><img src="figures/exp2_loss.png" alt="Exp2 training loss"><div class="subcap">(b) Training loss</div></div>
  <div class="subfig"><img src="figures/exp2_test_accuracy.png" alt="Exp2 test accuracy"><div class="subcap">(c) Test accuracy</div></div>
  <div class="subfig"><img src="figures/exp2_test_loss.png" alt="Exp2 test loss"><div class="subcap">(d) Test loss</div></div>
</div>
<p class="figcap"><b>Figure 5.</b> Experiment 2 (<i>K</i> = 10, <i>E</i> = 1, <i>R</i> = 60): IID versus pathological non-IID data, training and test accuracy and loss against communication round (data: <code>results/exp2_iid.csv</code>, <code>results/exp2_noniid.csv</code>).</p>

<p class="tabcap"><b>Table 5.</b> Experiment 2 (<i>K</i> = 10, <i>R</i> = 60): IID versus pathological non-IID data.</p>

| Metric | IID (*K* = 10) | non-IID (*K* = 10) |
|---|---|---|
| Test accuracy, round 1 | 88.08% | 37.72% |
| Test accuracy, round 10 | 98.96% | 79.51% |
| Test accuracy, round 20 | 99.28% | 89.88% |
| Test accuracy, round 40 | 99.38% | 94.87% |
| Peak test accuracy (round) | 99.42% (54) | 95.02% (57) |
| Last-round test accuracy (round 60) | 99.31% | 92.47% |
| Rounds to converge (99% of peak) | 6 | 33 |
| Mean absolute change in test acc., rounds 21&ndash;60 | 0.04 pp | 1.17 pp |
| Largest single-round drop | &minus;0.11 pp | &minus;14.33 pp |
| Range of test accuracy, rounds 41&ndash;60 | 0.14 pp | 4.44 pp |

The IID curve repeats the behaviour of Section 5.3: accuracy rises smoothly from 88.08% in round 1 to 99.0% by round 9, peaks at 99.42% at round 54 and ends at 99.31%, with test loss settling around 0.02&ndash;0.03. The non-IID curve has a different shape altogether. Starting from 37.72% at round 1 it first *falls* to 23.39% at round 2 &mdash; the average of ten freshly specialised two-digit models is worse than the model they started from &mdash; and then climbs in a saw-tooth pattern: 79.51% at round 10, 89.88% at round 20, 94.87% at round 40. It peaks at 95.02% at round 57, falls back to 92.47% at round 60, never reaches 99% absolute accuracy, and ends 4.40 percentage points below the IID run and 4.23 points below the centralised baseline.

The instability is as telling as the gap. Over rounds 21&ndash;60 IID test accuracy changes by 0.04 pp per round on average and stays within a 0.14 pp band in the last 20 rounds; non-IID accuracy changes by 1.17 pp per round &mdash; about thirty times as much &mdash; and swings across a 4.44 pp band, including drops of 3.8 pp (rounds 49&ndash;50) and 2.3 pp (rounds 57&ndash;60). Training accuracy (Figure 5a) and loss (Figure 5b) show the same bumps, so this is not an evaluation artefact: the optimisation itself is oscillating.

The mechanism is client drift. Each client sees only two digits, and 94 local Adam steps at learning rate 1 &times; 10<sup>&minus;3</sup> on its roughly 6,000 samples move its model strongly towards a two-digit specialist. When the server averages the ten specialists, each digit is represented by the two clients that own it, but the shared convolutional features are pulled in ten different directions, so the average is a compromise. In the next round each client starts from that compromise and again moves towards its own two digits, undoing part of the previous round's progress on the other eight. Net progress per round is therefore small and noisy: it accumulates, but with a large negative component that grows with the heterogeneity of the partition. In the IID case each client's update is an unbiased, if noisy, estimate of the global gradient, and averaging ten of them cancels noise instead of amplifying it. The pattern matches the client-drift discussion in the course slides (Yan and Liu, 2026) and the much longer schedules reported for pathological MNIST partitions (334 rounds against 29 on the CNN of McMahan et al., 2017).

The non-IID run also exposes the limits of the convergence rule: its peak (95.02% at round 57) is a favourable spike of an oscillating curve, 99% of that peak (94.07%) is first reached at round 33 (94.27%), and the final round sits at 92.47%. Convergence at round 33 thus says more about when the curve first grazed its eventual maximum than about a stable plateau, and both the peak and the convergence round should be read as optimistic: by round 60 the model had not converged, and extending *R* was not feasible within the runtime budget (Section 6.4).

### 5.5 Part 5: comparison with the centralised baseline

<p class="tabcap"><b>Table 6.</b> Comparison of the three settings (identical to <code>results/comparison.csv</code>, generated from the result CSVs by <code>main.py</code>).</p>

| Setting | Final test accuracy | Epochs/Rounds to converge | Equivalent full-data passes | Approx. communication (MB) |
|---|---|---|---|---|
| Centralized | 99.25% | 1 | 1 | 0.00 |
| FL-IID (K=10) | 99.42% | 6 | 6 | 40.20 |
| FL-non-IID (K=10) | 95.02% | 33 | 33 | 221.10 |

*Convergence rule: 99% of each run's peak test accuracy, first epoch/round reaching it. "Final test accuracy" is the peak test accuracy; the last-epoch/round values are 99.10% (centralised), 99.31% (FL-IID) and 92.47% (FL-non-IID).*

<figure>
  <img src="figures/comparison_bar.png" alt="Comparison of final test accuracy" style="width: 45%;">
  <figcaption><b>Figure 6.</b> Final (peak) test accuracy of the centralised baseline, FedAvg with IID data and FedAvg with pathological non-IID data (<i>K</i> = 10). Data: <code>results/comparison.csv</code>.</figcaption>
</figure>

**Accuracy.** On IID data FedAvg with *K* = 10 matches the centralised baseline: its peak test accuracy is 99.42% against 99.25% (+0.17 pp), and its last-round value (99.31%) is also above the baseline's last-epoch value (99.10%). This is consistent with the remark of McMahan et al. (2017) that averaging models can act as a regulariser: the federated run ends with a lower test loss (0.030 against 0.058), and the centralised model had been overfitting since epoch 4 (Section 5.2). The comparison is not compute-matched, however: 30 centralised epochs are 30 full-data passes while 60 federated rounds are 60 passes, so the federated model also saw more data. On non-IID data the federated model loses 4.23 pp against the baseline and 4.40 pp against its IID counterpart; because the same protocol loses nothing on IID data, the gap is attributable to the heterogeneity of the partition rather than to federation as such.

**Speed.** Under the agreed rule the baseline converges at epoch 1, FedAvg-IID at round 6 and FedAvg-non-IID at round 33; in full-data passes this is 1, 6 and 33 (*E* = 1). The first figure flatters the baseline (Section 5.2): by absolute accuracy, the baseline first passes 99.0% at epoch 4 and the IID federated model at round 9. On either reading the IID federated system needs more passes than the centralised one, because a federated round splits the same 938 mini-batches over ten models that are then averaged rather than applying 938 sequential steps to one model. The non-IID system is slower by a wide margin: 33 passes to reach 99% of its peak, and more than 60 passes without ever reaching 99% absolute accuracy.

**Communication.** The baseline exchanges nothing during training. FedAvg-IID needs 40.20 MB (6 rounds) to satisfy the convergence criterion and 402.00 MB for the full 60 rounds; FedAvg-non-IID needs 221.10 MB (33 rounds). Each model transfer is only 0.335 MB, so the totals are modest, but they buy FL's defining property: no training image ever leaves its client. Whether that is worth a 4.23 pp accuracy loss and a visibly unstable curve on skewed data is the practical question these experiments expose, and the one that FedProx and SCAFFOLD were designed to answer.

## 6. Challenges and Reflection

Building the simulation involved several problems not visible in the pseudocode; this section records the five that took the most time, with the evidence that exposed each and the fix adopted.

### 6.1 A Python environment without PyTorch

The default interpreter on the laptop was Python 3.14, which had no PyTorch installed. Rather than changing the system installation, a project-local Python 3.12 virtual environment was created and CPU-only PyTorch wheels (torch 2.16.0+cpu, torchvision 0.29.2+cpu) were installed in it, outside the repository. The README records the tested versions and install commands, and the code uses CUDA when available and falls back to CPU otherwise.

### 6.2 The non-IID partition did not exist as specified

The brief specifies that the 60,000 training images are sorted by label, each class of "6,000 images" is split into two halves of 3,000, and client *i* receives half 0 of class *i* plus half 1 of class (*i* + 1) mod 10, so that every client holds exactly 2 &times; 3,000 = 6,000 images. The first implementation asserted exactly that &mdash; and failed on its first run with client sizes [6332, 6350, 6045, 5986, 5632, ...]. The partitioning code was not at fault: counting the MNIST training labels showed that the ten classes are not 6,000 images each but range from 5,421 (digit 5) to 6,742 (digit 1), 60,000 in total. A class therefore cannot be halved into two groups of exactly 3,000 without discarding images (breaking full coverage) or moving images between classes (breaking the two-class property).

The partition was implemented with the closest possible arithmetic: each class is divided into &lfloor;*n<sub>c</sub>*/2&rfloor; and &lceil;*n<sub>c</sub>*/2&rceil; images, half 0 of class *i* and half 1 of class (*i* + 1) mod 10 go to client *i*, and all 60,000 images are used exactly once. Client sizes now vary between 5,632 and 6,350 &mdash; a more realistic federated setting, since real clients are rarely balanced, and FedAvg's *n<sub>k</sub>*/<i>n</i> weighting exists precisely for this case. The validator now asserts the structural contract (coverage exactly once, no overlap, client *i* holding exactly classes {*i*, (*i* + 1) mod 10} with the expected half counts) instead of a constant sample count. The lesson is that the arithmetic of a specification is an assumption about the data, and should be checked against the data before it becomes an assertion.

### 6.3 Keeping the common-start and no-aliasing invariants

A FedAvg simulation can go wrong quietly: if the server hands its state dict to a client and the client trains those tensors in place, the "global" model has already moved before aggregation starts; if client models share storage, the order of the sequential loop changes the result. Three precautions rule this out: a fresh model from `copy.deepcopy(global_state_dict)` with a new Adam optimiser per client call; detached, cloned, standard-layout tensors in the returned state dict; and a new zero tensor per averaged parameter on the server. The invariant is checked constructively before every run: five identical copies with unequal counts aggregate back to the identical model to 1.5 &times; 10<sup>&minus;8</sup> (float32 rounding), the weights sum to 1 to within 10<sup>&minus;12</sup>, and the hand-computed weighted mean is exact.

### 6.4 CPU profiling and the decision to lower R

Training on a four-core laptop CPU (Intel i7-1165G7, 4 cores / 8 threads, 16 GB RAM) was the dominant cost. The first end-to-end version used PyTorch's default of 8 threads and the standard memory layout; an early smoke test took 23&ndash;49 s for a single *K* = 10 round, projecting to over two and a half hours and making *R* = 100 impractical. Profiling a single client pass (94 mini-batches of 64 over 6,000 samples) isolated the problem: 8 threads were slower than 4 on this small network (&asymp;2.6 s versus &asymp;1.6&ndash;1.7 s), and channels-last cut the same pass to &asymp;1.2 s; evaluation took &asymp;4&ndash;6 s for all 70,000 images with batches of 2,000 under `torch.inference_mode()`. With four threads and the partitions kept in memory, a *K* = 10 round typically takes &asymp;15&ndash;25 s, about a quarter of it evaluation.

At that speed the full matrix with *R* = 100 would still have exceeded two hours (five FL runs, or four once the *K* = 10 IID run is reused for Experiment 2 as the brief permits). Following the runtime guidance in the brief, *R* was therefore reduced uniformly to 60 for all federated runs. The trade-off is recorded in Table 2 and Section 7: the IID runs had long converged by round 60, whereas the non-IID run was still improving slowly, so its final accuracy and convergence round should be read as a lower bound on what more communication would buy. A practical lesson not in the brief: on a small CNN with batch size 64, more CPU threads are not faster, and separating local-training time from evaluation time is what made the bottleneck visible.

### 6.5 Reproducibility and exact agreement between experiments

Python's `random` module, NumPy and PyTorch are seeded with 42; every experiment resets the seed before building *w<sub>0</sub>*, so each FL run starts from the same weights and consumes the torch random stream in the same order, including DataLoader shuffling. The IID partitions use a separate `numpy.random.default_rng(42)` and do not depend on how many torch draws happened earlier. The scheme is tested by the protocol itself: Experiment 2's IID arm has the same configuration, partition and seed as Experiment 1's *K* = 10 arm, and the brief allows the two to be the same run; `main.py` writes `exp2_iid.csv` from the *K* = 10 run and checks that the two files are numerically identical (zero-tolerance `allclose`), printing `PASS`. One caveat remains: CPU floating-point reductions can depend on the thread count, so a machine with a different number of cores may differ in the last digits; the thread setting is fixed in `config.py` for that reason.

## 7. Conclusion and Limitations

### 7.1 Conclusion

This coursework built a complete federated learning simulation of FedAvg on MNIST and compared it with a centralised baseline under identical model, optimiser and evaluation settings. The protocol invariants hold by construction (disjoint partitions covering all 60,000 images exactly once, deep-copied client models, a fresh optimiser per round, a parameter-wise weighted average whose self-checks pass), and the whole study reproduces from `python main.py` in 94 minutes on a four-core CPU. The results support three conclusions. First, on IID data FedAvg reaches the same accuracy as centralised training: 99.42% against 99.25% peak test accuracy at *K* = 10, at the price of 40 MB of model exchange. Second, the number of clients changes the cost of convergence rather than the accuracy attained: *K* = 5, 10 and 20 all end between 99.31% and 99.35% test accuracy, but the rounds needed to reach 99% of the peak grow from 3 to 6 to 9, and the traffic needed grows twelve-fold, from 10.05 MB to 120.60 MB. Third, pathological non-IID data is the hard case: with each client holding only two digits, the model peaks at 95.02% (4.40 pp below IID), its accuracy still swings by several points from round to round at round 60, and it never approaches the IID curve &mdash; a clear demonstration of client drift. FedAvg's promise holds when client data are reasonably homogeneous; heterogeneity, not federation itself, is what costs accuracy, stability and communication.

### 7.2 Limitations

Several limitations qualify these results. The clients are simulated in a single process with synchronous rounds and *C* = 1.0: there is no network latency, client sampling, stragglers, failures or hardware heterogeneity. The only non-IID setting examined is the pathological two-class partition; smoother splits such as a Dirichlet(*&alpha;*) assignment (McMahan et al., 2017) were not tested, nor was a sweep of the local work *E*. All runs use a single seed (42), so differences of a few tenths of a percentage point in final accuracy are not statistically robust; repeated seeds would separate signal from run-to-run variation. Because *R* was reduced to 60, the non-IID run had not fully plateaued, so its convergence round and final accuracy understate what longer training would achieve, and the mechanical 99%-of-peak rule is sensitive to transient spikes on a jittery curve. The optimisation schedule (Adam, constant learning rate 1 &times; 10<sup>&minus;3</sup>, *E* = 1, *B* = 64) was fixed by the brief; no learning-rate decay, FedProx or SCAFFOLD correction was tried. Finally, the system is private only in the narrow sense that raw data never leaves the client: no secure aggregation, differential privacy or gradient compression is implemented, and the communication model counts only model payloads.

### 7.3 Future work

Natural next steps follow from those limitations: repeat each configuration with several seeds and report mean &plusmn; standard deviation; compare FedAvg with FedProx or SCAFFOLD under the same pathological partition; replace the two-class split with a Dirichlet(*&alpha;*) sweep; let only a fraction *C* &lt; 1 of clients participate each round; and add secure aggregation or differential privacy to quantify the privacy&ndash;utility&ndash;communication trade-off. A GPU or a compiled model would make *R* = 100&ndash;200 affordable within the same budget, and per-client accuracy would show how unevenly the global model serves different clients.

## References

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

## Appendix A. Summary of McMahan et al. (2017)

Modern mobile devices generate large amounts of data that could improve on-device models, yet this data is often privacy-sensitive or too large to upload, which rules out conventional centralised training. McMahan et al. (2017) introduce Federated Learning (FL), a client&ndash;server paradigm in which training data remains on the devices that produce it. A central server maintains a shared global model; each participating client computes a local update using its own data and sends only that update back, after which the server revises the global model. Because raw data never leaves the device, FL follows the principle of data minimisation and reduces the privacy and security exposure compared with storing data in a data centre, although the authors note that the privacy benefit depends on what the updates reveal.

The paper&rsquo;s algorithmic contribution is FederatedAveraging (FedAvg). In each round the server selects a fraction *C* of the *K* clients, broadcasts the current model, and each selected client runs *E* epochs of mini-batch SGD with batch size *B* on its local data. The server then forms the new global model as a weighted average of the returned client models, with weights proportional to each client&rsquo;s number of local examples. Setting *B* to the full local dataset and *E* = 1 recovers FederatedSGD; increasing *E* or decreasing *B* performs more local computation per round, and the authors show that adding computation on each client reduces the number of communication rounds by 10 to 100 times compared with synchronised SGD. Communication efficiency is therefore the central design goal, because upload bandwidth on mobile devices is limited and expensive while local computation is comparatively cheap.

The paper also identifies the properties that make federated optimisation difficult and different from data-centre distributed training: client data is non-IID, unbalanced, massively distributed and connected through slow or intermittent links. Its experiments cover five model architectures and four datasets, including two MNIST model families (a two-hidden-layer perceptron and a convolutional network), a CIFAR-10 convolutional network and a character-level LSTM trained on Shakespeare text partitioned by speaking role. For MNIST, the authors define a pathological non-IID split by sorting the data by digit label, dividing it into 200 shards of 300 examples and giving each of 100 clients two shards, so that most clients see only two digits. FedAvg proves robust to this extreme skew: on the MNIST CNN with *E* = 5 and *B* = 50 it reaches 99% test accuracy in 29 rounds on IID data and 334 rounds on the pathological split, against 626 rounds for FedSGD on IID data, and on the naturally non-IID and unbalanced Shakespeare data it converges faster than on the IID variant. The authors also caution that very large values of *E* can slow or destabilise training, and they suggest that secure aggregation and differential privacy are natural extensions. These findings motivate the FedAvg simulation and the IID versus non-IID comparison implemented in this coursework.

<p class="wordcount"><b>Word count: 480</b></p>





