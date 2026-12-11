# Graph Neural Networks and Scaffold Generalization in Molecular Bioactivity Prediction

**Ana Baramashvili · Ani Bidzinashvili · Nino Ghonghadze · Nata Bobokhidze · Ana Mkervalishvili**
CS 553 — Neural Networks · Final Project Report

> *Full draft, 10 December. **[fill]** marks a number we do not have yet.
> **[check]** marks a detail someone needs to confirm. Everything else comes
> from `analysis/` or from the code. Target is 6 pages in two columns plus one
> page of references; this draft is longer, and the last section says what to
> cut.*

---

## Abstract

Models that predict whether a molecule is biologically active are tested with a
scaffold split, which keeps molecules sharing a core ring structure on one side
of the train/test boundary. The score from that split is reported as a model's
ability to handle new chemistry. We trained 15 model configurations on 3 real
datasets with 2 splits and 3 seeds — 270 runs through one shared evaluation
system — and found that this measure separates almost nothing: the median
penalty for switching from a random split to a scaffold split is 0.010 ROC-AUC.
Two other measurements taken from the same predictions separate the models by
an order of magnitude more. Grouping test molecules by their similarity to the
training set gives a median drop of 0.139 and a maximum of 0.322. Changing only
the procedure used to build the scaffold split moves ROC-AUC by up to 0.26.
The ranking also inverts: the best model on average places seventh of ten on
the least familiar third of the test set, which is the region that matters for
screening. We conclude that a single scaffold-split number describes neither a
model nor a dataset.

---

## 1. Problem statement and motivation

### 1.1 Why this matters

Early drug discovery is a sorting problem. The number of possible drug-like
molecules is usually estimated at around $10^{60}$; chemists have made perhaps
$10^{8}$ of them, and testing one compound properly in a lab costs real
reagents and real hours. Nobody can test a library of any serious size, so the
question is always which few thousand molecules are worth testing.

Neural networks now do this sorting. The best-known result is the antibiotic
study of Stokes et al. [1]. A graph neural network trained on about two
thousand tested compounds ranked a much larger library, and the top of that
ranking was tested in the lab. It found halicin, a molecule developed for an
unrelated purpose that looks nothing like any antibiotic in clinical use.

That result shows what we actually want from these models. Halicin was valuable
precisely because it did not resemble the training data. A model that is only
reliable on molecules similar to what it has already seen is of limited use for
screening, because those are the molecules nobody needs a model to find.

This is where existing evaluation practice fails. If you split a molecular
dataset at random, almost every test molecule has a close structural relative
in the training set, so a high score shows only that the model can fill in gaps
between known chemical families. The standard fix is the **scaffold split**:
group molecules by their core ring structure and make sure no structural family
appears on both sides of the train/test line. A model's score on a scaffold
split is reported, paper after paper, as its ability to handle new chemistry.
The rest of this section states that setup precisely and then shows what is
wrong with it.

### 1.2 Setup and notation

A molecule is a graph $G = (V, E)$. Nodes $v \in V$ are atoms, each with a
feature vector $x_v$ (element, number of bonds, charge, hybridisation, whether
it is aromatic). Edges are chemical bonds with features $e_{uv}$ (bond type,
ring membership, stereochemistry) **[check — Nino and Nata, confirm against the
D-MPNN and GIN featurizers]**. Each molecule has a binary label $y \in \{0,1\}$
saying whether it was active in a lab assay. A model is a function
$f_\theta : \mathcal{G} \to [0,1]$ estimating $P(y = 1 \mid G)$.

The structure everything depends on is the **Bemis–Murcko scaffold** $s(G)$:
the molecule with all side chains removed, leaving only the ring systems and
the pieces connecting them. Two molecules share a scaffold when they are
decorated versions of the same core, which chemists call a chemical series. A
molecule with no rings has no scaffold, and we write $s(G) = \varnothing$.

> **Figure 1.** *A molecule and its Bemis–Murcko scaffold.* Side chains greyed
> out. The scaffold is what remains after removing every substituent: the rings
> plus their linkers. A scaffold split puts all molecules sharing a scaffold on
> the same side of the train/test line, so no test molecule is a decorated
> version of a training molecule.

### 1.3 Two kinds of error

Let $S_{\text{train}} = \{s(G) : G \in \text{train}\}$ be the scaffolds seen in
training. Define

$$
R_{\text{in}} = \mathbb{E}\big[\ell(f_\theta(G), y) \mid s(G) \in S_{\text{train}}\big],
\qquad
R_{\text{out}} = \mathbb{E}\big[\ell(f_\theta(G), y) \mid s(G) \notin S_{\text{train}}\big].
$$

In words: $R_{\text{in}}$ is the error on molecules built on cores the model
has seen, and $R_{\text{out}}$ is the error on cores it has not. A random split
mostly measures the first, because a test molecule's scaffold relatives are
very likely to also be in training. A scaffold split measures the second by
construction. The literature reports the difference, which we call the
**scaffold gap**:

$$
\Delta = R_{\text{out}} - R_{\text{in}},
$$

measured as the drop in test ROC-AUC between the two splits. Screening is what
makes $R_{\text{out}}$ the quantity of interest: the compounds worth paying to
test are exactly those that are not decorated versions of something already
tested.

### 1.4 Why a single number is the wrong thing to report

$\Delta$ is the difference between two averages over two differently built test
sets, which makes it blind in two ways.

**It averages over a test set that is not uniform.** Whether
$s(G) \in S_{\text{train}}$ is yes or no, but structural novelty is not. A
scaffold-split test set contains molecules that are near-twins of training
compounds by every measure except the scaffold rule, sitting beside molecules
unlike anything seen before. $R_{\text{out}}$ averages over both, and the easy
majority hides the hard tail.

**It depends on a splitting procedure that is never reported.**
$S_{\text{train}}$ is produced by an algorithm, and which scaffolds get grouped,
whether stereochemistry counts, and how families are handed out are all
choices. Two reasonable procedures on the same molecules give different
$S_{\text{train}}$, so different $R_{\text{out}}$, so different $\Delta$.

We address the first problem by replacing the yes/no novelty question with a
sliding scale. For a test molecule $G$ and training set $\mathcal{T}$, its
**familiarity** is

$$
\phi(G) = \max_{G' \in \mathcal{T}} T\big(\mathbf{b}(G), \mathbf{b}(G')\big),
$$

where $\mathbf{b}(\cdot) \in \{0,1\}^{2048}$ is the Morgan (ECFP4) fingerprint
of radius 2 — a vector of bits, each recording whether some small local piece
of structure is present — and $T$ is the Tanimoto coefficient:

$$
T(\mathbf{a}, \mathbf{b}) = \frac{|\mathbf{a} \wedge \mathbf{b}|}{|\mathbf{a} \vee \mathbf{b}|}
= \frac{\sum_i a_i b_i}{\sum_i a_i + \sum_i b_i - \sum_i a_i b_i} \in [0,1].
$$

Tanimoto is the fraction of bits two molecules share out of all the bits either
one has. So $\phi(G)$ says how similar a test molecule is to its closest
neighbour in training: near 1 means something almost identical was in training,
and small means nothing in training looks like it.

What we study is then the **familiarity profile** — ROC-AUC measured separately
in each third of the test set, sorted by $\phi$. That is a curve, not a number,
and $\Delta$ turns out to be one heavily averaged summary of it. We report the
two ends of the curve, $\mathrm{AUC}(\text{high}) - \mathrm{AUC}(\text{low})$,
and call it the **familiarity drop**.

We address the second problem by running every model on *two* scaffold splits
of each dataset — one we build, one published with the benchmark — and treating
the disagreement between them as a result.

> **Figure 2.** *Three ways to split the same molecules.* The same dataset
> divided by (a) a random split, (b) our scaffold split, and (c) the official
> published scaffold split, with the average similarity between a test molecule
> and its nearest training molecule underneath (MolHIV: 0.614 / 0.532 / 0.443).
> All three are described in the literature with one or two words, but they
> give models measurably different problems.

### 1.5 Research questions and contributions

- **Q1.** Among fixed fingerprints, bond-level message passing, pretrained
  graph networks and SMILES transformers, which handles unfamiliar molecules
  best, and does that ranking match the ranking by overall scaffold-split
  ROC-AUC?
- **Q2.** Is a reported scaffold-split score a property of the model, so that
  numbers from different papers can be compared?
- **Q3.** Can we still trust a model's confidence as molecules get less
  familiar, which is the situation where confidence would actually be used?

Our contributions are:

1. The scaffold gap understates the effect it was built to measure: median
   $+0.010$ ROC-AUC, against a median $0.139$ familiarity drop on the same test
   sets (§6.1–6.2).
2. Models separate by representation and model type rather than by dataset.
   Pretrained ChemBERTa degrades least (0.100) and the feed-forward network
   most (0.238) — more than twice a random forest trained on *identical
   features* (§6.2).
3. A scaffold-split score is not a property of a model. Two reasonable
   splitting procedures on the same molecules differ by up to 0.26 ROC-AUC,
   more than any difference between models (§6.3).
4. The aggregate ranking inverts on the cases that matter: the best model on
   average places seventh of ten on the least familiar third of the official
   test sets (§6.4).

---

## 2. Related work

We group previous work by the four representations we compare, and note for
each where it leaves the measurement problem of §1.4 unaddressed.

**Learned molecular representations.** MoleculeNet [4] assembled the benchmark
suite this field still uses and made the scaffold split the standard test of
generalization to new chemistry; BACE and BBBP both come from it. Yang et al.
[2] introduced the directed message-passing network (D-MPNN) and showed that
representations learned from the molecular graph beat fixed hand-designed
features on many tasks. That result is why graph networks became the default
here, and D-MPNN is the model used in the antibiotic study [1]. The Open Graph
Benchmark [5] standardised ogbg-molhiv with an official scaffold split,
specifically so results would be comparable across papers. *These papers treat
scaffold splitting as the measuring tool. None asks whether a single number
from that tool is well defined. §6.3 shows it is not.*

**Pretraining graph networks.** Hu et al. [3] studied self-supervised
pretraining for graph networks and reported something unusually careful:
combining node-level pretraining (masking atom attributes, predicting context)
with graph-level supervised pretraining helps transfer, but *naive* pretraining
— graph-level alone — can make things worse, which they call negative transfer.
Their backbone is the Graph Isomorphism Network of Xu et al. [9]. *We test the
transfer claim on three datasets against a from-scratch control. The benefit is
uneven, and on BBBP it reverses (§6.2).*

**Sequence models.** ChemBERTa [6] discards the graph, treating a molecule as
its SMILES string and applying masked-language-model pretraining over millions
of unlabeled molecules. It is usually reported as roughly comparable to graph
models on benchmark averages, which has kept it a second choice in this field.
*We find the benchmark average is exactly where its advantage is hidden: it is
the only representation we tested that gets relatively better as molecules
become less familiar (§6.2).*

**Uncertainty and calibration.** Deep ensembles [7] and Monte-Carlo dropout [8]
are the two standard ways to get uncertainty out of a neural network without
going fully Bayesian, and both are reported to improve calibration under
distribution shift. *For screening this matters more than accuracy, since a
model that is wrong but knows it is wrong is still useful for sorting. We
therefore evaluate both across the familiarity axis rather than on the test set
as a whole (§6.5).*

**Applicability domain.** The question we ask — how far from its training data
can a model be trusted — predates deep learning. In QSAR modelling it is called
the *applicability domain* problem and is usually measured with the same
nearest-neighbour similarity we use. *Our contribution is not the measure but
the observation that modern graph-learning benchmarks have largely dropped it
in favour of one averaged number, and that doing so hides effects ten times
larger than the ones the benchmark reports.*

**[fill]** Two or three citations needed here: a QSAR applicability-domain
reference, and if possible an existing criticism of scaffold splitting. This
paragraph currently makes a historical claim with nothing behind it.

---

## 3. Data and splits

### 3.1 Datasets

All three are public, real lab data and standard in this field [4,5]. We use
three so a finding has to survive a change of task, size and class balance.

| dataset | molecules | % active | what the label means |
|---|---|---|---|
| MolHIV (ogbg-molhiv) | 41,127 | 3.5% | blocks HIV replication |
| BACE | 1,513 | **[fill]** | blocks the human BACE-1 enzyme |
| BBBP | 2,039 | **[fill]** | crosses the blood–brain barrier |

MolHIV is our main dataset: biggest, only 3.5% active (realistic for
screening), and it ships with an official scaffold split. BACE and BBBP are
about twenty times smaller and roughly balanced, and test whether conclusions
survive having little data. Their test sets hold 152 and about 200 molecules,
which limits what we can conclude from them, and we say so where it matters.

*(**[fill]**: `python scripts/verify_splits.py` prints `pos_rate` and the
ring-free molecule count per dataset on its header line.)*

### 3.2 How we build the scaffold split

Scaffolds come from RDKit's `MurckoScaffoldSmiles`, ignoring stereochemistry.
We group molecules by scaffold and assign each group **whole** to train, valid
or test, which is what guarantees no test molecule shares a core with a
training molecule. Groups are shuffled using the split seed, largest families
first, and each goes to whichever set is furthest below its target size.
Targets are 80/10/10. Seeds 0, 1 and 2 give three different splits.

Two of these details are real decisions, and both affect results.

**Molecules with no rings are not one family.** A ring-free molecule returns an
empty scaffold string, and the usual implementation files all of them under
that one key. That creates a single huge fake family whose members have nothing
in common except lacking a ring. In our development runs this family held 23%
of a 5,000-molecule set, and the splitter handed the whole thing to validation,
which then had zero active molecules and silently disabled early stopping. We
treat each ring-free molecule as its own family instead. They end up on both
sides of the split, which is correct: they are not relatives.

**Our method makes our split easier than Chemprop's.** Chemprop's
`scaffold_balanced` fills training to capacity first, so all the largest
scaffold families land in training. Our rule fills whichever set is emptiest,
which hits the 80/10/10 targets much more closely but lets a large family land
in test — and a large family of similar molecules on the test side raises that
test set's measured familiarity. So our scaffold split is, by construction, a
**gentler** test than one that forces the big families into training. We say so
plainly because it is the most likely explanation for the gap in §6.3, and
because it is exactly the kind of choice normally left unstated behind the
words "scaffold split".

### 3.3 The three splits

| split | how it is built | seeds | what it measures |
|---|---|---|---|
| `random` | uniform 80/10/10 | 0,1,2 | roughly $R_{\text{in}}$ |
| `scaffold` | ours, §3.2 | 0,1,2 | roughly $R_{\text{out}}$ |
| `scaffold_official` | published with the benchmark [5] | one split only | outside reference point |

The official split is published as a single partition with no seeds, so every
official-split number rests on one training run per model. Differences below
about 0.03 ROC-AUC should not be taken seriously.

### 3.4 Checking the splits

`scripts/verify_splits.py` checks five things for every dataset, split and
seed: every molecule lands in exactly one set; no index appears twice; the
validation set is non-empty and has at least one active; no ring-bearing
scaffold appears in both train and test; and the scaffold split's test
molecules really are less similar to training than the random split's. Our
splits pass all five.

Running the same check on the official split reports some shared scaffolds.
This is a difference in definition, not a leak: OGB computes scaffolds with
`includeChirality=True`, so mirror-image versions of one skeleton are different
families for them and the same family for us. We report the count and do not
treat it as a fault in the published split. **[fill — run in Colab, record the
counts.]**

### 3.5 Fingerprints and familiarity in practice

Morgan fingerprints (radius 2, 2,048 bits) are computed once per dataset and
cached, with the cache checked against the dataset's row count so a stale cache
cannot quietly point at the wrong molecules. The fingerprint baselines and the
familiarity analysis read the same array, so the random forest, the
feed-forward network and the familiarity axis are all defined over identical
features.

RDKit cannot parse seven SMILES strings in MolHIV, and those rows become
all-zero vectors. Tanimoto to an all-zero vector is exactly 0, so they would
look like the *least familiar* molecules in the set — not because their
chemistry is strange but because there is none to compare. They stay in the
dataset and the splits, since every saved prediction refers to row numbers in
the full table, and we drop them from the familiarity analysis only.

We use **equal-count** bins rather than fixed similarity cutoffs. With 3.5%
active molecules, fixed cutoffs at 0.3 and 0.5 leave too few actives in the low
bin on MolHIV and BACE to compute an AUC at all. Bin edges depend only on the
dataset, split and seed, never on the model, so every model is scored against
identical bins.

Scaffold split, seed 0:

| dataset | bin sizes (low/med/high) | Tanimoto ranges |
|---|---|---|
| MolHIV | 1371 / 1370 / 1374 | 0.10–0.45, 0.45–0.59, 0.59–1.00 |
| BACE | 51 / 49 / 52 | 0.23–0.72, 0.73–0.78, 0.78–1.00 |
| BBBP | 67 / 64 / 69 | 0.17–0.39, 0.39–0.57, 0.58–0.94 |

---

## 4. Methods

We compare four ways of representing a molecule, each with uncertainty
variants, for 15 configurations in total. This is a comparison of
representations, not an architecture search: every model trains on the same
splits, runs through the same evaluation system, and is tuned only on
validation.

**Fingerprint baselines (fixed features).** A Morgan fingerprint looks at the
neighbourhood around each atom out to radius $r$, hashes it, and sets a bit.
The result is a 2,048-bit vector where each bit says whether some small piece
of structure is present, fixed before any learning happens. On top of it we
train a **random forest**, whose splits essentially ask "is substructure $i$
present?", and a **feed-forward network** **[fill — layer sizes, dropout,
optimizer, early stopping: Ani]**. These two use exactly the same features,
which later makes them the cleanest controlled comparison in the study.

**D-MPNN (learned graph features).** Messages travel along *directed bonds*
rather than sitting on atoms:

$$
h^{t+1}_{vw} = \tau\Big(h^0_{vw} + W_m \sum_{k \in N(v) \setminus \{w\}} h^t_{kv}\Big),
$$

where $\tau$ is the activation. Leaving $w$ out of the sum stops a message from
being sent straight back down the bond it came from, a known problem with
atom-based message passing. After $T$ rounds the atom vectors are summed into
one molecule vector and fed to a small network. **[fill — $T$, hidden size,
optimizer, epochs: Nino]**

**GIN, with and without pretraining.** The Graph Isomorphism Network [9]
updates each atom as

$$
h_v^{(k)} = \mathrm{MLP}^{(k)}\Big((1 + \epsilon^{(k)}) \cdot h_v^{(k-1)} + \sum_{u \in N(v)} h_u^{(k-1)}\Big).
$$

Summing with a learned $\epsilon$ keeps different neighbourhoods distinct,
which makes GIN as expressive as a message-passing network can be.
`gin_pretrained` follows Hu et al. [3]: node-level self-supervised pretraining
on unlabeled molecules, then graph-level supervised pretraining, then
fine-tuning on our task. `gin_scratch` is the same architecture from random
weights — the control that isolates what pretraining contributes. **[fill —
pretraining corpus, fine-tuning schedule: Nata]**

**ChemBERTa (text representation).** The molecule is written as a SMILES string
and treated as text. A transformer is pretrained by masking tokens over
millions of unlabeled SMILES, then fine-tuned with a classification head [6].
It never sees the graph and must work out connectivity from the string.
`chemberta_scratch` is the same model without pretraining. **[fill —
checkpoint, tokenizer, fine-tuning settings: Ana M.]**

**Uncertainty variants.** For each neural model we also run a **deep ensemble**
(average predicted probability over $M$ separately seeded models [7]) and **MC
dropout** ($M$ forward passes with dropout left on at test time [8]). All
ensemble members for seed $k$ use split file $k$, so every member is scored on
the same test molecules and only the model seed changes. **[fill — $M$: Ana
M.]**

**The familiarity analysis.** This part is ours rather than something from the
literature. It runs on saved predictions and retrains nothing:

1. Load the saved predictions for one (model, dataset, split, seed). Each file
   stores `y_true`, `y_prob` and the original row numbers `test_idx`.
2. Compute $\phi(G)$ for every test molecule against that split's own training
   set, using the cached fingerprints.
3. Drop molecules with all-zero fingerprints, and record how many.
4. Split the test set into three equal-sized bins by $\phi$. Edges depend only
   on the split, so every model on that split shares them.
5. Recompute ROC-AUC, PR-AUC and ECE inside each bin, and report the
   high-minus-low difference as the familiarity drop, averaged over seeds.

Because step 1 reads saved predictions, the whole analysis reruns without a GPU
and without retraining. A model added later can be scored against bins fixed
long before.

---

## 5. Evaluation protocol

Every model in the project, including every ensemble and MC-dropout variant,
trains and logs through one shared harness. Models train only on train, tune
only on valid, and touch test once. The harness computes the metrics, writes
one row per run, and saves per-molecule predictions along with original row
numbers — which is what made §4's after-the-fact analysis possible. No model
writes its own metrics and no result is edited by hand.

Our main metric is **ROC-AUC**: the probability that a randomly chosen active
molecule scores higher than a randomly chosen inactive one. That matches
screening, where only the order of the library matters. It also does not change
when the fraction of positives changes, which we rely on in §6.3. Since MolHIV
is only 3.5% positive we also report **PR-AUC**, which is sensitive to
imbalance. For calibration we use **expected calibration error**, the average
gap between a model's confidence and how often it is right:

$$
\mathrm{ECE} = \sum_{b} \frac{n_b}{N}\,\big|\,\mathrm{acc}(b) - \mathrm{conf}(b)\,\big|.
$$

The full grid is 15 configurations × 3 datasets × 2 splits × 3 seeds = **270
runs**, all complete (the missing-run audit comes back empty), plus 10
configurations on the official split at a single seed. **[fill — total compute
time and hardware, one sentence.]**

---

## 6. Results

### 6.1 By the standard measure, there is almost nothing to report

Across all 45 model–dataset pairs the scaffold gap runs from $-0.015$ to
$+0.053$ ROC-AUC, with a median of $+0.010$. Several models score *better* on
the scaffold split than the random one. Taken at face value, that is what the
standard protocol concludes: the choice of representation barely matters and
scaffold generalization is nearly free.

We report this first and without qualification, because it is what our project
would have concluded had we stopped where the protocol stops.

### 6.2 The same predictions, regrouped by familiarity

The average hides the shape of the test set. A scaffold split does make the
test set less familiar overall — average similarity to the nearest training
molecule falls from 0.614 to 0.532 on MolHIV, 0.793 to 0.743 on BACE and 0.590
to 0.490 on BBBP (seed 0) — but it still contains molecules at every level of
familiarity, and averaging lets the easy majority cover the hard tail.

Binning the same predictions by $\phi$ makes that tail visible. The drop from
the most familiar third to the least familiar third runs from **0.029 to
0.322**, median **0.139** — ten times the scaffold gap, computed from the very
same predictions.

> **Figure 3.** *ROC-AUC against familiarity third, one panel per dataset, one
> line per model family.* Every line slopes downward, but the slopes differ by
> a factor of ten. The scaffold gap of §6.1 is the vertical distance between
> two averages over these curves, which is why it reports so little.

**Table 1.** ROC-AUC on the least and most familiar thirds of the test set.
Scaffold split, averaged over three seeds.

*MolHIV*

| model | low | high | drop |
|---|---|---|---|
| chemberta | 0.740 | 0.859 | **0.120** |
| chemberta_mcd | 0.714 | 0.861 | 0.147 |
| rf | 0.753 | 0.906 | 0.153 |
| dmpnn_ens | 0.724 | 0.882 | 0.158 |
| chemberta_ens | 0.685 | 0.875 | 0.190 |
| dmpnn_mcd | 0.684 | 0.878 | 0.193 |
| dmpnn | 0.669 | 0.883 | 0.214 |
| gin_scratch | 0.646 | 0.874 | 0.228 |
| gin_pretrained | 0.635 | 0.887 | 0.252 |
| ffn_mcd | 0.563 | 0.882 | 0.319 |
| ffn | 0.562 | 0.882 | 0.320 |
| ffn_ens | 0.565 | 0.886 | **0.322** |

*BBBP*

| model | low | high | drop |
|---|---|---|---|
| chemberta_mcd | 0.914 | 0.968 | **0.054** |
| chemberta_ens | 0.905 | 0.960 | 0.056 |
| chemberta | 0.912 | 0.968 | 0.057 |
| dmpnn_mcd | 0.727 | 0.947 | 0.220 |
| dmpnn_ens | 0.723 | 0.950 | 0.226 |
| ffn_ens | 0.708 | 0.939 | 0.231 |
| dmpnn | 0.716 | 0.949 | 0.232 |
| gin_scratch | 0.722 | 0.963 | 0.241 |
| rf | 0.714 | 0.959 | 0.246 |
| ffn | 0.680 | 0.934 | 0.254 |
| ffn_mcd | 0.679 | 0.935 | 0.256 |
| gin_pretrained | 0.668 | 0.947 | **0.278** |

*BACE* — bins hold about 50 molecules each, so each AUC carries wide
uncertainty and the ordering inside this table should not be read closely.

| model | low | high | drop |
|---|---|---|---|
| rf | 0.863 | 0.920 | **0.057** |
| gin_pretrained | 0.825 | 0.883 | 0.059 |
| gin_scratch | 0.807 | 0.882 | 0.075 |
| dmpnn | 0.806 | 0.883 | 0.077 |
| dmpnn_ens | 0.822 | 0.903 | 0.081 |
| dmpnn_mcd | 0.791 | 0.874 | 0.083 |
| chemberta_mcd | 0.798 | 0.913 | 0.115 |
| chemberta_ens | 0.802 | 0.926 | 0.124 |
| chemberta | 0.793 | 0.918 | 0.125 |
| ffn | 0.787 | 0.926 | 0.139 |
| ffn_mcd | 0.783 | 0.926 | 0.143 |
| ffn_ens | 0.787 | 0.929 | **0.143** |

**Table 2.** Familiarity drop averaged over the three datasets, scaffold split.
This is the robustness ranking.

| model | mean drop |
|---|---|
| chemberta | 0.100 |
| chemberta_mcd | 0.105 |
| chemberta_ens | 0.123 |
| rf | 0.152 |
| dmpnn_ens | 0.155 |
| dmpnn_mcd | 0.165 |
| dmpnn | 0.174 |
| gin_scratch | 0.181 |
| gin_pretrained | 0.196 |
| ffn_ens | 0.232 |
| ffn | 0.238 |
| ffn_mcd | 0.239 |

Three things stand out.

**Pretrained ChemBERTa holds up best.** It loses 0.120 on MolHIV and 0.057 on
BBBP where every graph and fingerprint model loses 0.19–0.32 and 0.22–0.28. It
is the only representation here that gets relatively better as molecules become
less familiar, which fits its being the only model whose scaffold gap is
effectively zero ($-0.001$ averaged over datasets).

**On identical features, the feed-forward network falls apart and the random
forest does not.** Both train on the same 2,048-bit Morgan fingerprints from
the same split files. On MolHIV the FFN loses 0.320 and the random forest
0.153, even though the two are basically tied on familiar molecules (0.882 vs
0.906). The difference therefore comes from the type of model, not the
features: a forest of simple threshold rules handles being off the training
distribution better than a dense network on the same inputs. For a study meant
to compare representations, the sharpest single contrast turns out to be
between two models that share one.

**Graph models land in the middle, and pretraining does not help.** D-MPNN
loses 0.174 on average and `gin_pretrained` 0.196 — better than the fingerprint
network, clearly worse than the transformer. On BBBP `gin_pretrained` is the
worst model in the table (0.278), and its own from-scratch control
`gin_scratch` loses less (0.241). On these three tasks the pretraining recipe
of [3] did not transfer the way the original paper reports. That is a negative
result and we report it rather than hide it.

**A warning about the from-scratch transformers.** The three
`chemberta_scratch` variants have the smallest drops of any model (0.073–0.081),
which would nominally place them above pretrained ChemBERTa in Table 2. Reading
that as robustness would be wrong, and the reason differs by dataset. On MolHIV
and BACE the small drop reflects a low ceiling: `chemberta_scratch` reaches
only 0.785 on familiar MolHIV molecules where pretrained ChemBERTa reaches
0.859, and 0.816 overall on BACE against 0.877. A model that never does well on
easy molecules has less to lose on hard ones. On BBBP it is different — the two
are tied overall (0.954 vs 0.955) and both stay flat across bins — and there
the robustness looks real, coming from the SMILES representation rather than
from pretraining. **So the claim has to be conditional: the drop must be read
alongside the absolute score, and a small drop from a weak model is not
evidence of anything. Among models of similar strength, pretrained ChemBERTa
holds up best.**

### 6.3 One name, two different splits

Everything above treats "the scaffold split" as one thing. It is not. For each
dataset we also ran on the split published with the benchmark, and the two
disagree badly.

**Table 3.** ROC-AUC on our scaffold split versus the official one, seed 0.

| dataset | model | ours | official | difference |
|---|---|---|---|---|
| MolHIV | rf | 0.850 | 0.766 | −0.084 |
| MolHIV | ffn | 0.792 | 0.686 | −0.106 |
| MolHIV | chemberta | 0.808 | 0.787 | −0.021 |
| BACE | rf | 0.960 | 0.842 | −0.118 |
| BACE | ffn | 0.927 | 0.820 | −0.107 |
| BACE | chemberta | 0.912 | 0.808 | −0.104 |
| BBBP | rf | 0.901 | 0.657 | **−0.244** |
| BBBP | ffn | 0.882 | 0.620 | **−0.262** |
| BBBP | chemberta | 0.954 | 0.740 | **−0.214** |

On BBBP the two splits differ by more than 0.21 ROC-AUC for every model tested.
That is more than twenty times the median scaffold gap of §6.1, and it comes
entirely from a choice of splitting procedure that papers describe with the
same two words.

Two mechanisms are visible, and neither explains it alone.

**The official test sets are less familiar.** Average $\phi$ falls steadily from
random to ours to official in every dataset: MolHIV 0.614 / 0.532 / 0.443, BACE
0.793 / 0.743 / 0.592, BBBP 0.590 / 0.490 / 0.434. On MolHIV and BBBP about
half the official test set sits below 0.4 similarity to anything in training.
On BACE the share of such molecules rises from 1.3% to 21.7%, a change in kind
rather than degree. This fits §3.2: our rule lets large familiar families land
in test, and the official splitter deliberately maximises test diversity.

But the sizes do not line up. BBBP has the **smallest** change in average
familiarity ($-0.056$) and the **largest** collapse ($-0.244$ for the random
forest), while BACE has the largest familiarity change ($-0.151$) and a smaller
collapse ($-0.118$). Across all 90 (model, split) points the correlation
between a test set's average familiarity and the ROC-AUC obtained on it is
$r = +0.498$ — real, but nowhere near enough. **Lower familiarity does not
adequately explain the official-split penalty.**

**The official test sets are labelled differently.** The share of positives in
the BBBP test set is 74.1% under a random split and 77.0% under ours, but
**52.9%** under the official one — a 24-point shift, and the one dataset-level
number whose ordering matches the ordering of the collapse. This needs care.
ROC-AUC is a ranking measure and does not change when the fraction of positives
changes, as long as positives and negatives come from the same underlying
distributions; resampling our test set to 53% positive would leave its AUC
unchanged on average. **So the label shift is a symptom, not a cause.** It tells
us the official BBBP test set is a structurally different region of chemical
space, with different molecules carrying different labels, not a rarer sample
of the same one.

The conclusion is about measurement rather than models. **A scaffold-split
ROC-AUC is not a property of a model. It is a property of the model and the
splitting procedure together, and the splitting procedure is the bigger term.**

### 6.4 Inside the official split, the effect splits by representation

Binning inside a single test set removes both confounds at once, since every
bin shares a split, a labelling and a model. Median drop from the most to the
least familiar third, over the ten configurations with official runs:

| dataset | random | our scaffold | official |
|---|---|---|---|
| MolHIV | 0.190 | 0.150 | **0.304** |
| BACE | 0.013 | 0.119 | 0.097 |
| BBBP | 0.028 | 0.056 | **−0.014** |

On MolHIV the effect doubles. The extreme case is the feed-forward network,
which scores **0.400** on the least familiar third — worse than guessing —
against 0.822 on the most familiar third of the same test set.

On BBBP the effect disappears, and the reason is the type of model rather than
the dataset:

**Table 4.** BBBP, official split, by model.

| model | low third | high third | drop |
|---|---|---|---|
| ffn_mcd | 0.491 | 0.724 | **+0.234** |
| ffn | 0.490 | 0.722 | +0.231 |
| ffn_ens | 0.502 | 0.719 | +0.216 |
| rf | 0.599 | 0.744 | +0.145 |
| chemberta_scratch_ens | 0.746 | 0.736 | −0.011 |
| chemberta | 0.766 | 0.748 | −0.018 |
| chemberta_ens | 0.766 | 0.740 | −0.027 |
| chemberta_mcd | 0.777 | 0.747 | −0.029 |
| chemberta_scratch_mcd | 0.752 | 0.655 | −0.097 |
| chemberta_scratch | 0.755 | 0.655 | **−0.100** |

Every fingerprint-based model degrades; every SMILES transformer is flat or
goes the other way. This turns a caveat of ours into a finding: **the
familiarity axis depends on the representation it is measured in.** It measures
distance in fingerprint space, which is the right notion of "new" for a model
that reads fingerprints and an approximation of unknown quality for one that
reads SMILES. A molecule can be unprecedented to a random forest and ordinary
to a transformer pretrained on millions of strings.

**The ranking flips.** Ranked by ROC-AUC on the least familiar third of the
official test set:

| rank | MolHIV | BBBP |
|---|---|---|
| 1 | chemberta_scratch 0.686 | chemberta_mcd 0.777 |
| 2 | chemberta_scratch_ens 0.649 | chemberta_ens 0.766 |
| 3 | chemberta_scratch_mcd 0.629 | chemberta 0.766 |
| … | *(all ChemBERTa variants)* | *(all ChemBERTa variants)* |
| 7 | **rf 0.577** | **rf 0.599** |
| 10 | ffn 0.400 | ffn 0.490 |

The random forest is the best model in this study on average, with the best
scaffold-split ROC-AUC on MolHIV (0.835) and BACE (0.901). On the least
familiar third of the official MolHIV and BBBP test sets it comes seventh of
ten, behind every transformer variant. On BACE it stays first (0.821), so this
is two datasets of three rather than a clean reversal. **The random forest's
advantage is an advantage on familiar molecules** — for the screening campaign
this project is about, the wrong place to be strong.

One result goes against our story and we report it rather than bury it. On
MolHIV's least familiar third, `chemberta_scratch` (0.686) beats pretrained
ChemBERTa (0.589) despite losing overall (0.743 vs 0.787). Read with the
low-ceiling warning above, this suggests pretraining mostly helps on familiar
molecules, and that the transformer family's robustness comes largely from the
SMILES representation itself.

### 6.5 Does confidence survive unfamiliarity?

**[fill — this subsection answers Q3 and does not exist yet.]** What is needed
is ECE computed *inside* each familiarity bin: does calibration get worse as
molecules get less familiar, and do deep ensembles and MC dropout fix it? Step
5 of §4's procedure already computes ECE per bin, so this needs one analysis
pass over saved predictions and no retraining.

What we can already say is that neither uncertainty method changes robustness
much: `dmpnn` 0.174 → `dmpnn_ens` 0.155, `ffn` 0.238 → `ffn_ens` 0.232,
`chemberta` 0.100 → `chemberta_mcd` 0.105 (Table 2). Ensembling and MC dropout
move the familiarity drop by less than seed noise in most cases. That is itself
worth saying: **methods that improve calibration on the test set as a whole do
not make a model robust to unfamiliar molecules.** If the ECE-by-bin result
cannot be produced in time, this paragraph stands and Q3 in §1.5 should be
narrowed to match.

> **Figure 4.** Reliability diagrams averaged over seeds, scaffold split, for
> the headline subset of models. *The caption should say what perfect
> calibration looks like on these axes and which models sit above or below the
> diagonal.*

---

## 7. Discussion

**Where each approach wins.** The random forest is excellent on familiar
chemistry and on small datasets and is cheap to train; it should not be written
off as a baseline, and on BACE it is the best model we tested anywhere.
Pretrained ChemBERTa is what to use when the test molecules are genuinely new,
which is the screening case. D-MPNN sits in the middle and, in our results, has
no situation where it is clearly the right choice — weaker than [2] would
predict, probably because our datasets are small for what message passing
needs. GIN pretraining did not reproduce the benefit reported in [3] on these
three tasks, and on BBBP it is worse than its own from-scratch control.

**Where our analysis is weak.** Several of these limit the conclusions
directly.

- *Familiarity is measured with fingerprints.* §6.4 shows this is not a neutral
  choice: the axis lives in the feature space two of our baselines train in. We
  think the main conclusion survives, since the transformer degrades least even
  on an axis that should favour fingerprint models, but any claim about *how
  much* a transformer degrades is measured in a space it does not use.
- *Fingerprints collide.* On our scaffold split, 31–39 of about 4,114 MolHIV
  test molecules still share an identical Morgan fingerprint with a training
  molecule (1 of 152 on BACE, 1 of 205 on BBBP). This is not leakage — scaffold
  separation is exact — but radius-2 fingerprints cannot tell a 14-carbon chain
  from a 17-carbon one. The familiarity axis therefore slightly *overstates*
  how unfamiliar those molecules are, making our reported drops a mild
  underestimate.
- *The official split has one partition and one seed.* Every official number
  rests on a single training run, so differences below about 0.03 should not be
  read. The effects we emphasise (0.21–0.26 on BBBP, the 0.304 median on
  MolHIV) are ten times larger than seed noise seen elsewhere.
- *Official coverage is 10 of 15 configurations.* D-MPNN and GIN have no
  official-split runs, so §6.3 and §6.4 cover fingerprint models and SMILES
  transformers only. Whether message passing behaves the same way is untested,
  and that is the most direct extension of this work.
- *BACE is small* — 152 test molecules, about 50 per bin. The ordering inside
  the BACE table should not be read closely.
- *We infer the mechanism rather than verify it.* We measured that the official
  test sets are less familiar and differently labelled, but did not read the
  published splitting code. The explanation in §3.2 and §6.3 fits the evidence
  without being confirmed.

**What worked and what cost us.** The decision that paid off was building one
shared harness and one split module before anyone trained a model. Because
every prediction was saved with its original row numbers, the entire
familiarity analysis — the main contribution of this project — was possible
afterwards, with no retraining and no GPU. The decision that cost us was
underestimating coordination: keeping 270 runs consistent across five people
took an audit script, a missing-run report, and more than one round of
regenerating tables after late runs arrived. **[check — Nata and Nino, anything
to add about GIN or D-MPNN compute specifically?]**

---

## 8. Conclusion

We set out to compare molecular representations under the scaffold split and
found that the measuring tool could not answer the question. Measured by the
gap between random and scaffold splits, fifteen models look more or less
interchangeable, with a median penalty of 0.010 ROC-AUC. Measured by
performance on the least familiar third of the test set they separate clearly:
a median penalty of 0.139 and a spread from 0.03 to 0.32 that follows the type
of model and the representation rather than the difficulty of the dataset. And
two splits of the same molecules, both correctly called scaffold splits, give
ROC-AUC values differing by as much as 0.26.

The practical conclusion is narrow and we think it is solid. A single
scaffold-split number describes neither a model nor a dataset. Comparisons made
across different split implementations — which is most comparisons against
published baselines — do not mean much unless the splitting procedure is
stated. And for anyone picking a model to rank a screening library, the number
to report is not an average over the test set but performance on its unfamiliar
tail, where the ranking can flip.

---

## 9. Individual contributions

**[fill — one sentence each, written by each member.]**

Ana Baramashvili built the data layer: RDKit featurization, Murcko scaffold
grouping, the three split implementations and the script that verifies them,
the fingerprint cache, and the familiarity analysis of §4 and §6.2–6.4. Ani
Bidzinashvili built the shared evaluation harness and the fingerprint baselines
(random forest, feed-forward network, and their ensemble and MC-dropout
variants). Nino Ghonghadze implemented and tuned the D-MPNN. Nata Bobokhidze
implemented GIN pretraining and fine-tuning. Ana Mkervalishvili implemented the
ChemBERTa fine-tuning pipeline, the deep-ensemble and MC-dropout machinery, and
the calibration analysis. All five authors worked on the writing.

The work that took far longer than expected was not implementing models but
keeping 270 runs comparable across five people and one shared results format. A
full day went into an audit that turned up a silently incomplete coverage
report and four missing runs. **[check — confirm, or replace with whatever
actually cost you the most time.]**

---

## References

[1] Stokes, J. M., Yang, K., Swanson, K., Jin, W., Cubillos-Ruiz, A., Donghia, N. M., et al. (2020). A deep learning approach to antibiotic discovery. *Cell*, 180(4), 688–702.

[2] Yang, K., Swanson, K., Jin, W., Coley, C., Eiden, P., Gao, H., et al. (2019). Analyzing learned molecular representations for property prediction. *J. Chem. Inf. Model.*, 59(8), 3370–3388.

[3] Hu, W., Liu, B., Gomes, J., Zitnik, M., Liang, P., Pande, V., & Leskovec, J. (2020). Strategies for pre-training graph neural networks. *arXiv:1905.12265*.

[4] Wu, Z., Ramsundar, B., Feinberg, E. N., Gomes, J., Geniesse, C., Pappu, A. S., Leswing, K., & Pande, V. (2018). MoleculeNet: A benchmark for molecular machine learning. *Chemical Science*, 9(2), 513–530.

[5] Hu, W., Fey, M., Zitnik, M., Dong, Y., Ren, H., Liu, B., Catasta, M., & Leskovec, J. (2020). Open graph benchmark: Datasets for machine learning on graphs. *arXiv:2005.00687*.

[6] Chithrananda, S., Grand, G., & Ramsundar, B. (2020). ChemBERTa: Large-scale self-supervised pretraining for molecular property prediction. *arXiv:2010.09885*.

[7] Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *arXiv:1612.01474*.

[8] Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation: Representing model uncertainty in deep learning. *arXiv:1506.02142*.

[9] Xu, K., Hu, W., Leskovec, J., & Jegelka, S. (2019). How powerful are graph neural networks? *arXiv:1810.00826*.

**[fill]** Add 2–3 references for the applicability-domain paragraph in §2.

*Note: the author list for [2] in our proposal was wrong — middle initials had
been expanded into separate surnames. Corrected above; check against the
published paper before submitting.*

---

## Trimming guidance

This draft is longer than 6 pages. Cut in this order:

1. **The method paragraphs in §4.** D-MPNN, GIN and ChemBERTa are published
   models. Keep one equation each, cite the paper, and delete any sentence that
   just repeats the citation.
2. **The BACE table in §6.2.** Weakest evidence (bins of 50), and the text
   already says so. Move to an appendix or cut to one line.
3. **§6.1.** Can be two sentences plus the range.
4. **§2.** Compress each paragraph to one sentence of setup plus the "what we
   do differently" sentence.
5. **The bullet list in §7.** Merge the two shortest bullets into prose.

Do **not** cut §1.4, Tables 2–4, the two-mechanism argument in §6.3, or the
limitations. Those carry the Significance and Problem Statement rubric points.
