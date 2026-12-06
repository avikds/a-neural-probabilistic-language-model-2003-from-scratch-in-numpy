# A Neural Probabilistic Language Model (2003) from Scratch in NumPy

A Neural Probabilistic Language Model (Bengio, Ducharme, Vincent and Jauvin, 2003), rebuilt in NumPy with every gradient written by hand, on words rather than characters. Cut a stream of English stories into a training, a validation and a test part, merge rare words into one symbol, and build the paper's baseline: the interpolated trigram, which mixes a uniform, a unigram, a bigram and a trigram estimate with weights that depend on how often the context was seen and are fitted by EM on the validation set. Then build the paper's network: a shared matrix C of word feature vectors, the concatenated features of the previous words, a tanh hidden layer, optional direct connections, and a softmax over the whole vocabulary, with the backward pass that also updates the rows of C. Count its parameters with the paper's formula, see that nearly all the computation sits in the output layer, and split that layer into blocks the way the paper spread it over a cluster of processors. Finally train it with weight decay, a decreasing learning rate and early stopping, and reproduce the paper's comparisons: the network beats the interpolated trigram on test perplexity, a longer context helps it, and averaging the two models' probabilities beats both.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** build_vocab
- [x] **2.** context_windows
- [x] **3.** trigram_predictors
- [x] **4.** fit_interpolation
- [x] **5.** init_nplm
- [x] **6.** nplm_forward
- [x] **7.** nplm_backward
- [x] **8.** sgd_update
- [x] **9.** output_cost_share
- [x] **10.** parallel_output_layer
- [x] **11.** train_nplm
- [x] **12.** fit_mix_weight
- [x] **13.** nearest_words

---

Built on Deep-ML.
