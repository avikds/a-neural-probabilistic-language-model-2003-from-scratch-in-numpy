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

## Results

```
[1] 200,000 training, 50,000 validation and 50,000 test tokens of stories
    words seen at most 3 times merged into <rare>: |V| = 2,493; <rare> is 1.7% of the training and 3.1% of the test tokens
    (paper, Brown corpus: 800,000 / 200,000 / 181,041 tokens, |V| = 16,383)
    most frequent: . the and , to a " was she he it they her said !

[2] interpolated trigram: weights of (p0, p1, p2, p3) per context-frequency bin, 5 EM iterations on validation
    bin 13: context seen     0 to     0 times, 10.8% of validation, weights 0.04 0.29 0.67 0.00
    bin 12: context seen     1 to     2 times,  9.5% of validation, weights 0.03 0.23 0.59 0.15
    bin 11: context seen     3 to     8 times, 13.4% of validation, weights 0.04 0.17 0.51 0.29
    bin 10: context seen     9 to    23 times, 14.1% of validation, weights 0.05 0.10 0.45 0.41
    bin  9: context seen    24 to    66 times, 16.5% of validation, weights 0.05 0.07 0.36 0.52
    bin  8: context seen    67 to   181 times, 13.8% of validation, weights 0.04 0.04 0.31 0.61
    bin  7: context seen   185 to   485 times,  9.4% of validation, weights 0.05 0.02 0.34 0.59
    bin  6: context seen   520 to   850 times,  7.2% of validation, weights 0.02 0.01 0.20 0.78
    bin  5: context seen 1,382 to 2,010 times,  5.3% of validation, weights 0.03 0.00 0.38 0.58
    perplexity: validation 42.0, test 42.5   (paper, Brown: 352 / 336)

[3] the network: m = 30 features per word, h = 50 tanh units, no direct connections
    n = 5: 207,983 parameters; the output units do 95.4% of the operations per example
    n = 3: 204,983 parameters; the output units do 97.6% of the operations per example
    the paper's AP News network (|V| = 17,964, n = 6, m = 100, h = 60, direct): 11,904,264 parameters, output share 99.7%
    output layer split into 64 blocks of up to 39 units: same probabilities True, same output gradients True

[4] training: batches of 100, eps0 = 1, r = 1e-4, weight decay 1e-4, 5 epochs, early stopping
    (the paper updates after every single word, with eps0 = 1e-3, r = 1e-8 and 10 to 20 epochs; batches of
    100 make NumPy fast enough to train in about a minute, so the learning rate is larger and decays faster)
    n = 5: validation perplexity after each epoch 57.5 45.8 41.3 39.0 37.3
    n = 3: validation perplexity after each epoch 62.3 50.3 46.0 42.7 41.4

[5] perplexity on the same validation and test words
    model                                       train   valid    test   paper (Brown, test)
    interpolated trigram                            -    42.0    42.5   336
    network, n = 5 (4 words of context)          34.2    37.3    38.0   279 (n = 5, h = 50, direct)
    network, n = 3 (2 words of context)          38.5    41.4    41.3   293 (n = 3, h = 50, direct)
    network n = 5 + trigram, weight 0.5             -    32.8    33.3   252 (n = 5, h = 100, mixed)
    network n = 5 + trigram, weight 0.63 (fitted)   -    32.6    33.0
    the trigram's test perplexity is 12% above the n = 5 network's and 28% above the mixture's
    (paper: 336 for the trigram against 252 for its best network, 33% above)

[6] nearest words by learned feature vector, n = 5 network (the paper leaves this analysis to future work)
        he: lucy, mary, james, grace, gary, linda
       cat: rabbit, church, life, dave, spot, wand
       red: green, yellow, blue, white, tall, broken
       ran: walked, runs, goes, comes, stepped, rushed
     happy: agreed, room, relieved, fight, wolf, tight
       mom: mommy, man, mummy, dad, teacher, mum
       the: ben's, another, our, orange, sara's, mom's
       big: soft, green, deep, white, blue, red
```
