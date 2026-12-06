"""
A Neural Probabilistic Language Model (2003) from Scratch in NumPy scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""A Neural Probabilistic Language Model (Bengio, Ducharme, Vincent and Jauvin, 2003) in NumPy.

Story: cut 300,000 tokens of stories into training, validation and test parts,
merge rare words, and build the paper's baseline, an interpolated trigram with
EM-fitted weights per context-frequency bin. Count the network's parameters
and the share of the work in its output layer, and check the block-by-block
output layer the paper ran on a cluster. Train the network with 4 and with 2
words of context, compare test perplexities with the trigram, mix the network
with the trigram, and look at the nearest neighbours of a few learned word
feature vectors. Takes about two minutes on one CPU core.
"""
import re
import numpy as np


WORD_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)*|[0-9]+|[^\sa-z0-9]")


def load_corpus(n_train, n_valid, n_test):
    """Three consecutive pieces of one stream of English text: (train, valid, test), lists of tokens.

    The stream is the TinyStories stories in their stored order, lower-cased, cut into words and punctuation
    marks (every punctuation mark is its own token), with the token "<story>" after each story. The first
    n_train tokens are the training set, the next n_valid the validation set, the next n_test the test set."""
    import dml_data
    swap = {"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u2014": "-", "\u2013": "-"}
    need = n_train + n_valid + n_test
    tokens = []
    for story in dml_data.load("tinystories").stories:
        text = story.lower()
        for a, b in swap.items():
            text = text.replace(a, b)
        tokens.extend(WORD_PATTERN.findall(text.encode("ascii", "ignore").decode()))
        tokens.append("<story>")
        if len(tokens) >= need:
            break
    return tokens[:n_train], tokens[n_train:n_train + n_valid], tokens[n_train + n_valid:need]


def main():
    N_TRAIN, N_VALID, N_TEST = 200000, 50000, 50000
    M_FEAT, H_HID, EPOCHS = 30, 50, 5

    # ---- 1. The corpus ----
    train, valid, test = load_corpus(N_TRAIN, N_VALID, N_TEST)
    vocab = build_vocab(train)
    V = len(vocab)
    tr, va, te = encode(train, vocab), encode(valid, vocab), encode(test, vocab)
    print(f"[1] {N_TRAIN:,} training, {N_VALID:,} validation and {N_TEST:,} test tokens of stories")
    print(f"    words seen at most 3 times merged into <rare>: |V| = {V:,}; <rare> is {(tr == 0).mean():.1%} of the "
          f"training and {(te == 0).mean():.1%} of the test tokens")
    print("    (paper, Brown corpus: 800,000 / 200,000 / 181,041 tokens, |V| = 16,383)")
    print("    most frequent:", " ".join(vocab[1:16]))

    # ---- 2. The interpolated trigram ----
    T = len(tr)
    Pv, fv = trigram_predictors(tr, va, V)
    Pt, ft = trigram_predictors(tr, te, V)
    alpha = fit_interpolation(Pv, fv, T, n_iter=5)
    tri_v = interpolated_probs(Pv, fv, T, alpha)[2:]
    tri_t = interpolated_probs(Pt, ft, T, alpha)[2:]
    qv = context_bins(fv, T)
    print("\n[2] interpolated trigram: weights of (p0, p1, p2, p3) per context-frequency bin, 5 EM iterations on validation")
    for q in sorted(set(qv.tolist()), reverse=True):
        seen = fv[qv == q]
        print(f"    bin {q:>2}: context seen {int(seen.min()):>5,} to {int(seen.max()):>5,} times, {(qv == q).mean():5.1%} of "
              f"validation, weights " + " ".join(f"{v:.2f}" for v in alpha[q]))
    print(f"    perplexity: validation {perplexity(tri_v):.1f}, test {perplexity(tri_t):.1f}   (paper, Brown: 352 / 336)")

    # ---- 3. Size and cost of the network ----
    print(f"\n[3] the network: m = {M_FEAT} features per word, h = {H_HID} tanh units, no direct connections")
    for n in (5, 3):
        print(f"    n = {n}: {count_params(V, n, M_FEAT, H_HID, False):,} parameters; the output units do "
              f"{output_cost_share(V, n, M_FEAT, H_HID, direct=False):.1%} of the operations per example")
    print(f"    the paper's AP News network (|V| = 17,964, n = 6, m = 100, h = 60, direct): "
          f"{count_params(17964, 6, 100, 60, True):,} parameters, output share {output_cost_share(17964, 6, 100, 60):.1%}")
    p = init_nplm(V, 5, M_FEAT, H_HID, seed=0)
    Xc, Yc = context_windows(va[:10], 5)
    probs, cache = nplm_forward(p, Xc[:1])
    out = parallel_output_layer(cache["a"][0], p["U"], p["b"], int(Yc[0]), 64)
    g = nplm_backward(p, Xc[:1], Yc[:1], probs, cache)
    same_grad = bool(np.allclose(out[2], -g["U"]) and np.allclose(out[3], -g["b"]))
    print(f"    output layer split into 64 blocks of up to {block_ranges(V, 64)[0][1]} units: same probabilities "
          f"{bool(np.allclose(out[0], probs[0]))}, same output gradients {same_grad}")

    # ---- 4. Training ----
    print(f"\n[4] training: batches of 100, eps0 = 1, r = 1e-4, weight decay 1e-4, {EPOCHS} epochs, early stopping")
    print("    (the paper updates after every single word, with eps0 = 1e-3, r = 1e-8 and 10 to 20 epochs; batches of")
    print("    100 make NumPy fast enough to train in about a minute, so the learning rate is larger and decays faster)")
    results = {}
    for n in (5, 3):
        X, Y = context_windows(tr, n)
        Xv, Yv = context_windows(va, n)
        Xt, Yt = context_windows(te, n)
        p = init_nplm(V, n, M_FEAT, H_HID, direct=False, seed=0, dtype=np.float32)
        best, history = train_nplm(p, X, Y, Xv, Yv, epochs=EPOCHS, batch=100, eps0=1.0, r=1e-4, decay=1e-4, seed=0)
        cut = 5 - n
        results[n] = (best, target_probs(best, Xv, Yv)[cut:], target_probs(best, Xt, Yt)[cut:],
                      perplexity(target_probs(best, X, Y)))
        print(f"    n = {n}: validation perplexity after each epoch " + " ".join(f"{v:.1f}" for v in history))

    # ---- 5. The comparison ----
    print("\n[5] perplexity on the same validation and test words")
    print("    model                                       train   valid    test   paper (Brown, test)")
    print(f"    interpolated trigram                            -  {perplexity(tri_v):6.1f}  {perplexity(tri_t):6.1f}   336")
    paper = {5: "279 (n = 5, h = 50, direct)", 3: "293 (n = 3, h = 50, direct)"}
    for n in (5, 3):
        best, pv, pt, ptrain = results[n]
        print(f"    network, n = {n} ({n - 1} words of context)        {ptrain:6.1f}  {perplexity(pv):6.1f}  {perplexity(pt):6.1f}   {paper[n]}")
    best, pv, pt, _ = results[5]
    w = fit_mix_weight(pv, tri_v)
    print(f"    network n = 5 + trigram, weight 0.5             -  {perplexity(mix_probs(pv, tri_v)):6.1f}  "
          f"{perplexity(mix_probs(pt, tri_t)):6.1f}   252 (n = 5, h = 100, mixed)")
    print(f"    network n = 5 + trigram, weight {w:.2f} (fitted)   -  {perplexity(mix_probs(pv, tri_v, w)):6.1f}  "
          f"{perplexity(mix_probs(pt, tri_t, w)):6.1f}")
    print(f"    the trigram's test perplexity is {perplexity(tri_t) / perplexity(pt) - 1:.0%} above the n = 5 network's and "
          f"{perplexity(tri_t) / perplexity(mix_probs(pt, tri_t)) - 1:.0%} above the mixture's")
    print("    (paper: 336 for the trigram against 252 for its best network, 33% above)")

    # ---- 6. What the features learned (beyond the paper) ----
    print("\n[6] nearest words by learned feature vector, n = 5 network (the paper leaves this analysis to future work)")
    for word in ("he", "cat", "red", "ran", "happy", "mom", "the", "big"):
        if word in vocab:
            print(f"    {word:>6}: " + ", ".join(nearest_words(best["C"], vocab, word, k=6)))


if __name__ == "__main__":
    main()

