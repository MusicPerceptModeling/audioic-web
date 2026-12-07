# AudioIC-Web: musical surprise and uncertainty estimation using AudioIC in the web browser

This is a WebGPU implementation of AudioIC, an autoregressive diffusion model, to compute information content (IC, surprise) and entropy (uncertainty) directly from music audio files ([Bjare et al., 2025, NeurIPS Workshop AI4Music](https://openreview.net/forum?id=rXUKO0ysUy); perceptually aligned AudioIC: <https://github.com/CPJKU/pa-audioic>).

**No audio file is uploaded!** There is no backend server. Everything runs within your browser.

🚀 Go to <https://musicperceptmodeling.github.io/audioic-web> to try it out for yourself!

## Differences from the [PyTorch implementation](https://github.com/CPJKU/pa-audioic)
- Loudness equalisation to -23 LUFS before encoding
- Music2Latent encoder windows are 15 s by default (7.5 or 30 s in the settings) instead of 60 s, so that the page needs at most about 2 GB of GPU memory
- Entropy is computed as follows:

1. The log density of the diffusion path:

```
log p_t(x) = log N(z₀; 0, I) − ∫₀^{1−t} tr(∂v/∂x) dτ
```

2. Entropy is estimated by averaging −log p_t(x) over M samples:

```
H_t = Exp[ -log N(z₀; 0, I) + ∫₀^{1−t} tr(∂v/∂x) dτ ] 
    = Exp[ -log N(z₀; 0, I)] + Exp[ ∫₀^{1−t} tr(∂v/∂x) dτ ]
```

3. That is, the first term can be derived from the theoretical distribution, which reduces the estimation variance:

```
H_t ≈ (D/2)(1 + log 2π) + Exp[ ∫ tr(∂v/∂x) dτ ]
```

## Related publications
- [Bjare et al., 2026, ISMIR](https://doi.org/10.48550/arXiv.2611.01843)
- [Bjare et al., 2025, ISMIR](https://doi.org/10.48550/arXiv.2508.05306)
- [Bjare et al., 2025, NeurIPS Workshop AI4Music](https://openreview.net/forum?id=rXUKO0ysUy)
