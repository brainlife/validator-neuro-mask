<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/brand/brainlife-mark-on-dark.svg">
    <img src=".github/brand/brainlife-mark-on-light.svg" alt="brainlife.io" width="140">
  </picture>
</p>

<h1 align="center">validator-neuro-mask</h1>

<p align="center">
  Checks <code>neuro/mask</code> datasets before brainlife.io archives them.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Status-maintained-blue.svg" alt="Status: maintained">
  <a href="https://brainlife.io"><img src="https://img.shields.io/badge/brainlife.io-site-3b9fd0.svg" alt="brainlife.io"></a>
  <a href="https://brainlife.io/docs"><img src="https://img.shields.io/badge/Docs-brainlife.io%2Fdocs-005981.svg" alt="Documentation"></a>
  <a href="https://doi.org/10.1038/s41592-024-02237-2"><img src="https://img.shields.io/badge/DOI-10.1038%2Fs41592--024--02237--2-e57536.svg" alt="Nature Methods paper"></a>
</p>

## 🧠 At a glance

| | |
|---|---|
| 🗂️ **Datatype** | `neuro/mask` |
| 🐳 **Container** | `brainlife/dipy` pinned by digest for previews |
| 📜 **Script** | [`main`](main) |

## ✅ What it checks

- No checks yet: copies the mask to `output/mask.nii.gz` and reports no errors

## Preview

After copying the mask, the validator adds an embedded PNG montage to `product.json`.
The dataset's Product panel displays labeled sagittal, coronal, and axial views.
The renderer uses the NIfTI affine and voxel sizes, and chooses slices containing
foreground when the mask is sparse. The original NIfTI remains available to the
interactive dataset viewer.

Preview generation is optional. An unreadable volume, an unsupported image, or a
container failure adds a warning and preserves the original copy behavior. These
previews use the saved dataset product and require no secondary archive task.
When validation succeeds and the `secondary` path is absent, the product declares
`"secondary": false` so the warehouse can skip that task.

`preview.py` is shared with `brainlife/validator-catalog` by source copy so each
App checkout is self-contained. Keep renderer changes and regression tests aligned
between the two repositories. The runtime is the existing anatomy validator's
`brainlife/dipy:1.1.1` image, pinned in `main` by its manifest digest.

## ⚙️ How brainlife.io runs it

Each brainlife datatype names a validator. When a dataset of that datatype is uploaded (or written by an App), brainlife.io runs this repository like an App: `main` reads `config.json` (one key per file of the datatype), runs `main`, writes `product.json` with `errors` and `warnings` (and sometimes tags, datatype tags or summary plots) and links the normalized files into `output/`. Errors fail the validation; warnings are shown with the dataset.

## 💻 Run it locally

```bash
git clone https://github.com/brainlife/validator-neuro-mask && cd validator-neuro-mask
# write config.json with one key per file of the datatype (see the script)
./main
cat product.json
```

Needs bash and `jq`. Preview generation uses Singularity and the pinned container.

Run the regression tests with `pip install pytest numpy nibabel pillow` followed
by `pytest -q tests`. Tests cover the launcher, sparse and extensionless inputs,
preview failures, retries, and byte-for-byte preservation of the archived mask.

## 🔗 Related

[warehouse-next](https://github.com/brainlife/warehouse-next) (datatypes and validation) · [abcd-spec](https://github.com/brainlife/abcd-spec) (how Apps and validators run) · [all validators](https://github.com/brainlife?q=validator-&type=all)

## 📚 Citing

If you use brainlife.io in your work, please cite:

> Hayashi S, Caron BA, Heinsfeld AS, et al. brainlife.io: a decentralized and open-source cloud platform to support neuroscience research. *Nature Methods* 21:809–813 (2024). [doi:10.1038/s41592-024-02237-2](https://doi.org/10.1038/s41592-024-02237-2)

## 🤝 Contributing

Issues and pull requests are welcome in this repository. For help using brainlife.io, see the [documentation](https://brainlife.io/docs).

## ⚖️ License

This repository does not include a license file yet.

<p align="center"><sub>brainlife.io · Brain data across scales. One place to analyze, share and publish it. · The University of Texas at Austin</sub></p>
