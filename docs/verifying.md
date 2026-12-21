# Verify a release

Tagged releases (`vX.Y.Z`) are built on GitHub-hosted `ubuntu-24.04` runners by `.github/workflows/release.yml`
([releasing](dev/releasing.md)), checked against `tools/release/verify_release.py` and `privacy_scan.py`, attached to
the GitHub Release with `SHA256SUMS`, and uploaded to PyPI via Trusted Publishing with PEP 740 attestations.

## Check a GitHub Release archive

```bash
gh release download vX.Y.Z -R jdominick05/caminus --pattern 'caminus-*' --pattern SHA256SUMS
sha256sum -c SHA256SUMS
```

## Check a PyPI wheel attestation

```bash
pip download caminus==X.Y.Z --no-deps --only-binary :all: -d caminus-dl
python -m pip install pypi-attestations
python -m pypi_attestations verify pypi --repository https://github.com/jdominick05/caminus \
   pypi:caminus-X.Y.Z-py3-none-any.whl
pip install ./caminus-dl/caminus-X.Y.Z-py3-none-any.whl
```

## Verify locally against a tagged checkout

```bash
git clone https://github.com/jdominick05/caminus.git && cd caminus
git checkout vX.Y.Z
python -I tools/release/verify_release.py /path/to/dist --tag vX.Y.Z --no-kernels
```

Note: legacy releases up to `0.4.1` shipped prebuilt Linux `manylinux_2_17_x86_64` wheels built inside the archived
build image (preserved in git tag `archive/v0.4.1-full`). Model weights are downloaded separately from Hugging Face and
verified by size and sha256 via `caminus download` ([models](models.md)).
