# Changelog

## 1.1

- **Fixed:** the lesion-mask loader took the maximum over all channels. A mask stored with an alpha channel was therefore read as "lesion everywhere". The loader now ignores the alpha channel.
- **Effect on reported results: none.** In IDRiD, one of 363 masks was affected: hard exudates of image 81, which belongs to the test part. That image was skipped automatically, because an image without negative cells has no AUROC. None of the training images (01 to 54) was affected. Use notebook 05 to repeat the check.
- The IDRiD test AUROC values that the notebooks save (`les|IDRID|...`) will now include image 81. These values are not reported in the article.

## 1.0

- Version used for the reported runs.
