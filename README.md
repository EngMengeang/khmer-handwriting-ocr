# Khmer Handwritten Line OCR (CRNN + CTC)

A small model (about 5.5 million parameters, 22 MB) that reads an image of **one line of handwritten Khmer** and writes the text.
It was trained from scratch, without pretrained weights.

## Quick start

```bash
git clone https://github.com/EngMengeang/khmer-handwriting-ocr.git
cd khmer-handwriting-ocr
pip install -r requirements.txt
python predict.py your_line.png
```

For better results, give it Khmer text (one sentence per line) to build a language model for beam search:

```bash
python predict.py your_line.png --lm-text khmer_sentences.txt
```

## Results

CER is the share of wrong characters and WER the share of wrong words (split with `khmercut`). Lower is better.

| Reading method | Split | CER | WER |
|---|---|---:|---:|
| Without language model, as `predict.py` reads (one image at a time) | validation, 194 lines | 8.87% | not measured |
| Without language model, as the notebook reads (padded batches) | validation, 194 lines | 8.65% | 28.39% |
| Beam search + language model | validation, 194 lines | 6.65% | 19.94% |
| Beam search + language model | **test, 217 lines** | **5.96%** | **20.66%** |

Please read these numbers with care:

* The 6.65% and 5.96% results use a 6-gram character language model built from the class training text and the three public sets.
  The class text is private, so that language model is **not included**. Your results with `predict.py` will differ.
* The test set was also scored during earlier development runs, so it is not a completely unseen test.
* All results come from one class dataset. Expect more errors on other writers, pens, paper and photo quality.

![Training curves](results/training_curves.png)

## Model

7 convolution blocks, a 2-layer bidirectional LSTM and CTC loss. Images are grayscale and 64 px high.

## Training

12,605 lines: 1,606 from the class dataset plus three public sets, after removing copies and anything resembling a
validation or test image. The code is in [`notebooks/train_crnn_ctc.ipynb`](notebooks/train_crnn_ctc.ipynb) (Kaggle, GPU).
The class dataset is private and is **not** part of this repository.

| Public dataset | Licence |
|---|---|
| [Thareah/khmer-handwriting](https://huggingface.co/datasets/Thareah/khmer-handwriting) | MIT |
| [SoyVitou/khmer-handwritten-dataset-4.2k](https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k) | MIT |
| [LaySopanha/Khmer-Handwritten-Dataset](https://github.com/LaySopanha/Khmer-Handwritten-Dataset) | CC BY 4.0 |

## Author

Built and trained by Eng Mengeang ([@EngMengeang](https://github.com/EngMengeang)), from a Computer Vision course project at CADT, 2026.

## Acknowledgements

Thanks to the authors of the datasets above and to the students who wrote and labelled the class dataset.

## Licence

Code and weights: [MIT](LICENSE). The datasets keep their own licences.
