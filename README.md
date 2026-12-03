# Automatic modulation classification on RadioML 2016.10a

Recognise how a radio signal is modulated (for example BPSK, QPSK, 16-QAM or FM) from 128 raw I/Q samples. I compared a classical baseline, a random forest on hand-crafted signal statistics, with a 1D convolutional neural network trained directly on the raw samples, and looked at how both behave as the signal-to-noise ratio (SNR) changes.

## Results

Test set: 44,000 signals (20% of the dataset), stratified by modulation and SNR.

| Model | Accuracy, all SNRs (-20 to +18 dB) | Accuracy, SNR >= 0 dB |
|---|---|---|
| Random forest on 20 hand-crafted features | 47.95% | 74.40% |
| 1D CNN on raw I/Q (438k parameters) | 56.07% | 81.95% |

![Accuracy against SNR for both models](results/acc_vs_snr.png)

- Below about -12 dB both models are close to chance (1 in 11, about 9%): the signal is buried in noise.
- The CNN's advantage is largest between -8 and +4 dB. At 0 dB it is right about 81% of the time against about 54% for the random forest.
- Above about +10 dB both models level off near 81 to 83%. Extra signal power does not fix the remaining errors, because they come from classes that are hard to tell apart (below).

## Where the CNN makes mistakes

![Confusion matrix of the CNN for SNR >= 0 dB](results/confusion_matrix.png)

At SNR >= 0 dB most classes are recognised 87 to 100% of the time. Two pairs cause most of the errors:

- 16-QAM and 64-QAM are confused almost half the time (51% and 54% correct). With only 128 samples per signal, the two constellations are hard to separate.
- WBFM is predicted as AM-DSB 60% of the time. This is a known property of RadioML 2016.10a: many of its analogue recordings contain silent periods, during which WBFM and AM-DSB look almost the same.

## Method

- Data: RadioML 2016.10a, 220,000 signals of 2 x 128 I/Q samples, 11 modulation types and 20 SNR levels from -20 to +18 dB.
- Split: 60% training, 20% validation, 20% test, stratified on every modulation and SNR combination so each part has the same mix.
- Baseline: 20 features per signal (mean, standard deviation, skewness, kurtosis and maximum absolute value of the I, Q, amplitude and phase sequences) and a 200-tree random forest.
- CNN: 4 blocks of Conv1d, BatchNorm, ReLU and max pooling (64, 128, 128, 256 channels), then dropout and two fully connected layers. 437,835 parameters.
- Training: Adam (learning rate 0.001), batch size 256, cross-entropy loss, 30 epochs on a free Google Colab T4 GPU. The model with the best validation accuracy is kept (56.43%, epoch 11). Training saves a checkpoint after every epoch so it can resume after a disconnect.

## Limitations and next steps

- Validation accuracy peaked at epoch 11 and then jumped around while the training loss kept falling. A learning-rate schedule and early stopping would make training more stable and shorter.
- Try architectures that are strong on this dataset, such as residual CNNs or CNN-LSTM models, and data augmentation (rotation and flipping of the I/Q plane).
- Use longer signals or confidence-based outputs for the QAM16 / QAM64 pair, which is hard with 128 samples.

## Run it yourself

1. Download `RML2016.10a.tar.bz2` from DeepSig's dataset page and extract `RML2016.10a_dict.pkl`.
2. Put it in a Google Drive folder called `amc_project`.
3. Open `amc_radioml.ipynb` in Google Colab with a GPU runtime and run the cells in order. The prepared data, baseline predictions and checkpoints are saved to Drive, so you can stop and continue later.

## Repository contents

```
├── amc_radioml.ipynb   data preparation, baseline, CNN training and evaluation
├── requirements.txt
└── results/            accuracy-vs-SNR plot and confusion matrix
```

## Credits

- Dataset: RadioML 2016.10a by DeepSig. T. O'Shea and N. West, "Radio Machine Learning Dataset Generation with GNU Radio", Proceedings of the GNU Radio Conference, 2016.
- Background: T. O'Shea, J. Corgan and T. C. Clancy, "Convolutional Radio Modulation Recognition Networks", 2016.

## Author

Mehroz, Department of Electrical Engineering, University of Engineering and Technology, Peshawar

- GitHub: [Mehroz191](https://github.com/Mehroz191)
- LinkedIn: [linkedin.com/in/mehroz-khan-77341a167](https://www.linkedin.com/in/mehroz-khan-77341a167)
- Email: mehrozkhan473@gmail.com
