# Image Classification with Convolutional Neural Networks

A small convolutional neural network (CNN) in **PyTorch** that recognises historical Japanese handwritten characters from the **KMNIST** dataset.

KMNIST has 70,000 grayscale images (28×28 px) of cursive *Kuzushiji* characters taken from classical Japanese books, in 10 classes (60,000 for training, 10,000 for testing).

## What the notebook does

1. Loads KMNIST with `torchvision` and adds light data augmentation (random rotation of up to 10°).
2. Builds a CNN with two convolution blocks (Conv → ReLU → MaxPool), dropout and two fully connected layers.
3. Trains it with cross-entropy loss and the Adam optimiser for 5 epochs.
4. Evaluates it on the test set: accuracy, training curves, confusion matrix and examples of mistakes.

## Results

| Metric | Value |
|---|---|
| Test accuracy after 5 epochs | **0.9508** |
| Trainable parameters | 421,642 |

## How to run

Open `kmnist_cnn.ipynb` in [Google Colab](https://colab.research.google.com/), choose **Runtime → Change runtime type → GPU**, then **Run all**. The dataset downloads automatically.

## Data

**KMNIST:** T. Clanuwat, M. Bober-Irizar, A. Kitamoto, A. Lamb, K. Yamamoto, D. Ha, *Deep Learning for Classical Japanese Literature*, 2018. Released by the ROIS-DS Center for Open Data in the Humanities under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
