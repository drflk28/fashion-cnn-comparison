# Fashion Product Classification: Comparing CNN Architectures

Image classification of fashion products by `masterCategory` on the [Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset). Four classic convolutional architectures (AlexNet, VGG16, VGG19 and a ResNet-18-style network) are **implemented from scratch in PyTorch** (no pretrained weights) and compared on the same 80/20 train/test split.

## Results

| Model | Epochs | Learning rate | Augmentation | Test accuracy | Final train loss | Kaggle runtime |
|---|---|---|---|---|---|---|
| AlexNet | 8 | 1e-3 | no | 97.32% | 0.134 | 1.5 h |
| VGG16 | 15 | 1e-4 | yes | 98.90% | 0.048 | 4.1 h |
| VGG19 | 15 | 1e-4 | no | **98.93%** | 0.019 | 2.9 h |
| ResNet-18-style | 15 | 1e-4 | no | 98.90% | 0.024 | 2.6 h |
| VGG16, first attempt | 10 | 1e-3 | no | 47.75% | 1.207 | 2.0 h |
| VGG19, first attempt | 10 | 1e-3 | no | 47.75% | 1.207 | 1.9 h |

Numbers come from the original Kaggle runs saved in the notebooks (also in [`results/results.csv`](results/results.csv)). Adam, batch size 32, 224x224 inputs, ImageNet normalisation, single run per model.

![Test accuracy](images/test_accuracy.png)

![Training loss](images/training_loss.png)

## What the experiments show

- **Learning rate decided whether the deep networks trained at all.** With Adam at lr = 1e-3, both VGG16 and VGG19 stalled at a loss of about 1.21 and exactly the same 47.75% test accuracy, which suggests they collapsed to predicting a single class. Lowering the learning rate to 1e-4 (and training for 15 epochs) made both converge to about 98.9%. VGG19 converged without augmentation, so the learning rate rather than augmentation appears to be the decisive change. The failed runs are kept in [`notebooks/experiments`](notebooks/experiments).
- **The three deep models are indistinguishable.** VGG16, VGG19 and the ResNet-18-style network differ by 0.03 percentage points, which is only a few test images out of roughly 9,000 and well inside run-to-run noise.
- **AlexNet is the cheapest option.** It reaches 97.32% in 1.5 hours, about 1.6 points below the deeper models, with fewer epochs and a shallower network.

## Caveats

- **Not a controlled comparison.** Epochs, learning rate and augmentation differ between models (see the table); each model was run once with one seed, so no confidence intervals are available.
- **The ResNet-18-style network has no skip connections.** It follows the ResNet-18 layer layout (7x7 stem, four stages of two blocks, BatchNorm, global average pooling) but the residual additions are not implemented, so it is a plain 18-layer CNN, not a true ResNet.
- **VGG16 was evaluated with random augmentation on the test set.** The same `transform` (random flip, rotation, crop) is used for the training and the test data in that notebook.
- **The test set doubled as the validation set.** There is no separate validation split, and the choice of the second-attempt hyperparameters was made after seeing test accuracy.
- **Accuracy only.** The dataset is imbalanced, so accuracy can hide weak performance on small classes; per-class precision/recall and a confusion matrix are not computed.
- **Five images are missing from the dataset** (ids 12347, 39401, 39403, 39410, 39425); they are replaced with a black image.

## Repository structure

```
.
├── notebooks/
│   ├── 01_alexnet.ipynb
│   ├── 02_vgg16.ipynb
│   ├── 03_vgg19.ipynb
│   ├── 04_resnet18_style.ipynb
│   └── experiments/              # first attempts that did not train (lr = 1e-3)
├── images/                       # plots built from the notebook outputs
├── results/results.csv
├── requirements.txt
└── README.md
```

## How to run

**On Kaggle:** create a notebook, add the dataset above as input, and run one of the notebooks (a GPU is required; runtimes are 1.5 to 4 hours).

**Locally:**

```bash
pip install -r requirements.txt
export DATA_DIR=/path/to/fashion-dataset      # folder that contains fashion-dataset/styles.csv and images/
jupyter notebook notebooks/02_vgg16.ipynb
```

Code comments and printed output in the notebooks are in Russian.

## Possible next steps

- Implement real residual blocks (with skip connections and downsampling shortcuts) and rerun.
- Fine-tune ImageNet-pretrained models and compare with training from scratch.
- Use one training budget and several seeds, add a validation split, and report per-class metrics.

## Author

Darya Novikova, [@drflk28](https://github.com/drflk28)
