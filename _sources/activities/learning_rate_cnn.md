# How Learning Rate Shapes the Training Journey of a CNN

*An experiment with Adam, a small Convolutional Neural Network, and Fashion-MNIST*

## The question behind the experiment

A neural network's architecture matters, but its training settings also affect what it learns. I focused on the **learning rate**: does increasing it help a CNN learn faster, or can a value that is too large make training less effective? I compared five values while keeping the dataset, model, optimizer, batch size, seed, and training duration fixed.

## What the learning rate controls

A neural network adjusts its weights and biases to reduce a **loss** value measuring prediction error. The learning rate, written as $\eta$, controls the size of each parameter update. A simplified gradient-descent update is:

$$
\theta_{t+1} = \theta_t - \eta\nabla_\theta\mathcal{L}(\theta_t)
$$

Here, $\theta$ represents the parameters, $\mathcal{L}$ is the loss, and the gradient points toward increasing loss. The optimizer moves in the opposite direction. A very small rate can slow progress; a very large one can make updates too aggressive and make it harder to settle on useful parameters.

I used Adam, which adjusts updates using moving averages of gradients and squared gradients, but its learning-rate parameter still controls their overall scale (Kingma and Ba, 2015).

## Experiment setup

I used **Fashion-MNIST**, a dataset of 28-by-28 grayscale clothing images in ten classes, such as shirts, trousers, dresses, sneakers, and bags. It contains 60,000 official training images and 10,000 test images (Xiao, Rasul, and Vollgraf, 2017). I reserved 10% of the training split (6,000 images) for validation and used a 10,000-image subset of the remaining training data. The official test set was not used to select a learning rate.

The CNN had two convolutional blocks (32 and 64 channels), each using batch normalization, ReLU, and max pooling. Its classifier had a 128-unit hidden layer and dropout of 0.25. It contained **421,834 trainable parameters**.

I compared Adam learning rates of **0.00001, 0.0001, 0.001, 0.01, and 0.1**. I kept training batch size 64 (validation batch size 512), four epochs, seed 42, data split, model, and zero weight decay fixed; there was no scheduler or early stopping. The deterministic run used CPU, PyTorch 2.15.0+cpu, and Lightning 2.6.6. The executed notebook is included.

## Results

The best validation accuracy and lowest final validation loss both came from **0.001**: 87.22% and 0.3622, respectively. The weakest setting was 0.1, with 66.38% best validation accuracy and 0.8773 final validation loss.

| Learning rate | Best validation accuracy | Final validation loss | Final training loss |
|---:|---:|---:|---:|
| 0.00001 | 77.43% | 0.7072 | 0.8270 |
| 0.0001 | 85.63% | 0.3915 | 0.4164 |
| **0.001** | **87.22%** | **0.3622** | **0.3152** |
| 0.01 | 83.53% | 0.4484 | 0.5057 |
| 0.1 | 66.38% | 0.8773 | 1.2183 |

**Figure 1. Training and validation loss and accuracy across four epochs.** The left panel shows cross-entropy loss and the right panel shows accuracy. Dashed lines represent training metrics; solid lines represent validation metrics. The curves show how each learning rate changes the model's progress.

![Training and validation curves for the five learning rates](figures/learning_rate_train_validation_curves.png)

**Figure 2. Best validation accuracy and final validation loss by learning rate.** The left panel compares the highest validation accuracy during the run. The right panel compares validation loss at the end of epoch four. Both favor 0.001 in this experiment.

![Best validation accuracy and final validation loss by learning rate](figures/learning_rate_final_metrics.png)

The two summary measures are not taken from the same selected epoch: **best validation accuracy** is the highest value reached during any of the four epochs, while **final validation loss** is the loss recorded at the end of epoch four.

## Interpretation: what the results mean

The pattern is not a straight increase: validation performance improved from 0.00001 to 0.001, then declined at 0.01 and 0.1. Here, 0.001 gave the best balance between progress and manageable updates.

**Learning rate 0.00001: progress was too slow for this short run.** It achieved 77.43% best validation accuracy, with 0.7072 final validation loss and 0.8270 final training loss. The curves show improvement across the four epochs, but the model remained behind the other settings. This is consistent with very small updates: the model was learning, but it did not make as much progress within the limited training time. More epochs might improve this result, so this experiment does not prove that the value would fail under a longer schedule.

**Learning rate 0.0001: a substantial improvement.** Best validation accuracy increased to 85.63%, 8.20 percentage points higher than with 0.00001. Final validation loss also fell to 0.3915. The model made stronger progress in the same four epochs, suggesting more effective updates without the decline seen at larger values.

**Learning rate 0.001: the strongest result.** It achieved the highest best validation accuracy (87.22%), the lowest final validation loss (0.3622), and the lowest final training loss (0.3152). Its validation accuracy was 1.59 percentage points higher than the result at 0.0001. The training and validation curves both reached a strong range without a large, sustained separation. Among the five tested values, 0.001 gave the best overall validation performance.

**Learning rate 0.01: performance started to decline.** The model still learned, as its accuracy curves increased and loss curves generally decreased. However, its best validation accuracy was 83.53%, 3.69 percentage points below 0.001, and its final validation loss was higher at 0.4484. This suggests that the larger updates were less effective at refining the parameters in this experiment. It was not a complete failure, but it did not match 0.001.

**Learning rate 0.1: too large for this configuration.** It produced the weakest validation accuracy (66.38%) and the highest final validation loss (0.8773). Its final training loss was also highest at 1.2183. In Figure 1, this run begins with a much higher loss than the others. Its accuracy improves, but the validation curve dips during the run and ends far below the other settings. This is consistent with updates that are too aggressive and make optimization harder. The curves cannot prove the exact cause, but both training and validation results show that 0.1 was unsuitable here.

The loss and accuracy measures support the same conclusion. Accuracy reports how often the top predicted class is correct, while cross-entropy loss also reflects the confidence assigned to predictions. Because 0.001 had both the highest best validation accuracy and lowest final validation loss, the conclusion is stronger than one based on accuracy alone. Its final training loss was also lowest.

Validation loss is lower than training loss for several settings. This is not necessarily an error: the model uses dropout, which is active during training but disabled during validation. Training therefore includes dropout noise, while validation is measured without it, so training loss does not have to be lower.

The results mostly matched the theory: a very small rate can slow progress, a moderate one can support learning, and an excessively large one can make optimization less effective. Validation loss did not show a clear, sustained rise while training loss fell, so overfitting does not appear to be the main issue in these four epochs. A longer run would be needed to judge that more confidently.

There are limitations. Each value was tested once with seed 42, so run-to-run variation is unknown. Training used 10,000 images and four epochs; more data or epochs could change the ranking, especially for smaller rates. I tested only five values, one CNN, and Adam, so another model or optimizer could favor a different rate. The official test set was kept separate and no test score is reported. Therefore, 0.001 is best **for this experiment**, not a universal recommendation.

## Takeaways

1. **A larger learning rate is not automatically better.** Performance improved up to 0.001 and declined at 0.01 and 0.1.
2. **Learning curves explain more than one score.** They show whether a model learns slowly, progresses steadily, or struggles during training.
3. **The best value depends on the setup.** I would next test values near 0.001, train longer, and repeat each setting with several seeds before making a broader recommendation.

The main lesson I learned is that training a neural network is not only about choosing its architecture. The size of each parameter update also matters. Changing one hyperparameter while keeping the rest fixed made its effect easier to observe.

## References

- Xiao, H., Rasul, K., and Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* [https://arxiv.org/abs/1708.07747](https://arxiv.org/abs/1708.07747)
- Kingma, D. P., and Ba, J. (2015). *Adam: A Method for Stochastic Optimization.* [https://arxiv.org/abs/1412.6980](https://arxiv.org/abs/1412.6980)
- PyTorch. *Adam optimizer documentation.* [https://pytorch.org/docs/stable/generated/torch.optim.Adam.html](https://pytorch.org/docs/stable/generated/torch.optim.Adam.html)
- Goodfellow, I., Bengio, Y., and Courville, A. (2016). *Deep Learning, Chapter 8: Optimization for Training Deep Models.* [https://www.deeplearningbook.org/contents/optimization.html](https://www.deeplearningbook.org/contents/optimization.html)
- Lightning AI. *Trainer documentation.* [https://lightning.ai/docs/pytorch/stable/common/trainer.html](https://lightning.ai/docs/pytorch/stable/common/trainer.html)


## Reproducibility

The experiment is reproducible through the Jupyter Notebook included in my GitHub repository. It contains the complete implementation of the CNN model, Fashion-MNIST data preparation, training process, learning-rate comparison, and visualization of the results.

Readers can access and rerun the experiment using the following links:

- [View the experiment notebook on GitHub](https://github.com/Sunshine0008/edrian_portfolio/blob/main/activities/learning_rate_cnn_experiment.ipynb)
- [Open the experiment in Google Colab](https://colab.research.google.com/github/Sunshine0008/edrian_portfolio/blob/main/activities/learning_rate_cnn_experiment.ipynb)
- [Download the experiment notebook](learning_rate_cnn_experiment.ipynb)
- [Download the results summary CSV](learning_rate_results.csv)

To reproduce the experiment, open the notebook in Google Colab, install the required packages if necessary, and run all cells from beginning to end. The notebook automatically downloads Fashion-MNIST and trains five CNN models using different learning rates.

The experiment uses a fixed random seed of 42 and keeps the model architecture, optimizer, batch size, dataset split, and number of epochs constant across all runs. Only the learning rate is changed.
