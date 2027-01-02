# Computer vision projects

[Portfolio](https://github.com/Marshall-2049) · [Fire detection](#fire-detection-for-a-quadruped-robot) · [Chest X-ray classification](#pneumonia-classification-on-chest-x-rays)

**计算机视觉项目** · 消防机器人如何从多个检测框中选择目标？在胸片分类中，减少误报的代价是多少？

## Fire detection for a quadruped robot

**China Software Cup · PicoDet-S · PaddleDetection · Paddle Inference**

The competition pipeline takes a list of image paths and returns the largest detected fire in each image. The detector predicts three classes (fire, battery and board), but the submission format requires only fire detections.

| Stage | Implementation |
| --- | --- |
| Data preparation | Converted 405 LabelMe annotations to COCO format and split the images into 324 training and 81 validation examples. |
| Training | Trained PicoDet-S on a GPU with 320 × 320 inputs. |
| Inference | Exported the model to Paddle Inference. The Python entry point supports both CPU and CUDA builds. |
| Postprocessing | Kept fire boxes with a score of at least 0.30 and positive area, then selected the largest by area. Images without a qualifying box produced no record. |
| Verification | Unpacked the submission in AI Studio and tested the inference entry point independently. |

**Why area matters.** The highest-confidence box can cover a small flame while a larger fire has a lower score. Filtering by confidence first and ranking by area second matches the task. The integration test checks the submission format. It does not measure detection accuracy or on-robot latency.

### Which detection gets reported?

A synthetic example for one image. The confidence threshold is inclusive. If two eligible boxes have the same area, the higher confidence wins.

| Candidate | Confidence | Area (px²) | Decision |
| --- | ---: | ---: | --- |
| Fire A | 0.96 | 400 | Eligible, smaller |
| **Fire B** | **0.72** | **1,200** | **Selected** |
| Fire C | 0.24 | 3,000 | Below threshold |
| Board | 0.99 | 4,000 | Wrong class |

## Pneumonia classification on chest X-rays

**Machine learning coursework · PyTorch · PneumoniaMNIST · 64 × 64 grayscale images**

I compared pixel-based logistic regression with a 15,169-parameter CNN. The CNN uses four convolutional layers, global average pooling and a binary classification head.

### Choosing an operating point

I selected the highest threshold for each model that retained at least 95% sensitivity on the validation set. At that target, the CNN without horizontal flips achieved 97.78% specificity, compared with 96.30% with flips. I selected the unaugmented CNN and froze the thresholds before testing.

### Held-out results

The test set contained 390 pneumonia images and 234 normal images.

| Model | ROC AUC | Sensitivity | Specificity | False positives | False negatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.9040 | 97.44% | 67.09% | 77 | 10 |
| CNN | 0.9516 | 95.90% | 76.50% | 55 | 16 |

### Where the errors changed

```text
Test errors                         Each █ represents two images
False positives
  Logistic regression   77  ██████████████████████████████████████▌
  CNN                   55  ███████████████████████████▌

False negatives
  Logistic regression   10  █████
  CNN                   16  ████████
```

The CNN flagged **22 fewer normal images** but missed **6 more pneumonia images**. ROC AUC summarizes ranking across thresholds, so it cannot settle which model to use at a fixed operating point. The CNN’s specificity also dropped from 97.78% on validation to 76.50% on test, a gap worth investigating before drawing broader conclusions.

These results describe a coursework experiment on a benchmark dataset. They do not establish clinical performance.
