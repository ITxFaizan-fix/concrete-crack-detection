# Concrete Crack Detection (CNN transfer learning)

Semester project, P176B041 Artificial Intelligence.
Team: Faizan Haider (U-SI-5), Basit Ali (UOSI-5).

## What it does
Classifies a close-up photo of concrete as **crack / no crack** with MobileNetV2 transfer learning and shows a Grad-CAM heat map of where the model looked. It is an informational screening tool and does not replace human inspection.

## Dataset
SDNET2018 (Utah State University, CC BY 4.0): 56,092 labelled 256x256 images of concrete decks, pavements and walls, about 15% with cracks. DOI: https://doi.org/10.15142/T3TD19

The images are patches cut from 230 source photos, so the split is made **by source photo** (no photo appears in two sets): train 40,305, validation 7,992, test 7,795 images (StratifiedGroupKFold, seed 42).

## Method
- **Baselines:** majority class, and a Random Forest (200 trees) on a 32x32 grayscale image plus 5 simple statistics.
- **Proposed:** MobileNetV2 (ImageNet weights), global average pooling, dropout 0.3, sigmoid output. Phase 1: 3 epochs with the backbone frozen (lr 1e-3); phase 2: 4 epochs fine-tuning the last 30 layers (lr 1e-5). Class weights handle the imbalance.
- Decision thresholds are chosen on the validation set only; the test set is used once.

## Results (test set, 7,795 images)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Majority class | 0.823 | 0.000 | 0.000 | 0.000 |
| Random Forest (simple features) | 0.714 | 0.334 | 0.621 | 0.435 |
| MobileNetV2 transfer learning | 0.912 | 0.828 | 0.638 | 0.721 |

MobileNetV2: ROC AUC 0.909, threshold 0.713. Confusion matrix: 6,230 true negatives, 183 false alarms, 500 missed cracks, 882 detected cracks. Results come from a single training run (seed 42).

## How to run
1. Open `crack_detection.ipynb` in Google Colab and set Runtime -> Change runtime type -> T4 GPU.
2. Download SDNET2018 from the DOI above and put `SDNET2018.zip` in the root of your Google Drive.
3. Run the cells from top to bottom: indexing and split, baseline, MobileNetV2 training, evaluation, Grad-CAM, demo. Do not re-run the training cells unless you want a new model; the saved model and result files are overwritten.
4. The last cell starts the Gradio demo (a temporary public link). For a local install: `pip install -r requirements.txt`.

## Files
- `crack_detection.ipynb`: full code with outputs
- `fig_training_curves.png`, `fig_confusion_matrix.png`, `fig_gradcam_examples.png`: figures used in the report
- `baseline_test.json`, `cnn_test.json`: test metrics and thresholds
- `requirements.txt`: Python packages

## Limitations
The model misses about 36% of cracks, mostly very thin or faint ones on rough surfaces, and stains, holes or joints can raise false alarms. Data comes from one collection campaign, so other regions, materials and cameras are untested. In any shared deployment, disable Gradio flagging.

## AI tools
An AI assistant (Claude) was used for method guidance, code suggestions and drafting. All experiments were run and checked by the team.
