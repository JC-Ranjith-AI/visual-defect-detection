# Visual Defect Detection on Factory Parts (MVTec AD)

I built two models that look at a photo of a part, say if it is good or defective, and show where the defect is.

## Why I built it
Checking parts by eye is slow, and people get tired and miss small defects. A camera on the line can check every part the same way. I study manufacturing, and I wanted to see which approach would actually work in a plant: a normal classifier, or a model that only learns what a good part looks like.

## Data
I used the [MVTec AD dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad) from MVTec Software GmbH, with 3 of its 15 categories: bottle, metal nut and screw. The training folder has only good photos. The test folder has good photos and photos with defects like cracks, scratches, bent or flipped nuts and damaged threads, plus a pixel mask for every defect.

Licence: CC BY-NC-SA 4.0. It is for non-commercial use only, so this is a learning project, not a product. The images are not in this repo. To run it, download them from the MVTec website.

## What I did
1. Kept 30% of the MVTec test photos aside as one held-out set, so both models are judged on exactly the same photos.
2. **Classifier (transfer learning):** took a ResNet18 pre-trained on ImageNet, froze most of it, and trained only the last block and a new good/defect layer. I used class weights because good photos outnumber defects. I didn't flip images during augmentation, because a mirrored metal nut looks like the "flip" defect.
3. **Anomaly detection (good photos only):** a simple version of PatchCore. The same ResNet18 turns each photo into a 28 x 28 grid of patch features. I stored the patches of good photos in a memory bank. For a new photo, each patch gets the distance to its nearest good patch. That gives a heatmap, and the highest value is the photo's score. I set the alarm level from good photos the model hadn't memorised (99th percentile), so no defect photo was used to train it.
4. Checked the heatmaps against the true defect masks (pixel AUROC).
5. Hid one defect type per category from the classifier and tested both models on it, to copy what happens when a new kind of defect shows up in a factory.
6. Timed one photo at a time, the way a camera would send them, and saved the memory banks and thresholds.

## Results (held-out set: 108 photos, 83 defects and 25 good)
- Classifier: caught 52 of 83 defects with 0 false alarms (ROC AUC 0.932).
- Anomaly detection: caught 68 of 83 defects with 0 false alarms. Image ROC AUC: bottle 1.000, metal nut 0.980, screw 0.926.
- Heatmaps: pixel AUROC of bottle 0.981, metal nut 0.976, screw 0.989.
- Defect types the classifier never saw: classifier caught 14 of 21, anomaly detection caught 18 of 21.
- Speed: about 43 ms per photo on a Colab GPU.

## How to run
1. Download bottle, metal_nut and screw from the MVTec AD page (it asks you to fill in a form and accept the licence).
2. Put the `.tar.xz` files in a folder called `mvtec` in your Google Drive.
3. Open `defect_detection_mvtec.ipynb` in Google Colab, choose a T4 GPU runtime, then Runtime > Run all. It unpacks the files from your Drive.

## Tools
Python, PyTorch, torchvision, scikit-learn, pandas, NumPy, Matplotlib, Google Colab

## Limits and next steps
MVTec photos are taken in a lab with fixed light and position, so a real line would need its own photos and a careful camera setup. On a real line I would also set the alarm level with the quality team, based on the cost of a missed defect versus a false alarm. Next I want to try a bigger backbone (WideResNet50), coreset sampling instead of random, Grad-CAM for the classifier, and compare more methods with the anomalib library.
