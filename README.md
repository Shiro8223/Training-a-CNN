# Training-a-CNN

CONTENTS
  1_Flowers3_Baseline_and_Improved.ipynb  
    Model A and Model B on buttercup, daffodil and windflower (executed, with outputs)
  
  2_Flowers17_Benchmark.ipynb             
    The same methods on all 17 classes, for comparison with published results (executed, with outputs)
  
  flowers_utils.py
    Helper functions imported by both notebooks

HOW TO RUN
  1. Python 3.11 with tensorflow 2.21, keras 3.15, numpy, matplotlib, scikit-learn, scipy, jupyter:
         pip install tensorflow matplotlib scikit-learn scipy jupyter

  2. Keep the three files in one folder. On first run the images and datasplits.mat are downloaded
     from https://www.robots.ox.ac.uk/~vgg/data/flowers/17/ (or extracted from ../03_Data/17flowers.zip
     if present), and Keras downloads the ImageNet weights.

  3. Run all cells of notebook 1, then notebook 2. CPU (Ryzen 5 2600) run time is about 80 and 50 minutes.
     Results and trained models are written to results/ and models/.

  4. Optional smoke test: set FLOWERS_QUICK=1 before starting Jupyter (a few minutes, writes to
     results_quick/ and models_quick/ only).
