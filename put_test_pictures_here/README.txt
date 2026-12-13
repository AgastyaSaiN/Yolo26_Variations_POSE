Optional. Labelled test pictures to measure accuracy (pose mAP, box mAP, precision, recall, F1).
Pose label line (one object per line, one .txt per picture, next to the picture or in labels/ beside images/):
     class  x_center y_center width height   x1 y1 v1   x2 y2 v2  ...   (one x y v per keypoint; 0-1 or pixels)
   v = visibility: 0 not labelled, 1 hidden, 2 visible. Also accepted: no v numbers (x y only), and no class number at the start.
   The number of keypoints is the one stored in the model (17 for a person).
To give one model its own test set, use a sub-folder named like the model: put_test_pictures_here/abcd123/images/... and labels/...
Layout A (YOLO):   images/<any folder>/*.jpg   and   labels/<same folder>/*.txt
Layout B:          a data.yaml file that points to the pictures
Layout C:          pictures and .txt files together in one folder (same name, any picture type)
Without keypoint labels the report compares every variant with the FP32 baseline instead.
For a quick COCO person-keypoint test set (downloads a 39 MB label file and 500 pictures, about 80 MB):
   python lib/make_coco_testset.py --out data/coco_pose500 --n 500      (then copy pictures + labels here)
