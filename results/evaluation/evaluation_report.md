# YOLO11 Test-Set Evaluation Report

- **Evaluated weights:** `D:\Waste_Detection\floating-garbage-detection\models\best.pt`
- **Model size:** 15.3 MB (2,590,035 parameters)
- **Test images:** 149

## Overall Test Metrics
- **Precision:** 0.9014
- **Recall:** 0.7425
- **F1-score:** 0.8143
- **mAP@50:** 0.7993
- **mAP@50-95:** 0.4984
- **End-to-end Inference Speed:** 301.35 ms/img (3.32 FPS on cpu)

## Scale-Stratified Error Analysis (at conf=0.25)
- **small (<32^2 at 640px):** GT=633, TP=466, FN=167, Recall=0.7362
- **medium (32^2-96^2 at 640px):** GT=180, TP=166, FN=14, Recall=0.9222
- **large (>=96^2 at 640px):** GT=0, TP=0, FN=0, Recall=None
