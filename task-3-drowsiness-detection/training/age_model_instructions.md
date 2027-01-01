1. Download UTKFace (see dataset/README.md) into dataset/age_estimation/.
2. Run `python -m training.train_age_model --epochs 10`.
3. The best model is saved to models/saved_weights/age.pt.

MAE is the average error in years. Report the value your run prints.
Age is only an estimate; lighting, angle and dataset bias affect it.
