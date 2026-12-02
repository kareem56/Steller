"""شغّليه قبل السيرفر:  python check_setup.py   (بيتأكد إن كل حاجة موجودة وإن الموديلات الـ 6 بتتنبأ)"""
import os, sys
H = os.path.dirname(os.path.abspath(__file__))
need = ["medians.json", "class_profile.json", "web/index.html"] + [f"saved_models/{f}" for f in
        ["random_forest.pkl", "mlp_model.pth", "mlp_scaler.pkl", "label_encoder.pkl", "som_model.pth", "som_scaler.pkl",
         "decision_tree.pkl", "logistic_regression.pkl", "naive_bayes.pkl"]]
miss = [f for f in need if not os.path.exists(os.path.join(H, f))]
for f in need: print(("OK       " if f not in miss else "MISSING  ") + f)
if miss: sys.exit("\nملفات ناقصة.")
import app
sample = {"alpha": 135, "delta": 20, "ultraviolet": 22.1, "green": 20.9, "red": 19.8,
          "infrared_1": 19.3, "infrared_2": 19.0, "redshift": 0.42}
for m in ("rf", "dt", "lr", "nb", "mlp", "som"):
    r = app.explain(app.Req(model=m, features=sample))
    print(f"{m:4s} -> {r['predicted']:7s} {max(r['probs'].values()):.1%}  (contrib: {len(r['contrib'])}, som: {bool(r['som'])})")
print("\nكله تمام. شغّلي:  python -m uvicorn app:app --reload أو اضغط على run.bat")
