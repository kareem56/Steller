# شغّلي الخلية دي في آخر نوتبوك Stellar_All على كولاب (بعد ما كل الخلايا اتشغلت)
import os, json, shutil, joblib, torch, pandas as pd
from google.colab import files

E = 'export'; shutil.rmtree(E, ignore_errors=True); os.makedirs(f'{E}/saved_models')

# 1) الموديلات (MLP بأحسن epoch لو best_model_weights موجودة)
if 'best_model_weights' in globals(): model.load_state_dict(best_model_weights)
joblib.dump(tuned_models['Random Forest'], f'{E}/saved_models/random_forest.pkl')
joblib.dump(tuned_models['Decision Tree'], f'{E}/saved_models/decision_tree.pkl')
joblib.dump(tuned_models['Logistic Regression'], f'{E}/saved_models/logistic_regression.pkl')
joblib.dump(tuned_models['Naive Bayes'], f'{E}/saved_models/naive_bayes.pkl')
torch.save({k: v.cpu() for k, v in model.state_dict().items()}, f'{E}/saved_models/mlp_model.pth')
joblib.dump(scaler, f'{E}/saved_models/mlp_scaler.pkl')
joblib.dump(label_encoder, f'{E}/saved_models/label_encoder.pkl')
torch.save({'weights': som.weights, 'grid': som.grid, 'rows': SOM_ROWS, 'cols': SOM_COLS,
            'neuron_label': neuron_label.tolist(), 'class_names': som_class_names,
            'clip_low': som_low.tolist(), 'clip_high': som_high.tolist()}, f'{E}/saved_models/som_model.pth')
joblib.dump(som_scaler, f'{E}/saved_models/som_scaler.pkl')

# 2) medians (لتعويض -9999) من الداتا الخام
raw_cols = {'ultraviolet': 'u', 'green': 'g', 'infrared_2': 'z'}
json.dump({n: float(df.loc[df[o] != -9999, o].median()) for n, o in raw_cols.items()},
          open(f'{E}/medians.json', 'w'), indent=2)

# 3) المدى المعتاد لكل feature في كل كلاس (من داتا التدريب)
json.dump({c: {f: [float(q) for q in g[f].quantile([.25, .5, .75])] for f in feature_cols}
           for c, g in pd.concat([X_train, y_train], axis=1).groupby('class')},
          open(f'{E}/class_profile.json', 'w'), indent=2)

import sklearn, torch as _t, shap
open(f'{E}/versions.txt', 'w').write(f'sklearn {sklearn.__version__}\ntorch {_t.__version__}\nshap {shap.__version__}\n')
shutil.make_archive('stellar_export', 'zip', E)
files.download('stellar_export.zip')
