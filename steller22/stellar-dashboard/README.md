# STELLAR dashboard
1. فُكّي stellar_export.zip (من كولاب) جوّه الفولدر ده: هيطلع saved_models/ و medians.json و class_profile.json
2. python -m venv .venv  (Python 3.13)  ثم تفعيله
3. python -m pip install -r requirements.txt
4. python check_setup.py
5. python -m uvicorn app:app --reload   ثم افتحي http://127.0.0.1:8000  (لازم الشارة تكتب Live API)
