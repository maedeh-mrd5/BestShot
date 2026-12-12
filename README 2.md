# BestShot + photo-culling

محتوای این پوشه را داخل پوشهٔ photo-culling (کنار src/ و app/) کپی کنید:

    photo-culling/
      web_server.py        <- جدید (سرور؛ توابع photoculling را صدا می‌زند)
      quality_adapter.py   <- جدید (امتیاز کیفیت؛ اینجا کدهای خودتان را وصل کنید)
      web/                 <- جدید (رابط کاربری)

اجرا (داخل پوشهٔ photo-culling):

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt flask
    PYTHONPATH=src:. python web_server.py

بعد باز کنید: http://127.0.0.1:8000
