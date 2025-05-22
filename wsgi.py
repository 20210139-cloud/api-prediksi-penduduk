from app import app

if __name__ == "__main__":
    app.run()

# objek app harus tersedia untuk gunicorn
application = app