import sys
import subprocess
from pathlib import Path


def ensure_streamlit_credentials():
    """Tạo credentials.toml rỗng để Streamlit không hỏi email lần đầu (khung Output của VS Code không nhập được nên sẽ bị treo)."""
    cred = Path.home() / ".streamlit" / "credentials.toml"
    if not cred.exists():
        cred.parent.mkdir(parents=True, exist_ok=True)
        cred.write_text('[general]\nemail = ""\n', encoding="utf-8")


def main():
    """Khởi chạy ứng dụng Streamlit."""
    print("Dang khoi dong Credit Default Risk AI...")
    root = Path(__file__).resolve().parent
    app_path = "app/main.py"
    if not (root / app_path).exists():
        print(f"Khong tim thay {app_path}. Hay kiem tra lai cau truc thu muc.")
        return
    ensure_streamlit_credentials()
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", app_path], check=True, cwd=str(root))
    except KeyboardInterrupt:
        print("\nDa dong ung dung.")
    except Exception as e:
        print(f"Loi khoi chay: {e}")


if __name__ == "__main__":
    main()
